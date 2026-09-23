"""
ONNX text recognition — runs an exported VisionForge rec model.

Pure onnxruntime; no paddle in this process (see core/paddle_env.py).

The preprocessing and CTC decode below are ports of PaddleOCR's own, kept
deliberately line-for-line faithful:

  preprocess → ppocr/data/imaug/rec_img_aug.py :: resize_norm_img
  decode     → ppocr/postprocess/rec_postprocess.py :: CTCLabelDecode

This is the single most dangerous file in the OCR pipeline, because every way of
getting it wrong fails *silently* and identically: the model trains to a fine accuracy
and then emits plausible-looking garbage. A wrong normalization, the wrong pad value,
a dict off by one (blank must be index 0), or an input height that disagrees with
training all produce that same symptom.

Hence /api/ocr/evaluate: it re-scores rec_val.txt through this code and compares against
the accuracy paddle reported during training. If those two numbers disagree, the bug is
here — and you find out immediately instead of in production.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


class RecOnnxSession:
    """An exported rec model plus the sidecar that makes it usable."""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        sidecar = Path(onnx_path).with_suffix("").with_suffix(".rec.json")
        if not sidecar.is_file():
            # Written by /api/ocr/export. Without it we do not know the charset or the
            # input height, and guessing either produces confident nonsense.
            alt = Path(str(Path(onnx_path).with_suffix("")) + ".rec.json")
            sidecar = alt if alt.is_file() else sidecar
        if not sidecar.is_file():
            raise FileNotFoundError(
                f"Missing sidecar {sidecar.name} — the ONNX cannot be decoded without "
                f"its charset and input height. Re-export the run."
            )
        with open(sidecar, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.meta: Dict[str, Any] = meta
        _, self.img_h, self.img_w = meta.get("rec_image_shape", [3, 48, 320])
        self.use_space_char: bool = bool(meta.get("use_space_char", True))

        # CTCLabelDecode.add_special_char: blank is prepended, so it is index 0.
        # The space char is appended AFTER the dict, not sorted into it.
        chars: List[str] = list(meta.get("dict") or [])
        if self.use_space_char:
            chars.append(" ")
        self.characters: List[str] = ["blank"] + chars

        # CPU only, deliberately. The main venv's onnxruntime-GPU wheel targets CUDA 13,
        # but the machine's runtime is 12 (paddle's), so the CUDA provider fails to load
        # and floods the log — and the rec model is tiny, so CPU is plenty. Keeping it
        # off GPU also sidesteps any driver contention with a training run in the sidecar.
        self.sess = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        logger.info(f"RecOnnxSession: {Path(onnx_path).name} "
                    f"h={self.img_h} w={self.img_w} charset={len(self.characters)}")

    # ── Preprocess (port of resize_norm_img) ────────────────────────────────
    def _resize_norm(self, img: np.ndarray, max_w: int) -> np.ndarray:
        h, w = img.shape[:2]
        ratio = w / float(h or 1)
        resized_w = max_w if math.ceil(self.img_h * ratio) > max_w \
            else int(math.ceil(self.img_h * ratio))
        resized_w = max(1, resized_w)

        resized = cv2.resize(img, (resized_w, self.img_h)).astype("float32")
        resized = resized.transpose((2, 0, 1)) / 255.0
        resized -= 0.5
        resized /= 0.5
        # Pad with ZEROS in normalized space (i.e. mid-grey, not black). Padding with
        # black here — the obvious "fix" — shifts the input distribution and quietly
        # costs accuracy.
        padded = np.zeros((3, self.img_h, max_w), dtype=np.float32)
        padded[:, :, :resized_w] = resized
        return padded

    # ── Decode (port of CTCLabelDecode) ─────────────────────────────────────
    def _ctc_decode(self, preds: np.ndarray) -> List[Tuple[str, float]]:
        idxs = preds.argmax(axis=2)
        probs = preds.max(axis=2)
        out: List[Tuple[str, float]] = []
        for b in range(idxs.shape[0]):
            row, prob = idxs[b], probs[b]
            keep = np.ones(len(row), dtype=bool)
            keep[1:] = row[1:] != row[:-1]     # collapse repeats
            keep &= row != 0                   # drop blanks
            chars = [self.characters[i] for i in row[keep] if i < len(self.characters)]
            confs = prob[keep]
            out.append(("".join(chars),
                        float(confs.mean()) if len(confs) else 0.0))
        return out

    # ── Public ──────────────────────────────────────────────────────────────
    def read_batch(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Recognise a batch of upright crops. Returns [(text, confidence), ...]."""
        if not crops:
            return []
        # PaddleOCR's predict_rec widens the batch to fit its widest sample rather than
        # squashing everything into the nominal width — mirror that, or long lines get
        # compressed and misread.
        max_ratio = max([self.img_w / float(self.img_h)]
                        + [c.shape[1] / float(c.shape[0] or 1) for c in crops])
        batch_w = max(self.img_w, int(self.img_h * max_ratio))
        batch_w = int(math.ceil(batch_w / 8.0) * 8)

        batch = np.stack([self._resize_norm(c, batch_w) for c in crops])
        preds = self.sess.run(None, {self.input_name: batch})[0]
        if isinstance(preds, (list, tuple)):
            preds = preds[-1]
        return self._ctc_decode(np.asarray(preds))

    def read(self, crop: np.ndarray) -> Tuple[str, float]:
        res = self.read_batch([crop])
        return res[0] if res else ("", 0.0)


# ── Session cache ────────────────────────────────────────────────────────────
_sessions: Dict[str, RecOnnxSession] = {}
_lock = threading.Lock()


def get_session(onnx_path: str) -> RecOnnxSession:
    """Cached session — loading an ONNX per request would dominate the latency."""
    key = str(Path(onnx_path).resolve())
    with _lock:
        if key not in _sessions:
            _sessions[key] = RecOnnxSession(key)
        return _sessions[key]


def drop_session(onnx_path: str) -> None:
    with _lock:
        _sessions.pop(str(Path(onnx_path).resolve()), None)


# ── Evaluation ───────────────────────────────────────────────────────────────

def _norm_edit_distance(a: str, b: str) -> float:
    """1 - levenshtein/max_len, matching PaddleOCR's RecMetric norm_edit_dis."""
    if not a and not b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def evaluate_val_set(onnx_path: str, dataset_dir: str, batch: int = 16) -> Dict[str, Any]:
    """Score the exported ONNX over rec_val.txt.

    The number this returns must land within a point or two of the `cur metric acc`
    paddle logged during training. If it is near zero while training reported a good
    accuracy, the preprocessing or the decode above is wrong — that is the whole point
    of running it.
    """
    from services.ocr_converter import imread_unicode

    ocr_dir = Path(dataset_dir)
    val_file = ocr_dir / "rec_val.txt"
    if not val_file.is_file():
        raise FileNotFoundError(f"No rec_val.txt in {ocr_dir}")

    rows: List[Tuple[str, str]] = []
    with open(val_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" in line:
                rel, text = line.split("\t", 1)
                rows.append((rel, text))
    if not rows:
        raise ValueError("rec_val.txt is empty")

    sess = get_session(onnx_path)
    correct = 0
    ned_sum = 0.0
    samples: List[Dict[str, Any]] = []

    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        imgs, keep = [], []
        for rel, text in chunk:
            img = imread_unicode(str(ocr_dir / rel))
            if img is None:
                continue
            imgs.append(img)
            keep.append((rel, text))
        if not imgs:
            continue
        for (rel, expected), (pred, conf) in zip(keep, sess.read_batch(imgs)):
            hit = pred == expected
            correct += hit
            ned = _norm_edit_distance(pred, expected)
            ned_sum += ned
            if len(samples) < 40:
                samples.append({"crop": rel, "expected": expected, "predicted": pred,
                                "correct": bool(hit), "confidence": round(conf, 4)})

    n = len(rows)
    return {
        "onnx_path": str(onnx_path),
        "samples_total": n,
        "correct": correct,
        "accuracy": round(correct / n, 6) if n else 0.0,
        "norm_edit_dis": round(ned_sum / n, 6) if n else 0.0,
        "samples": samples,
    }
