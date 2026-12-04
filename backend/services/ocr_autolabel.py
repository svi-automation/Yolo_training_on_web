"""
OCR auto-label — pre-fill quads + transcriptions with a stock PP-OCR model.

Uses rapidocr-onnxruntime: pure ONNX Runtime, models ship as package data, and it
does det + angle-cls + rec in one call. Critically it does NOT pull in paddle, so it
can live in the main FastAPI process (see core/paddle_env.py for why that matters).

Both halves can be swapped for a model trained here: pass det_onnx to replace the
detector (RapidOCR takes it directly) and rec_onnx to replace the reader (our own
ONNX session in services/ocr_infer). Either omitted falls back to the stock model.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

_engine = None
_engine_lock = threading.Lock()

# ── Detection: matching inference to how the model was trained ───────────────────────
# RapidOCR's bundled config normalises det input with mean=std=0.5, but every PP-OCR
# detection config — including ours, config/ocr/det_ppocrv4_mobile.yml — trains with
# ImageNet statistics. Feeding a model trained on one distribution an input scaled by the
# other does not break it outright; it smears the DBNet probability map, and the visible
# symptom is exactly boxes that sit slightly off the text or crop its edges. So a det model
# trained here is always run with the stats it was trained on.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# DBPostProcess defaults for a det model trained HERE.
#
# unclip_ratio is the box-fit knob: DBNet predicts a SHRUNK polygon per text region and
# expands it back by this factor, so it alone decides whether a box hugs the glyphs, cuts
# into them, or swallows the gap to the next word.
#
# 2.0, not RapidOCR's 1.6 and not the 1.5 in det_ppocrv4_mobile.yml. Both of those leave
# boxes visibly tight around the text. Measured on a project's own hand-corrected boxes
# (20 images, 180 regions), mean IoU against ground truth was:
#
#     unclip   1.6     1.8     2.0     2.2     2.4     2.8     3.0
#     IoU      0.819   0.886   0.938   0.947   0.913   0.811   0.765
#
# so the curve peaks near 2.2 and 2.0 sits just below it, on the safer side: over-expanding
# is what starts merging neighbouring text, and that failure is worse than a slightly loose
# box. Per-project tuning lives in Project.ocr_det_params.
#
# box_thresh stays at 0.5. The yml's 0.6 is a TRAINING-eval threshold and dropped 4 of the
# 180 real regions here. thresh and limit_side_len barely moved the number (<0.002 across
# 0.2-0.4 and 736-1600) and are kept at the training values.
#
# unclip alone still leaves the box slightly INSIDE the glyphs. Measuring box area against
# the bounding hull of the ink it contains ("bloat"), unclip 2.0 with no padding scores
# 0.90 — the box is smaller than the text it is supposed to hold, which is what shows up as
# clipped ascenders and descenders. pad_v 0.15 brings that to ~1.16 with the clipped-ink
# fraction at 0.011, matching hand-corrected boxes (0.009). Beyond ~0.2 the box starts
# reaching into the next line, so the default stops short of that and dense labels are
# tuned per project.
# pad_v / pad_h are applied AFTER DBNet, as a fraction of each box's own height, along the
# box's own axes. unclip cannot do this job alone: it offsets the polygon by one distance in
# every direction, so buying enough vertical room to clear ascenders and descenders also
# stretches the box sideways into the next word. Padding separates the two, and being
# relative to box height it scales with the text rather than with the image.
DET_DEFAULTS: Dict[str, Any] = {
    "unclip_ratio": 2.0,
    "box_thresh": 0.5,
    "thresh": 0.3,
    "limit_side_len": 736,
    "limit_type": "min",
    "pad_v": 0.15,
    "pad_h": 0.03,
    # Drop a detected line whose recognised text is shorter than this. 0 = keep everything.
    #
    # A detector cannot tell the CE / UKCA / recycling marks stamped on a product label from
    # text, and no confidence threshold separates them either: on one project the CE mark
    # was read as 'C E' at 0.99, higher than several real lines. Length does separate them
    # cleanly — measured over 16 labels, real lines ran 11-49 characters and every one of
    # the 47 pictogram boxes came back 1-3, so a cut at 4 removed all 47 and kept all 224.
    # Off by default: a project whose labels really do contain two-character lines must not
    # silently lose them.
    "min_chars": 0,
}


def merge_det_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """DET_DEFAULTS overlaid with the caller's overrides, ignoring unknown keys.

    Unknown keys are dropped rather than passed through: RapidOCR forwards whatever it is
    given straight into DBPostProcess/DetPreProcess, where a typo becomes an obscure
    TypeError at the first image instead of an obvious error here.
    """
    out = dict(DET_DEFAULTS)
    for k, v in (params or {}).items():
        if k not in DET_DEFAULTS or v is None:
            continue
        out[k] = str(v) if k == "limit_type" else (
            int(v) if k in ("limit_side_len", "min_chars") else float(v))
    return out


def pad_quad(quad, pad_v: float, pad_h: float, shape) -> np.ndarray:
    """Grow one text quad along ITS OWN axes, by a fraction of its own height.

    Works in the box's local frame rather than in image x/y so a rotated or slightly skewed
    line is padded along the text direction, not diagonally. Points are ordered first
    because RapidOCR does not promise a corner order, and padding an unordered quad turns
    it inside out.
    """
    q = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if q.shape[0] != 4 or (pad_v <= 0 and pad_h <= 0):
        return q

    # tl, tr, br, bl by the usual sum/diff trick.
    ssum, sdiff = q.sum(axis=1), np.diff(q, axis=1).ravel()
    tl, br = q[np.argmin(ssum)], q[np.argmax(ssum)]
    tr, bl = q[np.argmin(sdiff)], q[np.argmax(sdiff)]

    u = (tr - tl) + (br - bl)          # text direction, averaged over both edges
    v = (bl - tl) + (br - tr)          # downward direction
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return q
    u, v = u / nu, v / nv
    h = nv / 2.0                       # the two perpendicular edges were summed above

    du, dv = u * (pad_h * h), v * (pad_v * h)
    out = np.array([tl - du - dv, tr + du - dv, br + du + dv, bl - du + dv],
                   dtype=np.float32)
    out[:, 0] = np.clip(out[:, 0], 0, shape[1] - 1)
    out[:, 1] = np.clip(out[:, 1], 0, shape[0] - 1)
    return out


class _PaddedEngine:
    """A RapidOCR that grows the boxes it returns.

    Wrapping the engine rather than padding at each call site means every consumer —
    auto-label, batch, /predict, /predict-det — gets the same boxes; and because the padding
    happens before OUR crop-and-read step, the recognizer sees the padded crop too.
    """

    def __init__(self, engine, pad_v: float, pad_h: float):
        self._engine = engine
        self.pad_v = pad_v
        self.pad_h = pad_h

    def __call__(self, img, *args, **kwargs):
        res, elapsed = self._engine(img, *args, **kwargs)
        if not res or (self.pad_v <= 0 and self.pad_h <= 0):
            return res, elapsed

        def _pad(b):
            return pad_quad(b, self.pad_v, self.pad_h, img.shape)

        first = res[0]
        # Detection-only returns bare quads; the full pipeline returns [box, text, score].
        # Sniff the shape instead of re-deriving it from the kwargs, which may be absent.
        if isinstance(first, (list, tuple)) and len(first) == 3 \
                and not isinstance(first[1], (list, tuple, np.ndarray)):
            return [[_pad(r[0]).tolist()] + list(r[1:]) for r in res], elapsed
        return [_pad(b).tolist() for b in res], elapsed

    def __getattr__(self, name):
        return getattr(self._engine, name)



class OcrEngineUnavailable(RuntimeError):
    """rapidocr-onnxruntime is missing or failed to initialise."""


def _get_engine():
    """Lazily build the RapidOCR singleton.

    Construction loads three ONNX models (~10 MB) and takes a second or two, so it is
    deferred until the first auto-label rather than paid at every server start.
    """
    global _engine
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is not None:
            return _engine
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise OcrEngineUnavailable(
                "rapidocr-onnxruntime is not installed. Run: "
                "pip install rapidocr-onnxruntime==1.4.4"
            ) from exc
        try:
            _engine = RapidOCR()
        except Exception as exc:
            raise OcrEngineUnavailable(f"Could not initialise RapidOCR: {exc}") from exc
        logger.info("RapidOCR engine ready (auto-label)")
    return _engine


_det_engines: Dict[str, Any] = {}


def get_engine_with_det(det_onnx: Optional[str],
                        det_params: Optional[Dict[str, Any]] = None):
    """A RapidOCR whose DETECTOR is a custom ONNX (a det model trained in this app).

    RapidOCR takes a det_model_path kwarg, so pointing it at our exported det ONNX reuses
    all of its DBNet pre/post-processing — no need to reimplement box extraction. What it
    does NOT do is match our training setup, so the normalization and DBPostProcess values
    are passed explicitly (see _IMAGENET_MEAN and DET_DEFAULTS above).

    Cached per (path, params) — tuning unclip_ratio from the UI must build a new engine,
    not silently reuse the one with the old threshold. det_onnx=None (or a missing file)
    falls back to the stock detector, which keeps RapidOCR's own defaults: it ships with
    that model and those values, and changing them would move existing projects' boxes.
    """
    if not det_onnx or not os.path.isfile(det_onnx):
        return _get_engine()
    p = merge_det_params(det_params)
    key = f"{os.path.abspath(det_onnx)}|{json.dumps(p, sort_keys=True)}"
    if key in _det_engines:
        return _det_engines[key]
    with _engine_lock:
        if key in _det_engines:
            return _det_engines[key]
        try:
            from rapidocr_onnxruntime import RapidOCR
            # det_model_path MUST go in the same call as the other det_* kwargs: RapidOCR
            # substitutes the stock model path whenever a det override arrives without one.
            eng = RapidOCR(
                det_model_path=det_onnx,
                det_mean=_IMAGENET_MEAN,
                det_std=_IMAGENET_STD,
                det_unclip_ratio=p["unclip_ratio"],
                det_box_thresh=p["box_thresh"],
                det_thresh=p["thresh"],
                det_limit_side_len=p["limit_side_len"],
                det_limit_type=p["limit_type"],
            )
        except Exception as exc:
            raise OcrEngineUnavailable(f"Could not load det model {det_onnx}: {exc}") from exc
        eng = _PaddedEngine(eng, p["pad_v"], p["pad_h"])
        _det_engines[key] = eng
        logger.info(f"RapidOCR with custom det model: {os.path.basename(det_onnx)} "
                    f"unclip={p['unclip_ratio']} box_thresh={p['box_thresh']} "
                    f"thresh={p['thresh']} side={p['limit_side_len']}/{p['limit_type']} "
                    f"pad_v={p['pad_v']} pad_h={p['pad_h']}")
    return eng


def _detect_then_read_custom(engine, img: np.ndarray, rec_onnx: str):
    """Detect with `engine`, then read each crop with our own rec ONNX.

    Returns RapidOCR's own (box, text, score) shape so the caller does not care which
    recognizer ran. Same two-stage split as /api/ocr/predict — RapidOCR cannot be handed
    a rec model with our sidecar charset, so rec is substituted rather than configured.
    """
    from services import ocr_converter, ocr_infer

    det_res, _ = engine(img, use_det=True, use_cls=True, use_rec=False)
    if not det_res:
        return []

    sess = ocr_infer.get_session(rec_onnx)
    crops, kept = [], []
    for b in det_res:
        box = np.array(b, dtype=np.float32)
        crop = ocr_converter.crop_quad(img, box)
        if crop is None or crop.shape[0] < 4 or crop.shape[1] < 4:
            continue
        crops.append(crop)
        kept.append(box)
    if not crops:
        return []
    return [(box, text, conf)
            for box, (text, conf) in zip(kept, sess.read_batch(crops))]


def detect_and_read(image_path: str, min_score: float = 0.5,
                    det_onnx: Optional[str] = None,
                    rec_onnx: Optional[str] = None,
                    det_params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Run det+rec on one image → LabelMe-shaped quads with transcriptions.

    Returns shapes in the exact form the annotator and save endpoint expect, in
    IMAGE-pixel coordinates. Blocking and CPU-bound — call it in a thread.
    det_onnx: use a trained detection model instead of the stock one, if given.
    rec_onnx: read the crops with a trained recognition model instead of the stock one.
    det_params: DBNet post-processing overrides for that det model (see DET_DEFAULTS).
    """
    engine = get_engine_with_det(det_onnx, det_params)

    # RapidOCR takes a path, but Windows + a non-ASCII project folder breaks its
    # cv2.imread. Decode ourselves and hand over an array.
    import cv2
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    if rec_onnx and os.path.isfile(rec_onnx):
        result = _detect_then_read_custom(engine, img, rec_onnx)
    else:
        result, _elapsed = engine(img)
    if not result:
        return []

    min_chars = int(merge_det_params(det_params)["min_chars"])
    shapes: List[Dict[str, Any]] = []
    for box, text, score in result:
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0
        if score < min_score:
            continue
        if min_chars and len((text or "").strip()) < min_chars:
            continue
        pts = [[float(x), float(y)] for x, y in box]
        if len(pts) != 4:
            continue
        shapes.append({
            "label": "text",
            "shape_type": "polygon",
            "points": pts,
            "transcription": (text or "").strip(),
            "difficult": False,
            "score": round(score, 4),
        })
    return shapes
