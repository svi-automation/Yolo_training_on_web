"""
OCR dataset builder — LabelMe quads → PaddleOCR recognition training set.

PPOCRLabel does this step in the reference workflow; VisionForge has to do it itself.
For each annotated image it perspective-warps every 4-point quad into an upright crop,
then writes the label files PaddleOCR's rec dataloader expects:

    data/datasets/{id}_{name}/ocr/
      Label.txt           PPOCRLabel det format (kept for round-trip fidelity)
      crop_img/*.jpg      one warped crop per quad
      rec_gt.txt          "crop_img/x.jpg\\tTEXT"  (one TAB, forward slashes, UTF-8)
      rec_train.txt       ─┬─ the split, with ABSOLUTE paths (the yml points at these)
      rec_val.txt         ─┘
      dict.txt            the language charset
      convert_report.json what was skipped and why

Two things here are easy to get wrong and fail *silently*:

  * Crop orientation. PaddleOCR rotates tall crops 90° at INFERENCE time
    (get_rotate_crop_image: `if h/w >= 1.5: rot90`). If training crops are not rotated
    by the same rule, vertical text is learned sideways and inference quietly disagrees
    with training. We mirror the rule exactly.
  * Out-of-charset characters. PaddleOCR drops them without a word, so the model can
    never learn them and accuracy silently caps. We report them instead.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

# PaddleOCR's own threshold in get_rotate_crop_image — do not "improve" it.
_ROTATE_RATIO = 1.5


# ── Windows/Unicode-safe image IO ────────────────────────────────────────────
# paths.sanitize() keeps non-ASCII, so a Thai project name yields a folder that
# cv2.imread/imwrite cannot open on Windows. Always go through numpy.

def imread_unicode(path: str) -> Optional[np.ndarray]:
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray, quality: int = 95) -> bool:
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


# ── Geometry ─────────────────────────────────────────────────────────────────

def order_quad(pts: np.ndarray) -> np.ndarray:
    """Canonicalise 4 corners to TL, TR, BR, BL.

    Points arrive in arbitrary order — the annotator lets you click corners any way
    round, and RapidOCR has its own convention. Sum/difference trick: x+y is smallest
    at the top-left and largest at the bottom-right; y-x separates the other two.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([
        pts[np.argmin(s)],   # TL
        pts[np.argmin(d)],   # TR
        pts[np.argmax(s)],   # BR
        pts[np.argmax(d)],   # BL
    ], dtype=np.float32)


def crop_quad(img: np.ndarray, pts) -> Optional[np.ndarray]:
    """Perspective-warp a quad to an upright crop, applying PaddleOCR's rotation rule."""
    src = order_quad(pts)

    w = int(max(np.linalg.norm(src[0] - src[1]), np.linalg.norm(src[3] - src[2])))
    h = int(max(np.linalg.norm(src[0] - src[3]), np.linalg.norm(src[1] - src[2])))
    if w < 1 or h < 1:
        return None

    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(img, m, (w, h),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)

    # Vertical text: rotate upright, exactly as PaddleOCR does at inference.
    if crop.shape[0] * 1.0 / max(crop.shape[1], 1) >= _ROTATE_RATIO:
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


# ── Conversion ───────────────────────────────────────────────────────────────

#: The rec widths the training UI offers.
REC_WIDTHS = [320, 640, 960, 1280, 1600]
REC_HEIGHTS = [32, 48, 64]


def suggest_rec_size(crop_dims: List[Tuple[int, int]],
                     default_height: int = 48,
                     coverage_target: float = 0.95) -> Dict[str, Any]:
    """Derive the rec input size from the actual crops.

    This is the one training setting the images genuinely determine. PaddleOCR resizes a
    crop to the model height and then, if the result is wider than the model width,
    *squashes* it to fit (`resize_norm_img`: `if ceil(imgH*ratio) > imgW: resized_w = imgW`).
    So a long line trained at a too-narrow width is horizontally crushed — it still trains,
    reports a loss, and reads nothing back. Nothing warns you.

    Height: the pretrained checkpoints are 48-tall, so only move to 64 when the crops are
    genuinely tall enough to carry the extra detail (the reference config uses 64 for
    tall part markings).
    Width: pick the smallest offered width that fits `coverage_target` of the lines
    without squashing.
    """
    if not crop_dims:
        return {}

    heights = sorted(h for _, h in crop_dims)
    med_h = heights[len(heights) // 2]
    # Only step up to 64 if the source crops actually carry that much vertical detail;
    # upsampling a 30px line to 64 adds cost and no information.
    rec_h = 64 if med_h >= 56 and 64 in REC_HEIGHTS else default_height

    # Width each crop needs at rec_h, rounded to the sampler's 8px grid.
    needed = sorted(
        max(8, int(math.ceil((rec_h * w / max(h, 1)) / 8.0) * 8))
        for w, h in crop_dims
    )
    n = len(needed)
    coverage = {str(c): round(sum(1 for x in needed if x <= c) / n, 4) for c in REC_WIDTHS}
    rec_w = next((c for c in REC_WIDTHS if coverage[str(c)] >= coverage_target), REC_WIDTHS[-1])

    p = lambda q: needed[min(n - 1, int(q * n))]
    return {
        "suggested_rec_height": rec_h,
        "suggested_rec_width": rec_w,
        "width_coverage": coverage,          # {width: fraction of lines that fit unsquashed}
        "median_crop_height_px": med_h,
        "needed_width_median": p(0.50),
        "needed_width_p95": p(0.95),
        "needed_width_max": needed[-1],
        # Lines that would still be squashed at the suggested width.
        "squashed_at_suggested": sum(1 for x in needed if x > rec_w),
    }


def _load_dict(dict_path: str) -> List[str]:
    """PaddleOCR reads the charset one character per line (a blank line = the space char)."""
    chars: List[str] = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            chars.append(line.rstrip("\n").rstrip("\r"))
    return chars


def convert_project_to_rec(
    project_id: int,
    img_dir: str,
    ann_dir: str,
    dataset_dir: str,
    dict_src: str,
    *,
    train_split: float = 0.8,
    seed: int = 42,
    group_by_image: bool = True,
    include_difficult: bool = False,
    min_crop_side: int = 4,
    use_space_char: bool = True,
    default_rec_height: int = 48,   # the language's native height; only for the suggestion
) -> Dict[str, Any]:
    """Build the rec dataset. Blocking and cv2-bound — run it in an executor.

    `dataset_dir` is the project's dataset folder; everything is written under its
    `ocr/` subdir so it can never collide with a YOLO dataset for the same project.
    """
    out_dir = Path(dataset_dir) / "ocr"
    crop_dir = out_dir / "crop_img"
    if crop_dir.exists():
        shutil.rmtree(crop_dir, ignore_errors=True)   # stale crops would pollute rec_gt
    crop_dir.mkdir(parents=True, exist_ok=True)

    charset = set(_load_dict(dict_src))
    if use_space_char:
        charset.add(" ")

    label_lines: List[Tuple[str, str]] = []          # (stem, Label.txt line) per image
    rec_rows: List[Tuple[str, str, str]] = []        # (crop_rel, text, source_stem)
    crop_dims: List[Tuple[int, int]] = []            # (w, h) of every written crop
    skipped = Counter()
    oov = Counter()
    max_len = 0

    ann_files = sorted(Path(ann_dir).glob("*.json")) if os.path.isdir(ann_dir) else []

    for ann_path in ann_files:
        try:
            with open(ann_path, "r", encoding="utf-8") as f:
                ann = json.load(f)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            skipped["bad_json"] += 1
            continue

        shapes = ann.get("shapes") or []
        if not shapes:
            continue

        stem = ann_path.stem
        img_path = _resolve_image(img_dir, ann, stem)
        if not img_path:
            skipped["missing_image"] += 1
            continue

        img = imread_unicode(img_path)
        if img is None:
            skipped["missing_image"] += 1
            continue

        det_regions = []
        for k, s in enumerate(shapes):
            pts = s.get("points") or []
            if len(pts) != 4:
                skipped["not_a_quad"] += 1
                continue

            text = (s.get("transcription") or s.get("description") or "").strip()
            difficult = bool(s.get("difficult"))

            # Label.txt keeps every quad — it is the det-format record of what was
            # labelled, independent of what we choose to train recognition on.
            det_regions.append({
                "transcription": text,
                "points": [[int(round(p[0])), int(round(p[1]))] for p in pts],
                "difficult": difficult,
            })

            if not text:
                skipped["no_text"] += 1
                continue
            if difficult and not include_difficult:
                skipped["difficult"] += 1
                continue

            crop = crop_quad(img, pts)
            if crop is None or crop.shape[0] < min_crop_side or crop.shape[1] < min_crop_side:
                skipped["tiny"] += 1
                continue

            crop_name = f"{stem}_crop_{k}.jpg"
            if not imwrite_unicode(str(crop_dir / crop_name), crop):
                skipped["write_failed"] += 1
                continue

            for ch in text:
                if ch not in charset:
                    oov[ch] += 1
            max_len = max(max_len, len(text))
            # Crop geometry drives the rec input size — see suggest_rec_size().
            crop_dims.append((crop.shape[1], crop.shape[0]))   # (w, h) after warp+rot90
            rec_rows.append((f"crop_img/{crop_name}", text, stem))

        if det_regions:
            rel_img = os.path.relpath(img_path, out_dir).replace("\\", "/")
            # Keep the stem so det labels can be split by the same image partition as rec.
            # Detection uses EVERY box (points), including ones whose transcription is
            # empty — it only needs to know where text is, not what it says.
            label_lines.append((stem, f"{rel_img}\t{json.dumps(det_regions, ensure_ascii=False)}"))

    if not rec_rows:
        raise ValueError(
            "No usable crops. Every box needs a transcription — boxes without text "
            f"are skipped. Skipped: {dict(skipped) or 'nothing'}"
        )
    if len(rec_rows) < 2:
        # A one-row dataset cannot yield a non-empty val split, and PaddleOCR's Eval
        # dataloader on an empty label file reports no metric at all — the run would
        # look like it trained and tell you nothing. Fail here, loudly, instead.
        raise ValueError(
            f"Only {len(rec_rows)} usable crop — need at least 2 (one to train, one to "
            f"validate). Label more text boxes. Skipped: {dict(skipped) or 'nothing'}"
        )

    # ── Split ────────────────────────────────────────────────────────────────
    # Group by SOURCE IMAGE, not by crop line. Crops from one photo share print,
    # lighting and pose; splitting them across train/val leaks and inflates val
    # accuracy. This reads lower than the reference's number — and is honest.
    rng = random.Random(seed)
    if group_by_image:
        stems = sorted({r[2] for r in rec_rows})
        rng.shuffle(stems)
        n_train = max(1, min(len(stems) - 1, round(len(stems) * train_split))) \
            if len(stems) > 1 else 1
        train_stems = set(stems[:n_train])
        train_rows = [r for r in rec_rows if r[2] in train_stems]
        val_rows = [r for r in rec_rows if r[2] not in train_stems]
        if not val_rows:      # single source image: fall back rather than emit an empty val
            logger.warning("Only one source image — falling back to a per-crop split")
            group_by_image = False

    if not group_by_image:
        rows = list(rec_rows)
        rng.shuffle(rows)
        n_train = max(1, min(len(rows) - 1, round(len(rows) * train_split)))
        train_rows, val_rows = rows[:n_train], rows[n_train:]

    train_stems = {r[2] for r in train_rows}
    val_stems = {r[2] for r in val_rows}
    leaked = train_stems & val_stems if group_by_image else set()

    # ── Write ────────────────────────────────────────────────────────────────
    def _write_rec(path: Path, rows) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for rel, text, _ in rows:
                f.write(f"{rel}\t{text}\n")

    _write_rec(out_dir / "rec_gt.txt", rec_rows)
    _write_rec(out_dir / "rec_train.txt", train_rows)
    _write_rec(out_dir / "rec_val.txt", val_rows)

    with open(out_dir / "Label.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(line for _, line in label_lines) + ("\n" if label_lines else ""))

    # ── Detection labels ─────────────────────────────────────────────────────
    # Same Label.txt lines, split into det_train/det_val by the SAME image partition as
    # rec, so a source photo never lands in both. An image whose boxes all lack a
    # transcription is not in the rec split; it goes to det train (it is still a valid
    # detection sample). data_dir for the det yml is this ocr/ folder.
    det_train = [ln for st, ln in label_lines if st not in val_stems]
    det_val = [ln for st, ln in label_lines if st in val_stems]
    if not det_val and det_train:          # tiny set: borrow one image for det eval
        det_val = [det_train.pop()]

    def _write_lines(path: Path, lines) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    _write_lines(out_dir / "det_train.txt", det_train)
    _write_lines(out_dir / "det_val.txt", det_val)

    # Copy the charset next to the data: the run's yml points at THIS file, so the
    # exported model can never drift from the dict it was trained with.
    shutil.copyfile(dict_src, out_dir / "dict.txt")

    report = {
        "dataset_dir": str(out_dir),
        "images_with_labels": len(label_lines),
        "det_train_images": len(det_train),
        "det_val_images": len(det_val),
        "crops_total": len(rec_rows),
        "train_crops": len(train_rows),
        "val_crops": len(val_rows),
        "train_images": len(train_stems),
        "val_images": len(val_stems),
        "group_by_image": group_by_image,
        "seed": seed,
        "train_split": train_split,
        "leaked_images": sorted(leaked),
        "max_text_length": max_len,
        "charset_size": len(charset),
        "oov_chars": [{"char": c, "count": n} for c, n in oov.most_common()],
        "skipped": dict(skipped),
        # Training sizes derived from the crops themselves — the Train page prefills from
        # these instead of guessing 320 (which silently squashes long lines).
        **suggest_rec_size(crop_dims, default_height=default_rec_height),
    }
    with open(out_dir / "convert_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"OCR convert p{project_id}: {len(rec_rows)} crops "
                f"({len(train_rows)} train / {len(val_rows)} val) from {len(label_lines)} images"
                + (f" — {len(oov)} OOV char(s)!" if oov else ""))
    return report


def _resolve_image(img_dir: str, ann: Dict[str, Any], stem: str) -> Optional[str]:
    """Find the source image for an annotation.

    imagePath is stored relative to the annotation file and can go stale after a project
    rename, so fall back to matching the annotation's stem against the images folder.
    """
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"):
        p = os.path.join(img_dir, stem + ext)
        if os.path.isfile(p):
            return p
    raw = ann.get("imagePath")
    if raw:
        p = os.path.join(img_dir, os.path.basename(str(raw)))
        if os.path.isfile(p):
            return p
    return None


def load_report(dataset_dir: str) -> Optional[Dict[str, Any]]:
    p = Path(dataset_dir) / "ocr" / "convert_report.json"
    if not p.is_file():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def read_split(dataset_dir: str, split: str) -> List[Dict[str, str]]:
    """Parse rec_train.txt / rec_val.txt back into rows for the crop browser."""
    p = Path(dataset_dir) / "ocr" / f"rec_{split}.txt"
    if not p.is_file():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            rel, text = line.split("\t", 1)
            rows.append({"crop": rel, "transcription": text})
    return rows
