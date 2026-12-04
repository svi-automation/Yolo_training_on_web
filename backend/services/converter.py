"""
Converter Service — LabelMe JSON → YOLO format

Detection format per line:
  class_id  cx  cy  w  h    (all normalized 0-1)

Segmentation format per line:
  class_id  x1 y1 x2 y2 ... xn yn   (all normalized 0-1)

Output structure:
  dataset/
    images/
      train/  val/  test/
    labels/
      train/  val/  test/
    dataset.yaml
"""
import os
import io
import json
import glob
import math
import base64
import shutil
import random
import re
import asyncio
from pathlib import Path
from loguru import logger
import numpy as np
from PIL import Image, ImageDraw
import skimage.measure

from services.labelme_service import parse_labelme_json

# Special label name for ignore/mask regions
IGNORE_LABEL = "__ignore__"


# ── Shape helpers ─────────────────────────────────────────────────────────────

def circle_to_polygon(points: list, n_vertices: int = 36) -> list:
    """
    Convert a LabelMe circle (2 points: [center, edge]) to a polygon with
    n_vertices points.
    """
    cx, cy = points[0]
    ex, ey = points[1]
    r = math.hypot(ex - cx, ey - cy)
    poly = []
    for i in range(n_vertices):
        angle = 2 * math.pi * i / n_vertices
        poly.append([cx + r * math.cos(angle), cy + r * math.sin(angle)])
    return poly


def mask_to_polygons(shape: dict) -> list[list]:
    """
    Decode base64 PNG mask and extract contour polygons.
    Returns list of polygons (each polygon is a list of [x, y] points).
    The mask origin offset is taken from shape["points"][0].
    """
    mask_b64 = shape.get("mask")
    if not mask_b64:
        return []

    # Decode base64 PNG to boolean mask
    mask_bytes = base64.b64decode(mask_b64)
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
    mask_arr = np.array(mask_img) > 0  # boolean mask (LabelMe stores 0/1 values)

    # Origin offset
    ox, oy = 0.0, 0.0
    if shape.get("points") and len(shape["points"]) > 0:
        ox, oy = shape["points"][0]

    # Extract contours using skimage (same as LabelMe uses for rendering)
    contours = skimage.measure.find_contours(np.pad(mask_arr, pad_width=1))

    polygons = []
    for contour in contours:
        # contour is (N, 2) array of (row, col) i.e. (y, x)
        # Subtract 1 for the padding offset, then add the mask origin
        poly = []
        for row, col in contour:
            poly.append([float(col - 1 + ox), float(row - 1 + oy)])
        # YOLO needs at least 3 points for a valid polygon
        if len(poly) >= 3:
            polygons.append(poly)

    return polygons


def shape_to_polygon(shape: dict) -> list:
    """
    Convert any LabelMe shape to a polygon point list.
    - rectangle  → 4 corners from 2 diagonal points
    - circle     → 36-point approximation
    - polygon    → as-is
    - mask       → returns [] (use mask_to_polygons instead)
    - other      → bounding box corners
    """
    pts = shape["points"]
    st  = shape.get("shape_type", "polygon")

    if st == "rectangle" and len(pts) == 2:
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    if st == "circle" and len(pts) == 2:
        return circle_to_polygon(pts)

    if st == "mask":
        # Mask shapes should be handled via mask_to_polygons()
        return []

    if st in ("polygon", "linestrip"):
        return pts

    # fallback: bounding box corners
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def polygon_to_bbox(points: list) -> tuple:
    """Convert polygon points to bounding box (x_min, y_min, x_max, y_max)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_to_yolo(x_min, y_min, x_max, y_max, img_w, img_h) -> tuple:
    """Convert absolute bbox to YOLO normalized (cx, cy, w, h)."""
    cx = (x_min + x_max) / 2 / img_w
    cy = (y_min + y_max) / 2 / img_h
    w  = (x_max - x_min) / img_w
    h  = (y_max - y_min) / img_h
    return round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)


def points_to_yolo_seg(points: list, img_w: int, img_h: int) -> str:
    """Convert polygon points to YOLO segmentation flat normalized list."""
    flat = []
    for x, y in points:
        flat.append(round(max(0.0, min(1.0, x / img_w)), 6))
        flat.append(round(max(0.0, min(1.0, y / img_h)), 6))
    return " ".join(map(str, flat))


# ── Ignore-mask helper ────────────────────────────────────────────────────────

def apply_ignore_mask(img_path: str, dst_path: str, ignore_shapes: list) -> None:
    """
    Black out (fill with black) the ignore regions on the image and save to dst_path.
    ignore_shapes: list of shape dicts with "points" and "shape_type" keys.
    """
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for shape in ignore_shapes:
        poly = shape_to_polygon(shape)
        # Convert to list of tuples for PIL
        coords = [(int(round(x)), int(round(y))) for x, y in poly]
        if len(coords) >= 3:
            draw.polygon(coords, fill=(0, 0, 0))
        elif len(coords) == 2:
            # Fallback: draw a filled rectangle from 2 points
            draw.rectangle([coords[0], coords[1]], fill=(0, 0, 0))

    img.save(dst_path)


# ── Main converter ────────────────────────────────────────────────────────────

# Synthetic copies made by the augmentation / copy-paste tools: aug_<n>_<orig>,
# cp_<orig>, cp<n>_<orig>. Stripping the prefix gives the real board they came from.
_SYNTHETIC_PREFIX = re.compile(r"^(?:aug_\d+_|cp\d*_)")


def _board_of(path: str) -> str:
    return _SYNTHETIC_PREFIX.sub("", Path(path).stem)


def _is_synthetic(path: str) -> bool:
    return bool(_SYNTHETIC_PREFIX.match(Path(path).stem))


async def convert_project_to_yolo(
    project_id: int,
    img_dir: str,
    ann_dir: str,
    dataset_dir: str,
    labels: list,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    task: str = "detect",          # "detect" | "segment"
    apply_ignore: bool = True,     # mask out __ignore__ regions in images
) -> dict:
    """
    Convert all LabelMe JSON annotations to YOLO format dataset.
    Returns summary dict with dataset.yaml path and counts.
    """
    label_map = {name: idx for idx, name in enumerate(labels)}
    is_seg = (task == "segment")

    # Collect all valid images
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = []
    if os.path.exists(img_dir):
        for f in os.listdir(img_dir):
            if Path(f).suffix.lower() in valid_extensions:
                image_files.append(os.path.join(img_dir, f))

    if not image_files:
        raise ValueError("No images found in project directory.")

    # Pre-scan each image's class set so the split can guarantee every class is
    # represented in val (and test) — a plain random split can leave rare classes
    # out of val entirely, making their metrics meaningless.
    img_classes: dict[str, set] = {}
    for img_path in image_files:
        stem = Path(img_path).stem
        jp = os.path.join(ann_dir, f"{stem}.json")
        cls_set = set()
        if os.path.exists(jp):
            try:
                ann = parse_labelme_json(jp)
                for sh in ann.get("shapes", []):
                    lbl = sh.get("label")
                    if lbl in label_map:
                        cls_set.add(label_map[lbl])
            except Exception:
                pass
        img_classes[img_path] = cls_set

    # Split by BOARD, not by file.
    #
    # Synthetic images (aug_<n>_<orig>, cp_<orig>, cp<n>_<orig>) are copies of a real
    # board with a few defects moved or the frame warped. Splitting file by file puts a
    # board in train and its copy in val, so val scores the model on boards it trained on.
    # Measured on one CMU coating run: 36 of 83 val images had their exact board in train,
    # and the reported mAP was inflated accordingly.
    #
    # So files are grouped by the board they came from and whole groups go to one split.
    # A board's synthetic copies only ever TRAIN: in val/test they are dropped, because a
    # metric computed on synthetic pixels says nothing about real parts. Projects with no
    # synthetic files get one-image groups, i.e. exactly the old per-file split.
    groups: dict[str, list] = {}
    for p in image_files:
        groups.setdefault(_board_of(p), []).append(p)
    grp_classes = {b: set().union(*(img_classes[p] for p in ps)) for b, ps in groups.items()}

    # Fixed seed: the same boards land in val on every convert, so runs are comparable and
    # synthetic images can be built only from train boards without leaking val defects.
    keys = sorted(groups)
    random.Random(project_id).shuffle(keys)
    n_real = sum(1 for p in image_files if not _is_synthetic(p))
    n_val = round(n_real * val_split)
    n_test = round(n_real * test_split)

    def _real(b: str) -> int:
        return sum(1 for p in groups[b] if not _is_synthetic(p))

    gsplits: dict[str, list] = {"train": [], "val": [], "test": []}
    filled = {"val": 0, "test": 0}
    for b in keys:
        if _real(b) and filled["val"] < n_val:
            gsplits["val"].append(b)
            filled["val"] += _real(b)
        elif _real(b) and filled["test"] < n_test:
            gsplits["test"].append(b)
            filled["test"] += _real(b)
        else:
            gsplits["train"].append(b)      # includes synthetic-only groups

    all_classes = set().union(*grp_classes.values()) if grp_classes else set()

    def _count(split: str, cls: int) -> int:
        return sum(1 for b in gsplits[split] if cls in grp_classes[b])

    def _move(src: str, dst: str, cls: int) -> bool:
        """Move one board carrying `cls` from src→dst, keeping ≥1 in src.

        Boards moving into val/test must have a real image — a synthetic-only group
        would contribute nothing there once its synthetic files are dropped."""
        for b in list(gsplits[src]):
            if cls in grp_classes[b] and _count(src, cls) > 1 and (dst == "train" or _real(b)):
                gsplits[src].remove(b)
                gsplits[dst].append(b)
                return True
        return False

    # Guarantee every class that has ≥2 boards appears in BOTH train and val
    # (and test when a test split is requested). Classes on a single board
    # can only live in one split — left wherever they landed.
    want_test = bool(gsplits["test"])
    for cls in sorted(all_classes):
        carriers = sum(1 for b in groups if cls in grp_classes[b])
        if carriers < 2:
            continue
        if _count("val", cls) == 0:
            _move("train", "val", cls)
        if _count("train", cls) == 0:
            _move("val", "train", cls)
        if want_test and carriers >= 3 and _count("test", cls) == 0:
            # Pull into test from whichever split can spare a carrier.
            _move("train", "test", cls) or _move("val", "test", cls)

    # Single-board classes must live in train (never waste the only sample on
    # val/test where it can't be learned).
    for cls in sorted(all_classes):
        carriers = [b for b in groups if cls in grp_classes[b]]
        if len(carriers) != 1:
            continue
        b = carriers[0]
        for other in ("val", "test"):
            if b in gsplits[other]:
                gsplits[other].remove(b)
                gsplits["train"].append(b)
                break

    # Boards the user pinned to train: <ann_dir>/_force_train.txt, one image name per line
    # ('#' comments ok). Their synthetic copies follow them. For defect types val has but
    # train never saw — such a board teaches more in train than it measures in val.
    # Applied last, so it wins over the class guarantees above.
    force_path = os.path.join(ann_dir, "_force_train.txt")
    if os.path.exists(force_path):
        with open(force_path, encoding="utf-8") as f:
            forced = {_board_of(ln.strip()) for ln in f if ln.strip() and not ln.lstrip().startswith("#")}
        moved = 0
        for s in ("val", "test"):
            for b in [b for b in gsplits[s] if b in forced]:
                gsplits[s].remove(b)
                gsplits["train"].append(b)
                moved += 1
        logger.info(f"_force_train.txt: {moved} board(s) moved to train ({len(forced)} listed)")

    splits = {
        "train": [p for b in gsplits["train"] for p in groups[b]],
        "val":   [p for b in gsplits["val"] for p in groups[b] if not _is_synthetic(p)],
        "test":  [p for b in gsplits["test"] for p in groups[b] if not _is_synthetic(p)],
    }
    synthetic_dropped = sum(1 for s in ("val", "test") for b in gsplits[s]
                            for p in groups[b] if _is_synthetic(p))
    if synthetic_dropped:
        logger.info(f"Split by board: {len(groups)} boards; {synthetic_dropped} synthetic "
                    f"copies of val/test boards left out so evaluation stays on real images")

    # Clear and recreate output dirs so stale files from prior runs don't linger
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            split_dir = os.path.join(dataset_dir, sub, split)
            if os.path.exists(split_dir):
                shutil.rmtree(split_dir)
            os.makedirs(split_dir)

    counts = {"train": 0, "val": 0, "test": 0}
    skipped = 0

    for split, files in splits.items():
        for img_path in files:
            img_name = os.path.basename(img_path)
            stem = Path(img_name).stem
            json_path = os.path.join(ann_dir, f"{stem}.json")
            
            lines = []
            ignore_shapes = []
            has_annotation = os.path.exists(json_path)

            if has_annotation:
                try:
                    ann = parse_labelme_json(json_path)

                    img_w = ann.get("image_width", 0)
                    img_h = ann.get("image_height", 0)

                    if img_w == 0 or img_h == 0:
                        logger.warning(f"Zero dimensions in {json_path}, skipping image")
                        skipped += 1
                        continue

                    for shape in ann.get("shapes", []):
                        lbl = shape.get("label")

                        # Collect __ignore__ shapes separately
                        if lbl == IGNORE_LABEL:
                            ignore_shapes.append(shape)
                            continue

                        if not lbl or lbl not in label_map:
                            logger.warning(f"Unknown or missing label '{lbl}' in {json_path}, skipping shape")
                            continue
                        class_id = label_map[lbl]

                        st = shape.get("shape_type", "polygon")

                        # Mask shapes: decode PNG mask → contour polygons
                        if st == "mask" and shape.get("mask"):
                            polys = mask_to_polygons(shape)
                            for poly in polys:
                                if is_seg:
                                    seg_str = points_to_yolo_seg(poly, img_w, img_h)
                                    lines.append(f"{class_id} {seg_str}")
                                else:
                                    x_min, y_min, x_max, y_max = polygon_to_bbox(poly)
                                    cx, cy, w, h = bbox_to_yolo(x_min, y_min, x_max, y_max, img_w, img_h)
                                    cx, cy = min(max(cx, 0), 1), min(max(cy, 0), 1)
                                    w,  h  = min(max(w,  0), 1), min(max(h,  0), 1)
                                    lines.append(f"{class_id} {cx} {cy} {w} {h}")
                            continue

                        poly = shape_to_polygon(shape)
                        if not poly:
                            continue

                        if is_seg:
                            # YOLO segmentation: class_id x1 y1 x2 y2 ... xn yn
                            seg_str = points_to_yolo_seg(poly, img_w, img_h)
                            lines.append(f"{class_id} {seg_str}")
                        else:
                            # YOLO detection: class_id cx cy w h
                            x_min, y_min, x_max, y_max = polygon_to_bbox(poly)
                            cx, cy, w, h = bbox_to_yolo(x_min, y_min, x_max, y_max, img_w, img_h)
                            cx, cy = min(max(cx, 0), 1), min(max(cy, 0), 1)
                            w,  h  = min(max(w,  0), 1), min(max(h,  0), 1)
                            lines.append(f"{class_id} {cx} {cy} {w} {h}")
                except Exception as e:
                    logger.warning(f"Skipping {json_path} due to error: {e}")
                    skipped += 1
                    continue

            # Copy image — apply ignore mask if there are __ignore__ regions
            dst_img = os.path.join(dataset_dir, "images", split, img_name)
            if apply_ignore and ignore_shapes:
                apply_ignore_mask(img_path, dst_img, ignore_shapes)
                logger.debug(f"Applied {len(ignore_shapes)} ignore mask(s) to {img_name}")
            else:
                shutil.copy2(img_path, dst_img)

            # Write label file (empty for background images)
            label_file = os.path.join(dataset_dir, "labels", split, f"{stem}.txt")
            with open(label_file, "w") as f:
                if lines:
                    f.write("\n".join(lines))
                else:
                    f.write("")

            counts[split] += 1

    # Write dataset.yaml — only reference test when it actually has images.
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    task_key  = "segment" if is_seg else "detect"
    test_line = "test:  images/test\n" if counts["test"] > 0 else ""
    yaml_content = f"""# VisionForge — Auto-generated YOLO dataset config
path: {os.path.abspath(dataset_dir)}

train: images/train
val:   images/val
{test_line}
nc: {len(labels)}
names: {json.dumps(labels)}
task: {task_key}
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    logger.info(
        f"Conversion done [{task_key}] — train:{counts['train']} val:{counts['val']} "
        f"test:{counts['test']} skipped:{skipped}"
    )

    return {
        "dataset_yaml": yaml_path,
        "train_count":  counts["train"],
        "val_count":    counts["val"],
        "test_count":   counts["test"],
        "labels":       labels,
    }


