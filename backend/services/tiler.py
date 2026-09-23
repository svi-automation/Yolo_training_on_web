"""
Pre-tiling service: slice a YOLO dataset into smaller overlapping tiles.
Useful for detecting very small defects that get lost at low resolution.

Detection labels (cx cy w h) are properly clipped to each tile.
Segmentation labels (polygon) are adjusted to tile-relative coordinates.
"""
import os
import shutil
from pathlib import Path
from typing import Callable, List, Tuple

from loguru import logger


def _tile_starts(img_dim: int, tile_size: int, stride: int) -> List[int]:
    """Return tile start positions along one axis, always ending at the image edge."""
    if img_dim <= tile_size:
        return [0]
    positions = list(range(0, img_dim - tile_size, stride))
    positions.append(img_dim - tile_size)
    return sorted(set(positions))


def _clip_box(bx0: float, by0: float, bx1: float, by1: float,
              tx0: int, ty0: int, tx1: int, ty1: int,
              min_visibility: float) -> Tuple[float, float, float, float] | None:
    """
    Clip a bounding box to a tile.
    Returns (cx, cy, w, h) in tile-relative pixels, or None if not visible enough.
    """
    cx0 = max(bx0, tx0)
    cy0 = max(by0, ty0)
    cx1 = min(bx1, tx1)
    cy1 = min(by1, ty1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    orig_area = (bx1 - bx0) * (by1 - by0)
    if orig_area > 0 and ((cx1 - cx0) * (cy1 - cy0)) / orig_area < min_visibility:
        return None
    return cx0, cy0, cx1, cy1


def _clip_polygon(pts: List[Tuple[float, float]],
                  tx0: int, ty0: int, tx1: int, ty1: int) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman polygon clipping to an axis-aligned rectangle."""
    def clip_edge(poly, x0, y0, x1, y1):
        # Edge vector
        dx, dy = x1 - x0, y1 - y0
        result = []
        n = len(poly)
        for i in range(n):
            cur = poly[i]
            prv = poly[i - 1]
            # inside = point is on the correct side of the edge
            def inside(p):
                return (dx * (p[1] - y0) - dy * (p[0] - x0)) >= 0
            if inside(cur):
                if not inside(prv):
                    # intersection
                    t = ((x0 - prv[0]) * dy - (y0 - prv[1]) * dx) / \
                        ((cur[0] - prv[0]) * dy - (cur[1] - prv[1]) * dx + 1e-12)
                    result.append((prv[0] + t * (cur[0] - prv[0]),
                                   prv[1] + t * (cur[1] - prv[1])))
                result.append(cur)
            elif inside(prv):
                t = ((x0 - prv[0]) * dy - (y0 - prv[1]) * dx) / \
                    ((cur[0] - prv[0]) * dy - (cur[1] - prv[1]) * dx + 1e-12)
                result.append((prv[0] + t * (cur[0] - prv[0]),
                               prv[1] + t * (cur[1] - prv[1])))
        return result

    # Clip against each edge of the rectangle
    poly = list(pts)
    poly = clip_edge(poly, tx0, ty0, tx1, ty0)  # bottom
    poly = clip_edge(poly, tx1, ty0, tx1, ty1)  # right
    poly = clip_edge(poly, tx1, ty1, tx0, ty1)  # top
    poly = clip_edge(poly, tx0, ty1, tx0, ty0)  # left
    return poly


def tile_dataset(
    src_dataset_dir: str,
    dst_dataset_dir: str,
    tile_size: int = 640,
    overlap: float = 0.2,
    min_visibility: float = 0.1,
    log_fn: Callable[[str], None] = logger.info,
) -> str:
    """
    Tile a YOLO dataset.

    Reads dataset.yaml from src_dataset_dir, slices every image into
    tile_size×tile_size tiles with the given overlap ratio, adjusts YOLO
    labels to tile-relative coordinates, and writes everything to
    dst_dataset_dir.

    Returns the path to the new dataset.yaml.
    """
    try:
        from PIL import Image
        import yaml
    except ImportError as e:
        raise RuntimeError(f"Pre-tiling requires Pillow and PyYAML: {e}")

    src = Path(src_dataset_dir)
    dst = Path(dst_dataset_dir)

    src_yaml_path = src / "dataset.yaml"
    if not src_yaml_path.exists():
        raise FileNotFoundError(f"dataset.yaml not found in {src}")

    with open(src_yaml_path) as f:
        ds_cfg = yaml.safe_load(f)

    stride = max(1, int(tile_size * (1 - overlap)))
    log_fn(f"[tiler] tile_size={tile_size}  overlap={overlap:.0%}  stride={stride}px  min_visibility={min_visibility:.0%}")

    if dst.exists():
        shutil.rmtree(dst)

    _IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    splits = [s for s in ("train", "val", "test") if (src / "images" / s).is_dir()]

    total_src = total_dst = 0

    for split in splits:
        img_src_dir = src / "images" / split
        lbl_src_dir = src / "labels" / split
        img_dst_dir = dst / "images" / split
        lbl_dst_dir = dst / "labels" / split
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)

        img_files = [f for f in img_src_dir.iterdir() if f.suffix.lower() in _IMG_EXTS]
        split_tiles = 0

        for img_path in img_files:
            total_src += 1
            img = Image.open(img_path).convert("RGB")
            W, H = img.size

            # Load labels
            lbl_path = lbl_src_dir / (img_path.stem + ".txt")
            raw_labels: List[List[str]] = []
            if lbl_path.exists():
                with open(lbl_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            raw_labels.append(parts)

            xs = _tile_starts(W, tile_size, stride)
            ys = _tile_starts(H, tile_size, stride)

            for row, y0 in enumerate(ys):
                for col, x0 in enumerate(xs):
                    x1 = min(x0 + tile_size, W)
                    y1 = min(y0 + tile_size, H)
                    tw = x1 - x0
                    th = y1 - y0

                    tile_label_lines: List[str] = []

                    for parts in raw_labels:
                        if len(parts) < 5:
                            continue
                        cls_id = parts[0]
                        try:
                            vals = [float(v) for v in parts[1:]]
                        except ValueError:
                            continue

                        if len(vals) == 4:
                            # --- Detection ---
                            cx_n, cy_n, bw_n, bh_n = vals
                            abs_cx = cx_n * W
                            abs_cy = cy_n * H
                            abs_bw = bw_n * W
                            abs_bh = bh_n * H

                            bx0 = abs_cx - abs_bw / 2
                            by0 = abs_cy - abs_bh / 2
                            bx1 = abs_cx + abs_bw / 2
                            by1 = abs_cy + abs_bh / 2

                            clipped = _clip_box(bx0, by0, bx1, by1, x0, y0, x1, y1, min_visibility)
                            if clipped is None:
                                continue
                            cx0c, cy0c, cx1c, cy1c = clipped
                            ncx = ((cx0c + cx1c) / 2 - x0) / tw
                            ncy = ((cy0c + cy1c) / 2 - y0) / th
                            nw  = (cx1c - cx0c) / tw
                            nh  = (cy1c - cy0c) / th
                            tile_label_lines.append(f"{cls_id} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")

                        elif len(vals) >= 6 and len(vals) % 2 == 0:
                            # --- Segmentation (polygon) ---
                            pts_abs = [(vals[i] * W, vals[i + 1] * H) for i in range(0, len(vals), 2)]
                            clipped_pts = _clip_polygon(pts_abs, x0, y0, x1, y1)
                            if len(clipped_pts) < 3:
                                continue
                            coords = " ".join(
                                f"{(px - x0) / tw:.6f} {(py - y0) / th:.6f}"
                                for px, py in clipped_pts
                            )
                            tile_label_lines.append(f"{cls_id} {coords}")

                    # Skip fully-empty training tiles (keep val/test tiles)
                    if split == "train" and not tile_label_lines:
                        continue

                    tile_stem = f"{img_path.stem}_t{row}_{col}"
                    tile_img_path = img_dst_dir / (tile_stem + ".jpg")
                    tile_lbl_path = lbl_dst_dir / (tile_stem + ".txt")

                    img.crop((x0, y0, x1, y1)).save(tile_img_path, quality=95)
                    with open(tile_lbl_path, "w") as f:
                        f.write("\n".join(tile_label_lines))

                    split_tiles += 1
                    total_dst += 1

        log_fn(f"[tiler] {split}: {len(img_files)} images → {split_tiles} tiles")

    log_fn(f"[tiler] total: {total_src} images → {total_dst} tiles")

    # Write new dataset.yaml pointing at the tiled directory
    new_cfg = {
        "path": str(dst.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": ds_cfg.get("nc", 1),
        "names": ds_cfg.get("names", []),
    }
    if "task" in ds_cfg:
        new_cfg["task"] = ds_cfg["task"]
    if "test" in ds_cfg and (dst / "images" / "test").is_dir():
        new_cfg["test"] = "images/test"

    dst_yaml = dst / "dataset.yaml"
    with open(dst_yaml, "w") as f:
        yaml.dump(new_cfg, f, default_flow_style=False, allow_unicode=True)

    log_fn(f"[tiler] dataset written → {dst_yaml}")
    return str(dst_yaml)
