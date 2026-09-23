"""
VisionForge LabelMe MCP server.

Exposes image-annotation operations as MCP tools so Claude Code can read,
create and edit LabelMe-compatible annotation JSON for VisionForge projects.

LabelMe is a desktop GUI — MCP cannot drive its widgets. Instead this server
operates on the annotation *files* LabelMe reads/writes, using the same on-disk
layout the rest of VisionForge already uses:

    data/images/<project_id>/<filename>          ← source images
    data/annotations/<project_id>/<stem>.json    ← LabelMe JSON

Run standalone (stdio transport):  python backend/services/labelme_mcp.py
Wired into Claude Code via the project-root .mcp.json.
"""
import json
import os
import sys
from typing import Any

# ── Locate VisionForge config ────────────────────────────────────────────────
# This file lives in backend/services/ — put backend/ on sys.path so the shared
# `core.config` (paths, .env) is the single source of truth for directories.
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.config import settings  # noqa: E402
from core.paths import resolve_dir  # noqa: E402

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    sys.exit(
        "[labelme_mcp] the 'mcp' package is not installed.\n"
        "Install it into the VisionForge venv:  pip install mcp"
    )

mcp = FastMCP("labelme")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
SHAPE_TYPES = {"rectangle", "polygon", "circle", "line", "linestrip", "point"}
LABELME_VERSION = "5.0.0"  # matches labelme_launcher.py output


# ── Path helpers ─────────────────────────────────────────────────────────────

def _img_dir(project_id: int) -> str:
    return resolve_dir(settings.images_dir, project_id)


def _ann_dir(project_id: int) -> str:
    return resolve_dir(settings.annotations_dir, project_id)


def _db_path() -> str:
    # settings.data_dir == <root>/data  →  the .db sits one level up.
    return os.path.join(os.path.dirname(settings.data_dir), "visionforge.db")


def _resolve_image(project_id: int, filename: str) -> str:
    """Return absolute path to an image, or raise ValueError if missing."""
    path = os.path.join(_img_dir(project_id), os.path.basename(filename))
    if not os.path.isfile(path):
        raise ValueError(
            f"image '{filename}' not found in project {project_id} "
            f"({_img_dir(project_id)})"
        )
    return path


def _ann_path(project_id: int, filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return os.path.join(_ann_dir(project_id), f"{stem}.json")


def _image_size(path: str) -> tuple[int, int]:
    """Return (width, height) of an image without loading full pixel data."""
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


# ── DB helpers (sqlite3 — sync, read/write the same visionforge.db) ───────────

def _db_query(sql: str, params: tuple = ()) -> list[tuple]:
    db = _db_path()
    if not os.path.exists(db):
        return []
    import sqlite3
    try:
        con = sqlite3.connect(db, timeout=5)
        try:
            return con.execute(sql, params).fetchall()
        finally:
            con.close()
    except Exception:
        return []


def _db_mark_annotated(project_id: int, filename: str,
                       ann_path: str, annotated: bool) -> None:
    """Keep the imagerecord row's annotation flags in sync with the JSON."""
    db = _db_path()
    if not os.path.exists(db):
        return
    import sqlite3
    try:
        con = sqlite3.connect(db, timeout=5)
        try:
            con.execute(
                "UPDATE imagerecord SET annotated = ?, annotation_path = ? "
                "WHERE project_id = ? AND filename = ?",
                (1 if annotated else 0,
                 ann_path if annotated else None,
                 project_id, os.path.basename(filename)),
            )
            con.commit()
        finally:
            con.close()
    except Exception:
        pass  # DB locked / schema drift — JSON on disk is the source of truth


def _db_merge_project_labels(project_id: int, new_labels: list[str]) -> None:
    """Merge freshly-used label names into project.labels so training sees them."""
    db = _db_path()
    if not os.path.exists(db) or not new_labels:
        return
    import sqlite3
    try:
        con = sqlite3.connect(db, timeout=5)
        try:
            row = con.execute(
                "SELECT labels FROM project WHERE id = ?", (project_id,)
            ).fetchone()
            if row is None:
                return
            existing = json.loads(row[0]) if row[0] else []
            had_ignore = "__ignore__" in existing
            merged = [l for l in existing if l != "__ignore__"]
            for lbl in new_labels:
                if lbl and lbl != "__ignore__" and lbl not in merged:
                    merged.append(lbl)
            if had_ignore:
                merged.append("__ignore__")
            con.execute(
                "UPDATE project SET labels = ? WHERE id = ?",
                (json.dumps(merged), project_id),
            )
            con.commit()
        finally:
            con.close()
    except Exception:
        pass


def _merge_labels_txt(project_id: int, new_labels: list[str]) -> None:
    """Append new labels to <ann_dir>/_labels.txt so the next LabelMe launch
    picks them up (same file labelme_launcher.py maintains)."""
    if not new_labels:
        return
    ann_dir = _ann_dir(project_id)
    os.makedirs(ann_dir, exist_ok=True)
    labels_file = os.path.join(ann_dir, "_labels.txt")
    labels: list[str] = []
    if os.path.exists(labels_file):
        with open(labels_file, encoding="utf-8") as f:
            labels = [l.strip() for l in f if l.strip()]
    for lbl in new_labels:
        if lbl and lbl != "__ignore__" and lbl not in labels:
            labels.append(lbl)
    if "__ignore__" not in labels:
        labels.append("__ignore__")
    with open(labels_file, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))


# ── Shape validation ─────────────────────────────────────────────────────────

def _normalize_shape(raw: dict, idx: int) -> dict:
    """Validate one shape dict and return it in canonical LabelMe form."""
    label = str(raw.get("label", "")).strip()
    if not label:
        raise ValueError(f"shape #{idx}: missing 'label'")

    shape_type = raw.get("shape_type", "rectangle")
    if shape_type not in SHAPE_TYPES:
        raise ValueError(
            f"shape #{idx}: invalid shape_type '{shape_type}' "
            f"(allowed: {', '.join(sorted(SHAPE_TYPES))})"
        )

    pts_raw = raw.get("points")
    if not isinstance(pts_raw, list) or not pts_raw:
        raise ValueError(f"shape #{idx}: 'points' must be a non-empty list")
    try:
        points = [[float(p[0]), float(p[1])] for p in pts_raw]
    except (TypeError, IndexError, ValueError):
        raise ValueError(
            f"shape #{idx}: 'points' must be a list of [x, y] number pairs"
        )

    need = {"rectangle": 2, "point": 1, "circle": 2}
    if shape_type in need and len(points) != need[shape_type]:
        raise ValueError(
            f"shape #{idx}: {shape_type} needs exactly {need[shape_type]} "
            f"point(s), got {len(points)}"
        )
    if shape_type == "polygon" and len(points) < 3:
        raise ValueError(f"shape #{idx}: polygon needs >= 3 points")
    if shape_type in ("line", "linestrip") and len(points) < 2:
        raise ValueError(f"shape #{idx}: {shape_type} needs >= 2 points")

    return {
        "label":       label,
        "points":      points,
        "group_id":    raw.get("group_id"),
        "description": raw.get("description", ""),
        "shape_type":  shape_type,
        "flags":       raw.get("flags") or {},
    }


def _count_out_of_bounds(shapes: list[dict], w: int, h: int) -> int:
    n = 0
    for s in shapes:
        for x, y in s["points"]:
            if x < 0 or y < 0 or x > w or y > h:
                n += 1
                break
    return n


def _write_labelme_json(project_id: int, filename: str,
                        img_path: str, shapes: list[dict]) -> tuple[str, int, int]:
    """Build + write a LabelMe JSON file. Returns (ann_path, width, height)."""
    w, h = _image_size(img_path)
    ann_path = _ann_path(project_id, filename)
    os.makedirs(os.path.dirname(ann_path), exist_ok=True)

    # imagePath: relative from the JSON to the image, forward slashes — so
    # LabelMe (and the web annotator) can locate the image from the JSON.
    rel = os.path.relpath(
        os.path.abspath(img_path), os.path.dirname(os.path.abspath(ann_path))
    ).replace("\\", "/")

    payload = {
        "version":     LABELME_VERSION,
        "flags":       {},
        "shapes":      shapes,
        "imagePath":   rel,
        "imageData":   None,
        "imageHeight": h,
        "imageWidth":  w,
    }
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return ann_path, w, h


# ── MCP tools ────────────────────────────────────────────────────────────────

@mcp.tool()
def list_projects() -> str:
    """List VisionForge projects with image and annotation counts.

    Returns a JSON array; each item has: id, name, labels, ai_model_path,
    image_count, annotated_count. Call this first to discover project ids."""
    rows = _db_query(
        "SELECT id, name, labels, ai_model_path FROM project ORDER BY id"
    )
    projects = []
    if rows:
        for pid, name, labels, model_path in rows:
            img_dir = _img_dir(pid)
            image_count = sum(
                1 for f in os.listdir(img_dir)
                if f.lower().endswith(IMAGE_EXTS)
            ) if os.path.isdir(img_dir) else 0
            ann_dir = _ann_dir(pid)
            annotated_count = 0
            if os.path.isdir(ann_dir):
                for fn in os.listdir(ann_dir):
                    if fn.endswith(".json") and not fn.startswith("_"):
                        try:
                            with open(os.path.join(ann_dir, fn),
                                      encoding="utf-8") as f:
                                if json.load(f).get("shapes"):
                                    annotated_count += 1
                        except Exception:
                            pass
            projects.append({
                "id":              pid,
                "name":            name,
                "labels":          json.loads(labels) if labels else [],
                "ai_model_path":   model_path,
                "image_count":     image_count,
                "annotated_count": annotated_count,
            })
    else:
        # No DB / empty — fall back to scanning the images directory.
        base = settings.images_dir
        if os.path.isdir(base):
            for d in sorted(os.listdir(base)):
                if d.isdigit() and os.path.isdir(os.path.join(base, d)):
                    projects.append({"id": int(d), "name": f"(dir {d})"})
    return json.dumps(projects, indent=2)


@mcp.tool()
def list_images(project_id: int, only_unannotated: bool = False) -> str:
    """List images in a project and their annotation status.

    Each item: filename, width, height, annotated (bool), shape_count.
    Set only_unannotated=True to return just the images still needing work."""
    img_dir = _img_dir(project_id)
    if not os.path.isdir(img_dir):
        return json.dumps({"error": f"no image directory for project {project_id}"})

    items = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(IMAGE_EXTS):
            continue
        ann_path = _ann_path(project_id, fn)
        shape_count, annotated = 0, False
        if os.path.exists(ann_path):
            try:
                with open(ann_path, encoding="utf-8") as f:
                    shapes = json.load(f).get("shapes", [])
                shape_count = len(shapes)
                annotated = shape_count > 0
            except Exception:
                pass
        if only_unannotated and annotated:
            continue
        try:
            w, h = _image_size(os.path.join(img_dir, fn))
        except Exception:
            w = h = 0
        items.append({
            "filename":    fn,
            "width":       w,
            "height":      h,
            "annotated":   annotated,
            "shape_count": shape_count,
        })
    return json.dumps(items, indent=2)


_READ_ANN_MAX_CHARS = 60000      # ~15k tokens — well under the MCP cap
_READ_ANN_POINT_LIMIT = 12       # per-polygon point cap before downsampling


def _summarize_shape(s: dict) -> dict:
    """Reduce one shape to a token-cheap form: trim polygon points and keep
    only fields the model needs to reason about the annotation."""
    pts = s.get("points") or []
    if len(pts) > _READ_ANN_POINT_LIMIT:
        # Downsample evenly so the rough outline is preserved.
        step = len(pts) / _READ_ANN_POINT_LIMIT
        pts = [pts[int(i * step)] for i in range(_READ_ANN_POINT_LIMIT)]
        truncated = True
    else:
        truncated = False
    out = {
        "label":      s.get("label", ""),
        "shape_type": s.get("shape_type", "rectangle"),
        "points":     pts,
    }
    if truncated:
        out["_points_truncated"] = (
            f"showing {_READ_ANN_POINT_LIMIT} of {len(s.get('points', []))}"
        )
    if s.get("group_id") is not None:
        out["group_id"] = s["group_id"]
    return out


@mcp.tool()
def read_annotation(project_id: int, filename: str) -> str:
    """Return the LabelMe JSON annotation for one image.

    Trims `imageData` (often a giant base64 blob) and downsamples polygons
    that exceed 12 vertices so the response stays under the MCP token cap.
    If no annotation exists yet, returns an empty skeleton with image
    dimensions filled in so new shapes can be placed correctly."""
    img_path = _resolve_image(project_id, filename)
    ann_path = _ann_path(project_id, filename)
    if os.path.exists(ann_path):
        with open(ann_path, encoding="utf-8") as f:
            data = json.load(f)
        # Drop the embedded image blob — useless to the model and the main
        # source of multi-hundred-KB JSON files.
        data["imageData"] = None
        shapes = data.get("shapes", []) or []
        slim = [_summarize_shape(s) for s in shapes]
        data["shapes"] = slim
        out = json.dumps(data, indent=2)
        if len(out) > _READ_ANN_MAX_CHARS:
            # Still too big (e.g. hundreds of shapes) — fall back to a label
            # tally + first few shapes for orientation.
            from collections import Counter
            counts = Counter(s.get("label", "") for s in slim)
            summary = {
                "imagePath":   data.get("imagePath"),
                "imageWidth":  data.get("imageWidth"),
                "imageHeight": data.get("imageHeight"),
                "shape_count": len(slim),
                "label_counts": dict(counts),
                "first_shapes": slim[:8],
                "_truncated":  (
                    f"full payload {len(out)} chars > {_READ_ANN_MAX_CHARS}; "
                    "showing summary + first 8 shapes only"
                ),
            }
            return json.dumps(summary, indent=2)
        return out
    w, h = _image_size(img_path)
    return json.dumps({
        "version": LABELME_VERSION, "flags": {}, "shapes": [],
        "imagePath": filename, "imageData": None,
        "imageHeight": h, "imageWidth": w,
        "_note": "no annotation file yet — empty skeleton",
    }, indent=2)


@mcp.tool()
def write_annotation(project_id: int, filename: str,
                     shapes: list[dict[str, Any]], replace: bool = True) -> str:
    """Write LabelMe annotation shapes for an image.

    Each shape dict needs: label (str), points ([[x,y],...] in pixels),
    shape_type ("rectangle"|"polygon"|"circle"|"line"|"linestrip"|"point").
    rectangle uses 2 points (top-left, bottom-right); polygon needs >= 3.
    Call annotation_help() for the full schema.

    replace=True overwrites all shapes; replace=False appends to existing ones.
    Updates _labels.txt and the VisionForge DB so the rest of the app stays
    in sync. Returns a JSON summary."""
    img_path = _resolve_image(project_id, filename)

    try:
        normalized = [_normalize_shape(s, i) for i, s in enumerate(shapes)]
    except ValueError as e:
        return json.dumps({"error": str(e)})

    if not replace:
        ann_path = _ann_path(project_id, filename)
        if os.path.exists(ann_path):
            try:
                with open(ann_path, encoding="utf-8") as f:
                    existing = json.load(f).get("shapes", [])
                normalized = existing + normalized
            except Exception:
                pass

    ann_path, w, h = _write_labelme_json(project_id, filename, img_path, normalized)
    oob = _count_out_of_bounds(normalized, w, h)

    labels = sorted({s["label"] for s in normalized})
    _merge_labels_txt(project_id, labels)
    _db_merge_project_labels(project_id, labels)
    _db_mark_annotated(project_id, filename, ann_path, bool(normalized))

    result = {
        "status":       "saved",
        "annotation":   ann_path,
        "shape_count":  len(normalized),
        "labels":       labels,
        "image_size":   {"width": w, "height": h},
    }
    if oob:
        result["warning"] = f"{oob} shape(s) have point(s) outside the image bounds"
    return json.dumps(result, indent=2)


@mcp.tool()
def autolabel(project_id: int, filename: str, conf: float = 0.5,
              model_path: str = "", overwrite: bool = False) -> str:
    """Auto-annotate an image by running a YOLO model and writing LabelMe JSON.

    model_path: explicit .pt weights; if empty, uses the project's configured
    ai_model_path, then falls back to the VisionForge default model.
    conf: detection confidence threshold (0-1).
    overwrite: if False and an annotation already exists, it is left untouched.

    Detections become rectangle shapes (or polygon shapes when the model
    produces segmentation masks). Returns a JSON summary of what was written."""
    img_path = _resolve_image(project_id, filename)

    ann_path = _ann_path(project_id, filename)
    if os.path.exists(ann_path) and not overwrite:
        return json.dumps({
            "status": "skipped",
            "reason": "annotation already exists (pass overwrite=true to replace)",
            "annotation": ann_path,
        })

    # Resolve the model: explicit arg → project config → global default.
    if not model_path:
        rows = _db_query(
            "SELECT ai_model_path FROM project WHERE id = ?", (project_id,)
        )
        if rows and rows[0][0]:
            model_path = rows[0][0]
    if not model_path:
        model_path = settings.default_yolo_model
    if not os.path.isfile(model_path):
        return json.dumps({
            "error": f"YOLO model not found: '{model_path}'. Pass a valid "
                     f"model_path or set the project's ai_model_path."
        })

    try:
        from ultralytics import YOLO
    except ImportError:
        return json.dumps({"error": "ultralytics is not installed in this venv"})

    try:
        model = YOLO(model_path)
        result = model.predict(img_path, conf=conf, verbose=False)[0]
    except Exception as e:
        return json.dumps({"error": f"YOLO inference failed: {e}"})

    shapes: list[dict] = []
    has_masks = result.masks is not None and len(result.masks) > 0
    masks_iter = result.masks if has_masks else [None] * len(result.boxes or [])
    for box, mask in zip(result.boxes or [], masks_iter):
        cls_id = int(box.cls[0])
        label = model.names.get(cls_id, str(cls_id))
        if mask is not None:
            pts = [[float(x), float(y)] for x, y in mask.xy[0].tolist()]
            shape_type = "polygon"
        else:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            pts = [[x1, y1], [x2, y2]]
            shape_type = "rectangle"
        shapes.append({
            "label": label, "points": pts, "group_id": None,
            "description": "", "shape_type": shape_type, "flags": {},
        })

    ann_path, w, h = _write_labelme_json(project_id, filename, img_path, shapes)
    labels = sorted({s["label"] for s in shapes})
    _merge_labels_txt(project_id, labels)
    _db_merge_project_labels(project_id, labels)
    _db_mark_annotated(project_id, filename, ann_path, bool(shapes))

    return json.dumps({
        "status":      "labeled",
        "annotation":  ann_path,
        "model":       model_path,
        "conf":        conf,
        "shape_count": len(shapes),
        "labels":      labels,
        "image_size":  {"width": w, "height": h},
    }, indent=2)


@mcp.tool()
def delete_shapes_by_label(project_id: int, label: str,
                           dry_run: bool = False) -> str:
    """Remove every shape with a given label from every annotation in a project.

    Useful for clearing '__ignore__' regions or retiring a class in bulk.
    Files whose only remaining content is removed shapes are kept on disk with
    an empty shapes list, and the matching imagerecord row has annotated=False
    written to the VisionForge DB.

    dry_run=True reports the counts that would change without writing anything.
    Returns a JSON summary: files_scanned, files_modified, shapes_removed,
    affected_files."""
    ann_dir = _ann_dir(project_id)
    if not os.path.isdir(ann_dir):
        return json.dumps(
            {"error": f"no annotation directory for project {project_id}"}
        )

    files_scanned = files_modified = shapes_removed = 0
    affected: list[str] = []

    for fn in sorted(os.listdir(ann_dir)):
        if not fn.endswith(".json") or fn.startswith("_"):
            continue
        files_scanned += 1
        path = os.path.join(ann_dir, fn)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        shapes = data.get("shapes", [])
        kept = [s for s in shapes if s.get("label") != label]
        removed = len(shapes) - len(kept)
        if removed == 0:
            continue

        shapes_removed += removed
        files_modified += 1
        affected.append(fn)

        if dry_run:
            continue

        data["shapes"] = kept
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        # Sync the DB: imagerecord.filename stores the image name (stem + ext),
        # so resolve it from the JSON stem before flipping the annotated flag.
        stem = os.path.splitext(fn)[0]
        rows = _db_query(
            "SELECT filename FROM imagerecord "
            "WHERE project_id = ? AND filename LIKE ?",
            (project_id, f"{stem}.%"),
        )
        for (img_filename,) in rows:
            _db_mark_annotated(project_id, img_filename, path, bool(kept))

    return json.dumps({
        "status":         "dry_run" if dry_run else "deleted",
        "label":          label,
        "files_scanned":  files_scanned,
        "files_modified": files_modified,
        "shapes_removed": shapes_removed,
        "affected_files": affected[:20] + (["…"] if len(affected) > 20 else []),
    }, indent=2)


@mcp.tool()
def annotation_help() -> str:
    """Explain the LabelMe shape schema expected by write_annotation."""
    return json.dumps({
        "shape_schema": {
            "label":      "string — class name (required)",
            "points":     "list of [x, y] pixel coordinates (required)",
            "shape_type": "one of: " + ", ".join(sorted(SHAPE_TYPES)),
            "group_id":   "optional int to group related shapes; usually null",
            "flags":      "optional object; usually {}",
        },
        "point_rules": {
            "rectangle": "exactly 2 points: [top-left, bottom-right]",
            "polygon":   ">= 3 points tracing the outline",
            "circle":    "2 points: [center, edge]",
            "line":      "exactly 2 points",
            "linestrip": ">= 2 points",
            "point":     "exactly 1 point",
        },
        "notes": [
            "Coordinates are pixels with origin (0,0) at the top-left.",
            "Get image dimensions from list_images or read_annotation first.",
            "The label '__ignore__' marks regions excluded from training.",
        ],
        "example": {
            "label": "cat",
            "points": [[120.0, 80.0], [340.0, 290.0]],
            "shape_type": "rectangle",
        },
    }, indent=2)


if __name__ == "__main__":
    mcp.run()
