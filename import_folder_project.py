"""
Import a folder-layout project (images/ + annotations/ + _labels.txt) into
VisionForge as a NEW project.

Source layout (one project):
    <src>/<image files...>          OR  <images_dir>
    <ann>/<{stem}.json...> + _labels.txt

Single import:
    python import_folder_project.py --images test_import/images/2 \
                                    --annotations test_import/annotations/2 \
                                    --name "FZO_back"

Batch (every numbered subfolder under a root that has images/ and annotations/):
    python import_folder_project.py --batch test_import --prefix "imp_"
    # -> projects named imp_1, imp_2, ...  (override with --names "1=Foo,2=Bar")

Notes:
- Images copied into data/images/{id}_{name}; annotations into
  data/annotations/{id}_{name} with imagePath rewritten to the new location.
- An image is marked annotated when its {stem}.json has >=1 shape.
- Project name must be unique (case-insensitive) unless --allow-dup.
"""
import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from core.config import settings              # noqa: E402
from core.paths import sanitize, folder_name  # noqa: E402

DB = settings.database_url.split(":///", 1)[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None


def _img_size(path):
    if PILImage is None:
        return 0, 0
    try:
        with PILImage.open(path) as im:
            return im.size
    except Exception:
        return 0, 0


def _read_labels(ann_dir, override):
    if override:
        return [l.strip() for l in override.split(",") if l.strip()]
    lf = os.path.join(ann_dir, "_labels.txt")
    if os.path.isfile(lf):
        with open(lf, encoding="utf-8", errors="replace") as f:
            return [l.strip() for l in f if l.strip() and l.strip() != "__ignore__"]
    return []


def _name_taken(con, name):
    row = con.execute(
        "SELECT 1 FROM project WHERE lower(name)=lower(?)", (name.strip(),)
    ).fetchone()
    return row is not None


def import_one(con, images_dir, ann_dir, name, labels_override=None,
               allow_dup=False, apply=False):
    name = name.strip()
    if not name:
        raise SystemExit("Project name is empty")
    if not allow_dup and _name_taken(con, name):
        raise SystemExit(f"Project name '{name}' already exists (use --allow-dup)")
    if not os.path.isdir(images_dir):
        raise SystemExit(f"Images dir not found: {images_dir}")

    labels = _read_labels(ann_dir, labels_override)
    imgs = sorted(f for f in os.listdir(images_dir)
                  if os.path.splitext(f)[1].lower() in IMG_EXTS)
    print(f"\n=== Import '{name}': {len(imgs)} images, {len(labels)} labels ===")
    if not apply:
        print("  (dry run) labels:", labels)
        return

    now = datetime.utcnow().isoformat(sep=" ")
    cur = con.execute(
        "INSERT INTO project(name, description, labels, created_at, updated_at, status) "
        "VALUES(?,?,?,?,?,?)",
        (name, "", json.dumps(labels), now, now, "created"),
    )
    pid = cur.lastrowid
    folder = folder_name(pid, name)
    dest_img = os.path.join(settings.images_dir, folder)
    dest_ann = os.path.join(settings.annotations_dir, folder)
    os.makedirs(dest_img, exist_ok=True)
    os.makedirs(dest_ann, exist_ok=True)

    copied = annotated = missing_ann = 0
    for fn in imgs:
        src = os.path.join(images_dir, fn)
        dst = os.path.join(dest_img, fn)
        shutil.copy(src, dst)  # fresh mtime so thumbnail cache regenerates
        w, h = _img_size(dst)

        stem = os.path.splitext(fn)[0]
        src_json = os.path.join(ann_dir, f"{stem}.json")
        ann_path = None
        is_annotated = False
        if os.path.isfile(src_json):
            dst_json = os.path.join(dest_ann, f"{stem}.json")
            try:
                with open(src_json, encoding="utf-8") as f:
                    j = json.load(f)
                j["imagePath"] = f"..\\..\\images\\{folder}\\{fn}"
                is_annotated = len(j.get("shapes", [])) > 0
                with open(dst_json, "w", encoding="utf-8") as f:
                    json.dump(j, f, ensure_ascii=False, indent=2)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                shutil.copy2(src_json, dst_json)  # keep raw if unparseable
            ann_path = dst_json
            if is_annotated:
                annotated += 1
        else:
            missing_ann += 1

        con.execute(
            "INSERT INTO imagerecord(project_id, filename, filepath, width, height, "
            "annotated, annotation_path, created_at) VALUES(?,?,?,?,?,?,?,?)",
            (pid, fn, dst, w, h, 1 if is_annotated else 0, ann_path, now),
        )
        copied += 1
        if copied % 200 == 0:
            print(f"  ...{copied}/{len(imgs)}")

    # labels file for LabelMe
    with open(os.path.join(dest_ann, "_labels.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(labels + ["__ignore__"]))

    con.commit()
    print(f"  project id={pid} folder={folder}")
    print(f"  copied={copied}  annotated={annotated}  no_annotation={missing_ann}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--annotations")
    ap.add_argument("--name")
    ap.add_argument("--labels", help="comma list, overrides _labels.txt")
    ap.add_argument("--batch", help="root dir containing images/ and annotations/")
    ap.add_argument("--prefix", default="", help="batch: name = prefix + subfolder")
    ap.add_argument("--names", help='batch overrides: "1=Foo,2=Bar"')
    ap.add_argument("--allow-dup", action="store_true")
    ap.add_argument("--apply", action="store_true", help="perform import (else dry run)")
    args = ap.parse_args()

    con = sqlite3.connect(DB)
    try:
        if args.batch:
            img_root = os.path.join(args.batch, "images")
            ann_root = os.path.join(args.batch, "annotations")
            name_map = {}
            if args.names:
                for kv in args.names.split(","):
                    k, _, v = kv.partition("=")
                    name_map[k.strip()] = v.strip()
            subs = sorted(d for d in os.listdir(img_root)
                          if os.path.isdir(os.path.join(img_root, d)) and not d.startswith("_"))
            for sub in subs:
                name = name_map.get(sub, f"{args.prefix}{sub}")
                import_one(con,
                           os.path.join(img_root, sub),
                           os.path.join(ann_root, sub),
                           name, args.labels, args.allow_dup, args.apply)
        else:
            if not (args.images and args.name):
                raise SystemExit("Single mode needs --images and --name (and usually --annotations)")
            import_one(con, args.images, args.annotations or args.images,
                       args.name, args.labels, args.allow_dup, args.apply)
    finally:
        con.close()
    if not args.apply:
        print("\nDRY RUN -- add --apply to perform import")


if __name__ == "__main__":
    main()
