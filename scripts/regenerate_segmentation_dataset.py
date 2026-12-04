"""
Regenerate YOLO datasets in segmentation format.
This script re-converts LabelMe annotations to YOLO segmentation format.
Standalone version - no backend dependencies required.
"""
import os
import json
import glob
import math
import shutil
import random
from pathlib import Path


def circle_to_polygon(points: list, n_vertices: int = 36) -> list:
    """Convert LabelMe circle (2 points: [center, edge]) to polygon."""
    cx, cy = points[0]
    ex, ey = points[1]
    r = math.hypot(ex - cx, ey - cy)
    poly = []
    for i in range(n_vertices):
        angle = 2 * math.pi * i / n_vertices
        poly.append([cx + r * math.cos(angle), cy + r * math.sin(angle)])
    return poly


def shape_to_polygon(shape: dict) -> list:
    """Convert any LabelMe shape to polygon points."""
    pts = shape["points"]
    st = shape.get("shape_type", "polygon")

    if st == "rectangle" and len(pts) == 2:
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    if st == "circle" and len(pts) == 2:
        return circle_to_polygon(pts)

    if st in ("polygon", "linestrip"):
        return pts

    # fallback: bounding box
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def points_to_yolo_seg(points: list, img_w: int, img_h: int) -> str:
    """Convert polygon points to YOLO segmentation format."""
    flat = []
    for x, y in points:
        flat.append(round(max(0.0, min(1.0, x / img_w)), 6))
        flat.append(round(max(0.0, min(1.0, y / img_h)), 6))
    return " ".join(map(str, flat))


def parse_labelme_json(json_path: str) -> dict:
    """Parse a LabelMe JSON file."""
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    return {
        "image_path": data.get("imagePath", ""),
        "image_width": data.get("imageWidth", 0),
        "image_height": data.get("imageHeight", 0),
        "shapes": [
            {
                "label": s["label"],
                "points": s["points"],
                "shape_type": s.get("shape_type", "polygon"),
            }
            for s in data.get("shapes", [])
        ],
    }


def convert_to_yolo_segmentation(
    project_id: int,
    img_dir: str,
    ann_dir: str,
    dataset_dir: str,
    labels: list,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
) -> dict:
    """Convert LabelMe annotations to YOLO segmentation format."""
    label_map = {name: idx for idx, name in enumerate(labels)}

    # Get annotation files
    json_files = glob.glob(os.path.join(ann_dir, "**", "*.json"), recursive=True)
    json_files = [f for f in json_files if not os.path.basename(f).startswith("_") 
                  and not f.endswith(".backup")]

    if not json_files:
        raise ValueError("No annotation files found")

    # Shuffle and split
    random.shuffle(json_files)
    n = len(json_files)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    splits = {
        "train": json_files[:n_train],
        "val": json_files[n_train:n_train + n_val],
        "test": json_files[n_train + n_val:],
    }

    # Create output directories
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    skipped = 0

    for split, files in splits.items():
        for jf in files:
            try:
                ann = parse_labelme_json(jf)
            except Exception as e:
                print(f"  Skipping {jf}: {e}")
                skipped += 1
                continue

            img_w = ann["image_width"]
            img_h = ann["image_height"]
            if img_w == 0 or img_h == 0:
                print(f"  Zero dimensions in {jf}, skipping")
                skipped += 1
                continue

            # Find source image
            img_name = os.path.basename(ann["image_path"])
            src_img = os.path.join(img_dir, img_name)
            if not os.path.exists(src_img):
                print(f"  Image not found: {src_img}")
                skipped += 1
                continue

            # Copy image
            dst_img = os.path.join(dataset_dir, "images", split, img_name)
            shutil.copy2(src_img, dst_img)

            # Write label file
            stem = Path(img_name).stem
            label_file = os.path.join(dataset_dir, "labels", split, f"{stem}.txt")
            lines = []

            for shape in ann["shapes"]:
                lbl = shape["label"]
                if lbl not in label_map:
                    print(f"  Unknown label '{lbl}', skipping")
                    continue
                class_id = label_map[lbl]
                poly = shape_to_polygon(shape)

                # YOLO segmentation format
                seg_str = points_to_yolo_seg(poly, img_w, img_h)
                lines.append(f"{class_id} {seg_str}")

            with open(label_file, "w") as f:
                f.write("\n".join(lines))

            counts[split] += 1

    # Write dataset.yaml
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    yaml_content = f"""# VisionForge — YOLO Segmentation Dataset
path: {os.path.abspath(dataset_dir)}

train: images/train
val: images/val
test: images/test

nc: {len(labels)}
names: {json.dumps(labels)}
task: segment
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"  Converted: train={counts['train']}, val={counts['val']}, test={counts['test']}, skipped={skipped}")
    return {
        "dataset_yaml": yaml_path,
        "train_count": counts["train"],
        "val_count": counts["val"],
        "test_count": counts["test"],
        "labels": labels,
    }


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ann_base = os.path.join(base_dir, "data", "annotations")
    
    # Find project directories
    project_dirs = [d for d in os.listdir(ann_base) 
                    if os.path.isdir(os.path.join(ann_base, d)) and d.isdigit()]
    
    print("Regenerating YOLO datasets in segmentation format...\n")
    
    for project_id in sorted(project_dirs, key=int):
        ann_dir = os.path.join(ann_base, project_id)
        img_dir = os.path.join(base_dir, "data", "images", project_id)
        dataset_dir = os.path.join(base_dir, "data", "datasets", project_id)
        
        # Read labels
        labels_file = os.path.join(ann_dir, "_labels.txt")
        if os.path.exists(labels_file):
            with open(labels_file) as f:
                labels = [line.strip() for line in f if line.strip()]
        else:
            # Extract from annotations
            labels = set()
            for jf in glob.glob(os.path.join(ann_dir, "*.json")):
                if os.path.basename(jf).startswith("_"):
                    continue
                try:
                    with open(jf) as f:
                        data = json.load(f)
                    for shape in data.get("shapes", []):
                        labels.add(shape.get("label", ""))
                except:
                    pass
            labels = sorted(list(labels - {""}))
        
        if not labels:
            print(f"Project {project_id}: No labels found, skipping")
            continue
        
        print(f"Project {project_id}: Labels = {labels}")
        
        try:
            convert_to_yolo_segmentation(
                project_id=int(project_id),
                img_dir=img_dir,
                ann_dir=ann_dir,
                dataset_dir=dataset_dir,
                labels=labels,
            )
        except Exception as e:
            print(f"  Error: {e}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
