#!/usr/bin/env python3
"""Convert all pcb polygon shapes to bounding boxes (rectangles)."""

import json
import os
from pathlib import Path


def polygon_to_bbox(points):
    """Convert polygon points to bounding box (top-left, bottom-right)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return [[min_x, min_y], [max_x, max_y]]


def convert_annotation(json_path, dry_run=True):
    """Convert pcb polygons to rectangles in one annotation file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    converted = 0
    for shape in data.get('shapes', []):
        if shape.get('label') == 'pcb' and shape.get('shape_type') == 'polygon':
            # Convert polygon to bounding box
            bbox_points = polygon_to_bbox(shape['points'])
            shape['points'] = bbox_points
            shape['shape_type'] = 'rectangle'
            converted += 1

    if converted > 0 and not dry_run:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    return converted


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Convert pcb polygons to bboxes')
    parser.add_argument('--project-dir', default='.', help='Project directory')
    parser.add_argument('--dry-run', action='store_true', help='Report only, no changes')
    args = parser.parse_args()

    project_path = Path(args.project_dir)
    total_files = 0
    total_shapes = 0

    # Find all .json annotation files
    for json_file in project_path.rglob('*.json'):
        # Skip non-annotation files
        if json_file.name == 'classes.json':
            continue

        try:
            converted = convert_annotation(json_file, dry_run=args.dry_run)
            if converted > 0:
                total_files += 1
                total_shapes += converted
                if args.dry_run:
                    print(f"{json_file.name}: {converted} pcb polygon(s)")
        except Exception as e:
            print(f"Error processing {json_file}: {e}")

    print(f"\n{'DRY RUN: ' if args.dry_run else ''}Converted {total_shapes} pcb polygon(s) in {total_files} file(s)")


if __name__ == '__main__':
    main()
