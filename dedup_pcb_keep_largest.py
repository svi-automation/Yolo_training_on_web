#!/usr/bin/env python3
"""Keep only the largest-area pcb shape per labelme JSON. Other labels untouched."""

import json
from pathlib import Path


def shape_area(shape):
    pts = shape['points']
    st = shape.get('shape_type', 'polygon')
    if st == 'rectangle' and len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        return abs(x2 - x1) * abs(y2 - y1)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if st == 'polygon' and len(pts) >= 3:
        s = 0.0
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            s += x1 * y2 - x2 * y1
        return abs(s) * 0.5
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def dedup_file(path, dry_run=True):
    data = json.load(open(path, 'r', encoding='utf-8'))
    shapes = data.get('shapes', [])
    pcb_shapes = [s for s in shapes if s.get('label') == 'pcb']
    if len(pcb_shapes) <= 1:
        return 0
    largest = max(pcb_shapes, key=shape_area)
    new_shapes = []
    kept_pcb = False
    for s in shapes:
        if s.get('label') == 'pcb':
            if s is largest and not kept_pcb:
                new_shapes.append(s)
                kept_pcb = True
        else:
            new_shapes.append(s)
    removed = len(pcb_shapes) - 1
    data['shapes'] = new_shapes
    if not dry_run:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    return removed


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--project-dir', required=True)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    total_files = 0
    total_removed = 0
    for jf in Path(args.project_dir).glob('*.json'):
        try:
            r = dedup_file(jf, dry_run=args.dry_run)
            if r > 0:
                total_files += 1
                total_removed += r
                if args.dry_run:
                    print(f'{jf.name}: would remove {r} pcb')
        except Exception as e:
            print(f'ERR {jf}: {e}')
    print(f"{'DRY: ' if args.dry_run else ''}Removed {total_removed} pcb in {total_files} files")


if __name__ == '__main__':
    main()
