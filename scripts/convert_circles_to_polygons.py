"""
Convert circle annotations to polygon (segmentation) annotations in LabelMe JSON files.
Each circle is converted to a polygon with N points around the circumference.
"""
import os
import json
import glob
import math
import argparse
from pathlib import Path


def circle_to_polygon(center: list, edge_point: list, num_points: int = 36) -> list:
    """
    Convert a circle defined by center and edge point to a polygon.
    
    Args:
        center: [x, y] center point of the circle
        edge_point: [x, y] a point on the circumference
        num_points: number of polygon points (default 36 for ~10 degree intervals)
    
    Returns:
        List of [x, y] points forming the polygon
    """
    cx, cy = center
    ex, ey = edge_point
    
    # Calculate radius
    radius = math.sqrt((ex - cx) ** 2 + (ey - cy) ** 2)
    
    # Generate polygon points
    polygon_points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        polygon_points.append([x, y])
    
    return polygon_points


def convert_annotation_file(json_path: str, num_points: int = 36, backup: bool = True) -> dict:
    """
    Convert all circle shapes in a LabelMe JSON file to polygons.
    
    Args:
        json_path: Path to the JSON annotation file
        num_points: Number of points for the polygon approximation
        backup: Whether to create a backup of the original file
    
    Returns:
        Dictionary with conversion statistics
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    stats = {"total_shapes": 0, "circles_converted": 0, "file": json_path}
    
    if "shapes" not in data:
        return stats
    
    stats["total_shapes"] = len(data["shapes"])
    
    for shape in data["shapes"]:
        if shape.get("shape_type") == "circle":
            if len(shape["points"]) >= 2:
                center = shape["points"][0]
                edge_point = shape["points"][1]
                
                # Convert to polygon
                polygon_points = circle_to_polygon(center, edge_point, num_points)
                
                # Update shape
                shape["points"] = polygon_points
                shape["shape_type"] = "polygon"
                
                stats["circles_converted"] += 1
    
    # Create backup if requested
    if backup and stats["circles_converted"] > 0:
        backup_path = json_path + ".backup"
        if not os.path.exists(backup_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                original = f.read()
            with open(backup_path, 'w', encoding='utf-8') as f:
                f.write(original)
    
    # Save converted file
    if stats["circles_converted"] > 0:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    return stats


def convert_directory(ann_dir: str, num_points: int = 36, backup: bool = True) -> list:
    """
    Convert all circle annotations in a directory to polygons.
    
    Args:
        ann_dir: Directory containing annotation JSON files
        num_points: Number of points for polygon approximation
        backup: Whether to create backups
    
    Returns:
        List of conversion statistics for each file
    """
    json_files = glob.glob(os.path.join(ann_dir, "**", "*.json"), recursive=True)
    
    all_stats = []
    total_converted = 0
    
    for json_file in json_files:
        # Skip internal files and backup files
        basename = os.path.basename(json_file)
        if basename.startswith("_") or json_file.endswith(".backup"):
            continue
        
        stats = convert_annotation_file(json_file, num_points, backup)
        all_stats.append(stats)
        
        if stats["circles_converted"] > 0:
            total_converted += stats["circles_converted"]
            print(f"  Converted {stats['circles_converted']} circle(s) in: {json_file}")
    
    print(f"\nTotal: Converted {total_converted} circle annotations to polygons")
    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert circle annotations to polygon (segmentation) format"
    )
    parser.add_argument(
        "path",
        help="Path to annotation directory or single JSON file"
    )
    parser.add_argument(
        "-n", "--num-points",
        type=int,
        default=36,
        help="Number of points for polygon approximation (default: 36)"
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Don't create backup files"
    )
    
    args = parser.parse_args()
    
    path = args.path
    num_points = args.num_points
    backup = not args.no_backup
    
    print(f"Converting circles to polygons with {num_points} points...")
    print(f"Backup: {'enabled' if backup else 'disabled'}\n")
    
    if os.path.isfile(path):
        stats = convert_annotation_file(path, num_points, backup)
        if stats["circles_converted"] > 0:
            print(f"Converted {stats['circles_converted']} circle(s) in: {path}")
        else:
            print("No circles found in file")
    elif os.path.isdir(path):
        convert_directory(path, num_points, backup)
    else:
        print(f"Error: Path not found: {path}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
