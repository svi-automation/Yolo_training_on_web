#!/usr/bin/env python3
"""
VisionForge — Standalone Inference Script

Usage:
    python scripts/infer.py --model data/models/1/train/weights/best.pt --source path/to/image.jpg
    python scripts/infer.py --model best.pt --source path/to/folder/ --conf 0.5
    python scripts/infer.py --model best.pt --source 0  # webcam
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


def run_inference(
    model_path: str,
    source: str,
    conf: float = 0.5,
    iou: float = 0.45,
    imgsz: int = 640,
    save: bool = True,
    show: bool = False,
    device: str = 'auto',
):
    """
    Run YOLO inference on image(s) or video.
    
    Args:
        model_path: Path to .pt weights file
        source: Image path, folder, video, or webcam index (0)
        conf: Confidence threshold (0-1)
        iou: IoU threshold for NMS
        imgsz: Input image size
        save: Save output images with bounding boxes
        show: Display results in window
        device: Inference device
    
    Returns:
        List of Results objects from Ultralytics
    """
    from ultralytics import YOLO

    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    print(f"Running inference on: {source}")
    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=save,
        show=show,
        device=device,
        verbose=True,
    )

    # Print summary
    for i, r in enumerate(results):
        print(f"\n[Image {i+1}] {r.path}")
        if r.boxes is not None and len(r.boxes):
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_  = float(box.conf[0])
                name   = r.names[cls_id]
                xyxy   = box.xyxy[0].tolist()
                print(f"  {name}: {conf_:.2f} @ [{int(xyxy[0])},{int(xyxy[1])},{int(xyxy[2])},{int(xyxy[3])}]")
        else:
            print("  No detections")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VisionForge Inference')
    parser.add_argument('--model',  required=True, help='Path to best.pt')
    parser.add_argument('--source', required=True, help='Image/folder/video/webcam(0)')
    parser.add_argument('--conf',   type=float, default=0.5,  help='Confidence threshold')
    parser.add_argument('--iou',    type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--imgsz',  type=int,   default=640,  help='Image size')
    parser.add_argument('--device', default='auto',           help='Device (auto/cpu/0)')
    parser.add_argument('--show',   action='store_true',      help='Show results')
    parser.add_argument('--no-save',action='store_true',      help='Do not save output')
    args = parser.parse_args()

    run_inference(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=not args.no_save,
        show=args.show,
        device=args.device,
    )
