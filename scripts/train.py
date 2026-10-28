"""Fine-tune YOLO11-OBB on data/yolo (barcode bars + number line).

Usage: python scripts/train.py [--epochs 35] [--imgsz 960] [--model yolo11n-obb.pt]
The best weights are copied to models/barcode_obb.pt.
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-obb.pt")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data" / "yolo" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT / "runs"),
        name="barcode_obb",
        exist_ok=True,
        patience=20,
        # Lighting and geometry are already randomised offline; keep online augmentation moderate.
        hsv_v=0.5,
        degrees=10,
        perspective=0.0005,
        flipud=0.0,
        fliplr=0.0,  # mirrored digits never occur in real captures
        mosaic=0.5,
        close_mosaic=10,
        workers=4,
        plots=True,
    )
    best = ROOT / "runs" / "barcode_obb" / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "barcode_obb.pt")
    print("saved", ROOT / "models" / "barcode_obb.pt")


if __name__ == "__main__":
    main()
