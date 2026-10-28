"""Read barcodes from images.

Usage:
  python predict.py path/to/image.jpg [more images or folders] [--out outputs] [--fast] [--weights file.pt]

Prints one JSON line per image and writes an annotated copy to --out.
"""
import argparse
import json
from pathlib import Path

import cv2

from barcode_ocr.pipeline import BarcodeReader, draw

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--weights", default=None, help="default: newest weights from training")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--fast", action="store_true", help="skip the slow deblur and binarization variants")
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args()

    paths = []
    for p in map(Path, args.inputs):
        paths += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS) if p.is_dir() else [p]

    reader = BarcodeReader(args.weights, conf=args.conf, ocr=not args.no_ocr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(json.dumps({"image": str(p), "error": "cannot read"}))
            continue
        results = reader.read(img, deep=not args.fast)
        cv2.imwrite(str(out / f"{p.stem}_pred.jpg"), draw(img, results))
        print(json.dumps({"image": str(p), "barcodes": [r.to_dict() for r in results]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
