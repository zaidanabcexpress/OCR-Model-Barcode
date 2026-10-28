"""Robustness benchmark on the UniqueData images.

Each image is read under fixed degradations (low light, blur, motion, noise, JPEG, glare, ...).
Reports, per condition, how often the final text equals the annotated code, for
  - baseline: plain zxing on the raw image
  - pipeline: detector + enhancement + decoder + OCR

Usage: python scripts/evaluate.py [--images 8,9,10] [--fast]
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import zxingcpp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from barcode_ocr import degrade  # noqa: E402
from barcode_ocr.pipeline import BarcodeReader, clean_ocr  # noqa: E402
from prepare_data import parse_annotations  # noqa: E402

CONDITIONS = {
    "clean": lambda im, r: im,
    "low_light": degrade.low_light,
    "very_dark": lambda im, r: degrade.noise(degrade.low_light(degrade.low_light(im, r), r), r),
    "gauss_blur": degrade.gaussian_blur,
    "motion_blur": degrade.motion_blur,
    "defocus": degrade.defocus,
    "noise": degrade.noise,
    "jpeg": degrade.jpeg,
    "low_contrast": degrade.low_contrast,
    "glare": degrade.glare,
    "shadow": degrade.shadow,
    "dark+blur": lambda im, r: degrade.gaussian_blur(degrade.low_light(im, r), r),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="", help="comma separated ids, default all")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    ids = {int(i) for i in args.images.split(",")} if args.images else None

    reader = BarcodeReader()
    samples = []
    for idx, path, _, code in parse_annotations():
        if ids is None or idx in ids:
            img = cv2.imread(str(path))
            s = args.max_side / max(img.shape[:2])
            samples.append((idx, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), clean_ocr(code)))

    print(f"{'condition':<14}{'baseline':>10}{'pipeline':>10}{'decoded':>9}{'ocr':>6}")
    tot_b = tot_p = n_all = 0
    for name, fn in CONDITIONS.items():
        b = p = dec = ocr = 0
        for idx, img, code in samples:
            rng = random.Random(idx * 100 + sum(map(ord, name)))
            im = fn(img.copy(), rng)
            base = [h.text for h in zxingcpp.read_barcodes(im)]
            b += code in base
            res = reader.read(im, deep=not args.fast)
            hit = [r for r in res if r.text == code]
            p += bool(hit)
            dec += any(r.decoded == code for r in res)
            ocr += any(r.ocr_text == code for r in res)
        n = len(samples)
        tot_b, tot_p, n_all = tot_b + b, tot_p + p, n_all + n
        print(f"{name:<14}{b:>7}/{n:<2}{p:>7}/{n:<2}{dec:>6}/{n:<2}{ocr:>3}/{n:<2}")
    print(f"{'TOTAL':<14}{tot_b / n_all:>10.0%}{tot_p / n_all:>10.0%}")


if __name__ == "__main__":
    main()
