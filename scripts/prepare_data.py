"""Build the YOLO-OBB dataset: real UniqueData images plus synthetic barcodes, both heavily degraded.

Classes: 0 = barcode (the bars), 1 = number (the printed digits line).

The UniqueData annotations only outline the number line. The bars box is derived here: the image is
rotated so the number line is horizontal, then rows next to it are scanned for bar texture
(strong gradient along the line, weak gradient across it).

Usage: python scripts/prepare_data.py [--synthetic 1600] [--real-aug 30]
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import barcode as pybarcode
import cv2
import numpy as np
import zxingcpp
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from barcode_ocr.degrade import random_degrade  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "yolo"
MAX_SIDE = 1280
VAL_REAL = {8, 9, 10}

FONTS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/OCR-B.ttf",
]
FONTS = [f for f in FONTS if Path(f).exists()]


# --- real data ---------------------------------------------------------------------------------

def parse_annotations():
    tree = ET.parse(RAW / "annotations.xml")
    for im in tree.getroot().iter("image"):
        poly = im.find("polygon")
        pts = np.array([[float(v) for v in p.split(",")] for p in poly.get("points").split(";")], np.float32)
        code = poly.find("attribute").text or ""
        yield int(im.get("id")), RAW / im.get("name"), pts, code


def bar_rows_energy(gray: np.ndarray) -> np.ndarray:
    """Per-row ratio of horizontal to vertical gradient: high on rows that cross vertical bars."""
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=1)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    return gx / (gy + 1.0), gx


def derive_bars(img: np.ndarray, num_pts: np.ndarray, hint: np.ndarray | None):
    """Return the 4 corners of the bars box that sits next to the number line."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(num_pts)
    if w < h:
        w, h, ang = h, w, ang + 90
    # Rotate the whole image so the number line is horizontal.
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), M, img.shape[1::-1], flags=cv2.INTER_LINEAR)
    x0, x1 = int(cx - w / 2), int(cx + w / 2)
    best = None
    for side in (-1, 1):  # -1 = bars above the line, +1 = below
        start = cy + side * h / 2
        far = int(np.clip(start + side * h * 10, 0, rot.shape[0] - 1))
        a, b = sorted((int(start), far))
        if b - a < 5:
            continue
        ratio, gx = bar_rows_energy(rot[a:b, max(0, x0):x1])
        ratio = ratio if side == 1 else ratio[::-1]
        # Walk away from the number line while rows still look like bars.
        on = ratio > max(2.0, np.percentile(ratio[: max(3, int(h))], 50) * 0.5)
        length, miss = 0, 0
        for i, v in enumerate(on):
            if v:
                length, miss = i + 1, 0
            else:
                miss += 1
                if miss > max(3, h * 0.3):
                    break
        score = length * (ratio[:length].mean() if length else 0)
        if hint is not None:
            # Prefer the side where zxing found the code.
            hc = cv2.transform(hint.reshape(1, -1, 2), M)[0].mean(axis=0)
            if np.sign(hc[1] - cy) == side:
                score *= 3
        if best is None or score > best[0]:
            best = (score, side, length)
    _, side, length = best
    length = max(length, h * 2)
    # Bars box in the rotated frame, the number line included in its x span with small margin.
    ys = sorted((cy + side * h * 0.3, cy + side * (h / 2 + length)))
    pad = w * 0.04
    box = np.array([[x0 - pad, ys[0]], [x1 + pad, ys[0]], [x1 + pad, ys[1]], [x0 - pad, ys[1]]], np.float32)
    Minv = cv2.invertAffineTransform(M)
    return cv2.transform(box.reshape(1, -1, 2), Minv)[0]


def rect_corners(pts: np.ndarray) -> np.ndarray:
    return cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float32)


# --- synthetic data ----------------------------------------------------------------------------

SYMS = [("ean13", 0.45), ("code128", 0.3), ("upca", 0.08), ("ean8", 0.07), ("code39", 0.1)]


def random_code(rng: random.Random, kind: str) -> str:
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    if kind == "ean13":
        return digits(12)
    if kind == "upca":
        return digits(11)
    if kind == "ean8":
        return digits(7)
    alphabet = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ" if rng.random() < 0.6 else "0123456789"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(6, 20)))


def render_label(rng: random.Random):
    """Draw bars and the human-readable line on a paper patch. Returns BGR patch and two boxes."""
    kind = rng.choices([s for s, _ in SYMS], [p for _, p in SYMS])[0]
    code = random_code(rng, kind)
    bc = pybarcode.get(kind, code)
    modules = "".join(bc.build())
    text = bc.get_fullcode() if hasattr(bc, "get_fullcode") else code
    m = rng.randint(2, 5)
    quiet = 10 * m
    bars_w = len(modules) * m
    bar_h = int(bars_w * rng.uniform(0.15, 0.6)) + 20
    font = ImageFont.truetype(rng.choice(FONTS), max(10, int(bars_w * rng.uniform(0.07, 0.12))))
    if kind in ("ean13", "upca") and rng.random() < 0.6:
        text = f"{text[0]} {text[1:7]} {text[7:]}" if kind == "ean13" else text
    tb = font.getbbox(text)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    gap = int(th * rng.uniform(0.1, 0.5))
    W = max(bars_w, tw) + 2 * quiet
    H = bar_h + gap + th + 2 * quiet
    paper = tuple(int(c) for c in np.clip(np.array([rng.randint(215, 255)] * 3) + np.array([rng.randint(-15, 5) for _ in range(3)]), 0, 255))
    ink = tuple([rng.randint(0, 50)] * 3)
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    bx = (W - bars_w) // 2
    for i, c in enumerate(modules):
        if c == "1":
            d.rectangle([bx + i * m, quiet, bx + (i + 1) * m - 1, quiet + bar_h], fill=ink)
    tx, ty = (W - tw) // 2, quiet + bar_h + gap
    d.text((tx - tb[0], ty - tb[1]), text, font=font, fill=ink)
    bars = np.array([[bx, quiet], [bx + bars_w, quiet], [bx + bars_w, quiet + bar_h], [bx, quiet + bar_h]], np.float32)
    num = np.array([[tx, ty], [tx + tw, ty], [tx + tw, ty + th], [tx, ty + th]], np.float32)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), bars, num


def random_background(rng: random.Random, backgrounds: list[np.ndarray]) -> np.ndarray:
    S = MAX_SIDE
    r = rng.random()
    if r < 0.6 and backgrounds:
        bg = rng.choice(backgrounds)
        h, w = bg.shape[:2]
        cw, ch = rng.randint(w // 3, w), rng.randint(h // 3, h)
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        bg = bg[y:y + ch, x:x + cw]
    elif r < 0.8:
        bg = np.random.randint(0, 255, (16, 16, 3), np.uint8)
        bg = cv2.GaussianBlur(cv2.resize(bg, (S, S)), (0, 0), 25)
    else:
        bg = np.full((S, S, 3), rng.randint(30, 230), np.uint8)
        bg = np.clip(bg.astype(np.int16) + np.random.randint(-20, 20, bg.shape), 0, 255).astype(np.uint8)
    ar = rng.choice([3 / 4, 4 / 3, 1.0, 9 / 16, 16 / 9])
    W = S if ar >= 1 else int(S * ar)
    H = int(W / ar)
    return cv2.resize(bg, (W, H))


def paste(bg: np.ndarray, label: np.ndarray, boxes: list[np.ndarray], rng: random.Random, occupied: list):
    H, W = bg.shape[:2]
    lh, lw = label.shape[:2]
    target_w = W * rng.uniform(0.15, 0.7)
    s = target_w / lw
    angle = rng.choice([rng.uniform(-15, 15)] * 3 + [rng.uniform(-180, 180), 90 + rng.uniform(-10, 10), -90 + rng.uniform(-10, 10)])
    src = np.array([[0, 0], [lw, 0], [lw, lh], [0, lh]], np.float32)
    # Scale, rotate, then jitter the corners for perspective.
    c = src.mean(axis=0)
    R = cv2.getRotationMatrix2D(tuple(c), angle, s)
    dst = cv2.transform(src.reshape(1, -1, 2), R)[0]
    jit = lw * s * 0.06
    dst += np.array([[rng.uniform(-jit, jit), rng.uniform(-jit, jit)] for _ in range(4)], np.float32)
    mn, mx = dst.min(axis=0), dst.max(axis=0)
    if (mx - mn)[0] >= W or (mx - mn)[1] >= H:
        return None
    for _ in range(20):
        off = np.array([rng.uniform(-mn[0], W - mx[0]), rng.uniform(-mn[1], H - mx[1])], np.float32)
        rect = (*(mn + off), *(mx + off))
        if not any(rect[0] < o[2] and rect[2] > o[0] and rect[1] < o[3] and rect[3] > o[1] for o in occupied):
            break
    else:
        return None
    occupied.append(rect)
    P = cv2.getPerspectiveTransform(src, dst + off)
    warped = cv2.warpPerspective(label, P, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((lh, lw), 255, np.uint8), P, (W, H))
    # Slight shading so the label is lit like the scene.
    shade = rng.uniform(0.7, 1.05)
    bg[mask > 0] = np.clip(warped[mask > 0].astype(np.float32) * shade, 0, 255).astype(np.uint8)
    return [cv2.perspectiveTransform(b.reshape(1, -1, 2), P)[0] for b in boxes]


# --- writing -----------------------------------------------------------------------------------

def write_sample(split: str, name: str, img: np.ndarray, objs: list[tuple[int, np.ndarray]]):
    h, w = img.shape[:2]
    lines = []
    for cls, pts in objs:
        c = rect_corners(pts)
        c[:, 0] = np.clip(c[:, 0] / w, 0, 1)
        c[:, 1] = np.clip(c[:, 1] / h, 0, 1)
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in c.reshape(-1)))
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")


def augment_real(img, objs, rng):
    """Random rotation + crop + scale of a real sample, keeping all boxes inside."""
    h, w = img.shape[:2]
    ang = rng.choice([rng.uniform(-20, 20), rng.uniform(-180, 180), 90, -90, 180])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, M, (nw, nh), borderMode=cv2.BORDER_REFLECT)
    objs = [(c, cv2.transform(p.reshape(1, -1, 2), M)[0]) for c, p in objs]
    allp = np.concatenate([p for _, p in objs])
    mn, mx = allp.min(axis=0), allp.max(axis=0)
    # Random crop that still contains every box.
    x0 = rng.uniform(0, max(0, mn[0] - 10)); y0 = rng.uniform(0, max(0, mn[1] - 10))
    x1 = rng.uniform(min(nw, mx[0] + 10), nw); y1 = rng.uniform(min(nh, mx[1] + 10), nh)
    out = out[int(y0):int(y1), int(x0):int(x1)]
    objs = [(c, p - np.array([int(x0), int(y0)], np.float32)) for c, p in objs]
    return out, objs


def scale_to(img, objs, max_side):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), [(c, p * s) for c, p in objs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=1600)
    ap.add_argument("--real-aug", type=int, default=30, help="degraded copies per real training image")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
    preview = ROOT / "data" / "preview"
    preview.mkdir(parents=True, exist_ok=True)

    backgrounds = []
    n_written = {"train": 0, "val": 0}
    for idx, path, num_pts, code in parse_annotations():
        img = cv2.imread(str(path))
        hits = zxingcpp.read_barcodes(img)
        hint = None
        if hits:
            p = hits[0].position
            hint = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                             [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], np.float32)
        bars = derive_bars(img, num_pts, hint)
        objs = [(0, bars), (1, num_pts)]
        vis = img.copy()
        for c, p in objs:
            cv2.polylines(vis, [rect_corners(p).astype(np.int32)], True, (0, 0, 255) if c == 0 else (0, 200, 0), 8)
        cv2.imwrite(str(preview / f"real_{idx}.jpg"), cv2.resize(vis, None, fx=0.25, fy=0.25))

        # Background crops for synthetic data, with the real barcode painted out.
        bg = img.copy()
        allp = np.concatenate([rect_corners(p) for _, p in objs]).astype(np.int32)
        cv2.fillConvexPoly(bg, cv2.convexHull(allp), tuple(int(v) for v in cv2.mean(img)[:3]))
        backgrounds.append(cv2.resize(bg, None, fx=0.4, fy=0.4))

        split = "val" if idx in VAL_REAL else "train"
        base, bobjs = scale_to(img, objs, MAX_SIDE)
        write_sample(split, f"real{idx}_orig", base, bobjs)
        n_written[split] += 1
        copies = args.real_aug if split == "train" else 8
        for k in range(copies):
            a, aobjs = augment_real(img, objs, rng)
            a, aobjs = scale_to(a, aobjs, MAX_SIDE)
            write_sample(split, f"real{idx}_aug{k}", random_degrade(a, rng), aobjs)
            n_written[split] += 1

    n_val_syn = max(1, args.synthetic // 10)
    for i in range(args.synthetic):
        split = "val" if i < n_val_syn else "train"
        bg = random_background(rng, backgrounds)
        occupied, objs = [], []
        for _ in range(rng.choices([1, 2, 3], [0.7, 0.22, 0.08])[0]):
            label, bars, num = render_label(rng)
            res = paste(bg, label, [bars, num], rng, occupied)
            if res:
                objs += [(0, res[0]), (1, res[1])]
        if not objs:
            continue
        img = random_degrade(bg, rng, strength=1.2)
        write_sample(split, f"syn{i:05d}", img, objs)
        n_written[split] += 1
        if i < 12:
            vis = img.copy()
            for c, p in objs:
                cv2.polylines(vis, [rect_corners(p).astype(np.int32)], True, (0, 0, 255) if c == 0 else (0, 200, 0), 2)
            cv2.imwrite(str(preview / f"syn_{i}.jpg"), vis)

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: barcode\n  1: number\n"
    )
    print("written", n_written, "->", OUT)


if __name__ == "__main__":
    main()
