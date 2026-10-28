"""Barcode detection + reading.

1. Measure image quality and enhance (low light, blur, noise, glare).
2. Detect barcode bars and the printed number line with the YOLO-OBB model.
3. Rectify each barcode and decode it with zxing over many enhancement variants.
4. OCR the number line (RapidOCR) as a second opinion and as fallback when the bars cannot be decoded.
5. Reconcile: decoded value wins; OCR text is checked against it and against EAN/UPC check digits.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from . import enhance

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "barcode_obb.pt"

RUN_WEIGHTS = ROOT / "runs" / "barcode_obb" / "weights"


def newest_weights() -> Path | None:
    """The most recently written weights file of the last training: final model, best or last checkpoint."""
    files = [p for p in (DEFAULT_WEIGHTS, RUN_WEIGHTS / "best.pt", RUN_WEIGHTS / "last.pt") if p.exists()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


PLAUSIBLE = re.compile(r"[0-9A-Za-z \-./+$%:]{4,}")  # characters real serial and product codes use


LINEAR = zxingcpp.BarcodeFormat.LinearCodes if hasattr(zxingcpp.BarcodeFormat, "LinearCodes") else None
BINARIZERS = [zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.GlobalHistogram]


@dataclass
class Detection:
    cls: int
    conf: float
    corners: np.ndarray  # 4x2, image coordinates

    @property
    def center(self):
        return self.corners.mean(axis=0)

    @property
    def size(self):
        (_, _), (w, h), _ = cv2.minAreaRect(self.corners.astype(np.float32))
        return max(w, h), min(w, h)


@dataclass
class BarcodeResult:
    text: str | None  # final answer
    source: str  # "decoder", "ocr", "decoder+ocr" or "none"
    format: str | None = None
    decoded: str | None = None
    decoded_with: str | None = None  # enhancement variant that made the decode work
    ocr_text: str | None = None
    ocr_conf: float | None = None
    checksum_ok: bool | None = None
    kind: str | None = None  # "serial" (top barcode), "model" (last barcode) or "other" (in between)
    agree: bool | None = None  # decoder and OCR give the same characters
    det_conf: float | None = None
    barcode_box: list = field(default_factory=list)
    number_box: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# --- geometry ----------------------------------------------------------------------------------

def order_corners(c: np.ndarray) -> np.ndarray:
    """Order as long edge first: p0->p1 is the long side."""
    c = c.astype(np.float32)
    # Clockwise on screen (y down), otherwise the rectified crop comes out mirrored.
    u, v = c[1] - c[0], c[3] - c[0]
    if u[0] * v[1] - u[1] * v[0] < 0:
        c = c[::-1].copy()
    if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
        c = np.roll(c, -1, axis=0)
    return c


def rectify(img: np.ndarray, corners: np.ndarray, pad_long=0.12, pad_short=0.15, up: np.ndarray | None = None):
    """Warp an oriented box to an axis-aligned crop, long side horizontal.

    If `up` (a point) is given, the crop is flipped so that point lies above the box center.
    """
    c = order_corners(corners)
    u = c[1] - c[0]
    v = c[3] - c[0]
    L, S = np.linalg.norm(u), np.linalg.norm(v)
    if up is not None:
        center = c.mean(axis=0)
        if np.dot(up - center, v) > 0:  # `up` lies toward +v (the bottom) -> flip 180
            c = np.roll(c, 2, axis=0)
            u, v = c[1] - c[0], c[3] - c[0]
    un, vn = u / max(L, 1), v / max(S, 1)
    p0 = c[0] - un * L * pad_long - vn * S * pad_short
    W, H = int(L * (1 + 2 * pad_long)), int(S * (1 + 2 * pad_short))
    src = np.array([p0, p0 + un * W, p0 + un * W + vn * H, p0 + vn * H], np.float32)
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (max(W, 1), max(H, 1)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    ua = cv2.contourArea(a.astype(np.float32)) + cv2.contourArea(b.astype(np.float32)) - inter
    return inter / ua if ua > 0 else 0.0


def merge(dets: list[Detection], thr=0.4) -> list[Detection]:
    dets = sorted(dets, key=lambda d: -d.conf)
    keep: list[Detection] = []
    for d in dets:
        if all(k.cls != d.cls or poly_iou(k.corners, d.corners) < thr for k in keep):
            keep.append(d)
    return keep


# --- text helpers ------------------------------------------------------------------------------

def gtin_ok(s: str) -> bool | None:
    """EAN-8 / UPC-A / EAN-13 / GTIN-14 check digit; None when the text is not a GTIN."""
    if not s.isdigit() or len(s) not in (8, 12, 13, 14):
        return None
    d = [int(x) for x in s]
    total = sum(v * (3 if i % 2 == 0 else 1) for i, v in enumerate(reversed(d[:-1])))
    return (10 - total % 10) % 10 == d[-1]


def ocr_score(res: tuple[str, float]) -> float:
    """How much an OCR result looks like a barcode value: valid check digit, mostly digits or capitals, confident."""
    text, conf = res
    alnum = sum(c.isdigit() or c.isupper() for c in text) / max(len(text), 1)
    return conf + (1.0 if gtin_ok(text) else 0.0) + 0.3 * alnum + (0.2 if "." not in text else 0.0)


def clean_ocr(text: str) -> str:
    t = text.upper().replace(" ", "")
    t = re.sub(r"[^0-9A-Z\-./+]", "", t)
    # Nearly-all-digit strings of GTIN length: map look-alike letters to digits.
    # Alphanumeric codes (Code 128/39) keep their letters.
    digits = t.translate(str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}))
    digits = re.sub(r"[^0-9]", "", digits)
    if sum(ch.isdigit() for ch in t) >= 0.85 * max(len(t), 1) and len(digits) in (8, 12, 13, 14):
        return digits
    return t


# --- main reader -------------------------------------------------------------------------------

class BarcodeReader:
    def __init__(self, weights: str | Path | None = None, conf: float = 0.2, imgsz: int = 960,
                 ocr: bool = True, device: str | None = None):
        from ultralytics import YOLO

        weights = weights or newest_weights() or "none.pt"  # default: newest training output
        self.weights = Path(weights)
        self.model = YOLO(str(weights)) if self.weights.exists() else None
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.ocr = None
        if ocr:
            from rapidocr_onnxruntime import RapidOCR

            self.ocr = RapidOCR()

    # detection

    def detect(self, img: np.ndarray, q: enhance.Quality) -> list[Detection]:
        if self.model is None:
            return []
        imgs = [img]
        if q.dark or q.bright or q.low_contrast or q.blurry or q.noisy:
            imgs.append(enhance.auto_enhance(img, q))
        dets = []
        for im in imgs:
            for r in self.model.predict(im, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.device):
                if r.obb is None:
                    continue
                for pts, c, s in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy()):
                    dets.append(Detection(int(c), float(s), pts))
        return merge(dets)

    # decoding

    @staticmethod
    def decode_variants(img: np.ndarray, deep=True):
        """zxing over the enhancement variants of `img`, as (barcode, variant name, verified).

        A hit from a safe variant is verified at once. Hits from aggressive variants (deblur,
        thresholding, inversion) are verified only when two different variants give the same text;
        otherwise the most frequent one comes back with verified=False.
        """
        seen: dict[str, tuple] = {}
        names: dict[str, set] = {}
        for name, v in enhance.variants(img, deep=deep):
            for b in BINARIZERS:
                kw = dict(try_rotate=True, try_downscale=True, try_invert=True, binarizer=b)
                if LINEAR is not None:
                    kw["formats"] = LINEAR
                hits = zxingcpp.read_barcodes(v, **kw)
                if not hits:
                    continue
                h = hits[0]
                if not PLAUSIBLE.fullmatch(h.text):
                    continue  # unusual characters: almost always a false Code 128 decode
                if name in enhance.SAFE_VARIANTS:
                    return h, name, True
                seen.setdefault(h.text, (h, name))
                names.setdefault(h.text, set()).add(name)
                if len(names[h.text]) >= 2:
                    return h, name, True
        if seen:
            text = max(names, key=lambda t: len(names[t]))
            return seen[text][0], seen[text][1], False
        return None

    def decode(self, crop: np.ndarray, deep=True):
        """(text, format, label, verified) of the first decode, or None."""
        h, w = crop.shape[:2]
        scales = [1.0]
        if w < 400:
            scales.append(min(4.0, 600 / max(w, 1)))
        if w > 1600:
            scales.insert(0, 1200 / w)
        weak = None
        for s in scales:
            c = crop if s == 1.0 else cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            hit = self.decode_variants(c, deep)
            if hit and hit[2]:
                return hit[0].text, hit[0].format.name, f"{hit[1]}@{s:.1f}x", True
            if hit and weak is None:
                weak = (hit[0].text, hit[0].format.name, f"{hit[1]}@{s:.1f}x", False)
        return weak

    # OCR

    def read_text(self, crop: np.ndarray):
        """OCR a rectified number-line crop. Tries both orientations and a few enhancements."""
        if self.ocr is None:
            return None
        h = crop.shape[0]
        if h < 48:
            crop = cv2.resize(crop, None, fx=48 / h, fy=48 / h, interpolation=cv2.INTER_CUBIC)
        best = None
        g = enhance.to_gray(crop)
        cands = [("gray", g), ("clahe", enhance.clahe(g, 2.5)), ("unsharp", enhance.unsharp(g, 1.2, 1.0))]
        q = enhance.analyze(g)
        if q.dark or q.low_contrast:
            cands.insert(0, ("gamma+clahe", enhance.clahe(enhance.auto_gamma(g, 0.5), 2.5)))
        if q.noisy:
            cands.append(("denoise", enhance.denoise(g, 10)))
        for flip in (False, True):
            for _, im in cands:
                im = cv2.rotate(im, cv2.ROTATE_180) if flip else im
                res, _ = self.ocr(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
                if not res:
                    continue
                res = sorted(res, key=lambda r: np.mean([p[0] for p in r[0]]))  # left to right
                text = clean_ocr("".join(r[1] for r in res))
                conf = float(np.mean([r[2] for r in res]))
                if len(text) >= 4 and (best is None or conf + 0.2 * bool(gtin_ok(text)) > best[1] + 0.2 * bool(gtin_ok(best[0]))):
                    best = (text, conf)
            if best and best[1] > 0.9:
                break
        return best

    # full read

    def read(self, img: np.ndarray, deep=True, prefer: str = "serial") -> list[BarcodeResult]:
        """Read every barcode in the image.

        `prefer` orders the results: "serial" puts the top barcode first, "model" puts the last
        (bottom) barcode first, "top" sorts top to bottom. Unread barcodes always come last.
        """
        q = enhance.analyze(img)
        dets = self.detect(img, q)
        bars = [d for d in dets if d.cls == 0]
        nums = [d for d in dets if d.cls == 1]
        results, used = [], set()

        for b in bars:
            bl, _ = b.size
            cand = sorted((float(np.linalg.norm(n.center - b.center)), i) for i, n in enumerate(nums) if i not in used)
            cand = [i for d, i in cand if d < bl][:3]
            near = nums[cand[0]] if cand else None
            # Bars crop is oriented so the number line, when known, ends up below the bars.
            up = (2 * b.center - near.center) if near is not None else None
            crop = rectify(img, b.corners, 0.15, 0.1, up=up)
            dec = self.decode(crop, deep)
            if dec is None or not dec[3]:
                # Wider crop including the number line, sometimes helps when the box is tight.
                pts = np.concatenate([b.corners, near.corners]) if near is not None else b.corners
                wide = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
                dec = self.decode(rectify(img, wide, 0.25, 0.25), deep=False) or dec

            ocr, num = None, None
            # With verified bars one OCR pass (nearest line) is only a cross-check. Without them the OCR
            # text is the answer, so try each nearby line and keep the one that looks like a barcode value.
            for i in (cand if dec is None or not dec[3] else cand[:1]):
                n = nums[i]
                # The printed line spans about the bars' width; a tight number box can clip end characters.
                pad = max(0.08, (bl / max(n.size[0], 1) - 1) / 2 + 0.06)
                res = self.read_text(rectify(img, n.corners, min(pad, 0.4), 0.35, up=b.center))
                if res and (ocr is None or ocr_score(res) > ocr_score(ocr)):
                    ocr, num = res, n
            if num is None and near is not None:
                num = near
            if num is not None:
                used.add(nums.index(num))
            if ocr is None and near is None:
                # No number box: OCR the strip just below the bars.
                tcrop = crop[int(crop.shape[0] * 0.75):]
                ocr = self.read_text(tcrop) if tcrop.size else None
            results.append(self._combine(dec, ocr, b, num))

        # Numbers without bars (bars too damaged to detect): OCR only.
        taken = [np.array(r.barcode_box or r.number_box, np.float32) for r in results]
        for i, n in enumerate(nums):
            # A second number box right next to an already read barcode is a duplicate of its text line.
            near = any(np.linalg.norm(t.mean(axis=0) - n.center) < n.size[0] * 0.8 for t in taken)
            if i in used or near or any(poly_iou(n.corners, t) > 0.05 for t in taken):
                continue
            ocr = self.read_text(rectify(img, n.corners, 0.06, 0.35))
            if ocr and ocr[1] >= 0.8 and len(ocr[0]) >= 6 and sum(c.isdigit() for c in ocr[0]) >= 4:
                results.append(self._combine(None, ocr, None, n))

        # Whole-image zxing pass: covers barcodes the detector missed, and is the only pass without a detector.
        known = {r.text for r in results if r.text}
        hits = [(h, 1.0) for im in (img, enhance.auto_enhance(img, q)) for h in zxingcpp.read_barcodes(im)]
        if not results or any(r.source in ("none", "ocr") for r in results):
            # Some bars are still undecoded: retry the whole frame with the enhancement variants.
            small = enhance.resize_max(img, 1600)
            hit = self.decode_variants(small, deep=False)
            if hit and hit[2]:
                hits.append((hit[0], img.shape[1] / small.shape[1]))
        for h, hs in hits:
            p = h.position
            box = [[p.top_left.x * hs, p.top_left.y * hs], [p.top_right.x * hs, p.top_right.y * hs],
                   [p.bottom_right.x * hs, p.bottom_right.y * hs], [p.bottom_left.x * hs, p.bottom_left.y * hs]]
            if h.text in known:
                continue
            center = np.mean(box, axis=0)
            inside = [r for r in results if r.barcode_box and cv2.pointPolygonTest(
                np.array(r.barcode_box, np.float32), tuple(map(float, center)), False) >= 0]
            if inside and inside[0].source in ("none", "ocr"):
                # Detector box was right but its crop did not decode: the decoded value replaces OCR.
                r = inside[0]
                r.text, r.decoded, r.format, r.decoded_with = h.text, h.text, h.format.name, "full-image"
                r.agree = clean_ocr(h.text) == r.ocr_text if r.ocr_text else None
                r.source = "decoder+ocr" if r.agree else "decoder"
            elif not inside:
                results.append(BarcodeResult(text=h.text, source="decoder", format=h.format.name, decoded=h.text,
                                             decoded_with="full-image", barcode_box=box))
            known.add(h.text)

        # OCR text that merely contains another barcode's value (stray neighbours) is not a new code.
        texts = [r.text for r in results if r.text]
        results = [r for r in results if not (r.source == "ocr" and any(t != r.text and t in r.text for t in texts))]
        for r in results:
            r.checksum_ok = gtin_ok(r.text) if r.text else None
        assign_kinds(results)
        return sort_results(results, prefer)

    @staticmethod
    def _combine(dec, ocr, b: Detection | None, n: Detection | None) -> BarcodeResult:
        r = BarcodeResult(text=None, source="none",
                          det_conf=round(b.conf if b else n.conf, 3),
                          barcode_box=b.corners.round(1).tolist() if b else [],
                          number_box=n.corners.round(1).tolist() if n else [])
        if ocr:
            r.ocr_text, r.ocr_conf = ocr[0], round(ocr[1], 3)
        if dec and not dec[3] and not (r.ocr_text and clean_ocr(dec[0]) == r.ocr_text):
            # Single hit from an aggressive variant that OCR does not confirm: likely a false decode.
            r.decoded_with = f"rejected unverified {dec[0]} ({dec[2]})"
            dec = None
        if dec:
            r.text, r.format, r.decoded_with = dec[0], dec[1], dec[2]
            r.decoded, r.source = dec[0], "decoder"
            if r.ocr_text:
                r.agree = clean_ocr(dec[0]) == r.ocr_text
                if r.agree:
                    r.source = "decoder+ocr"
        elif r.ocr_text:
            r.text, r.source = r.ocr_text, "ocr"
        return r


def box_top(r: BarcodeResult) -> float:
    box = r.barcode_box or r.number_box
    return float(np.mean(np.array(box)[:, 1])) if box else 1e9


def assign_kinds(results: list[BarcodeResult]):
    """Label by position: the top barcode is the serial number, the last one the model code.

    A single barcode cannot be told apart by position, so the format decides: EAN/UPC/GTIN is a
    model code, anything else a serial number.
    """
    read = sorted((r for r in results if r.text), key=box_top)
    if len(read) == 1:
        r = read[0]
        gtin_fmt = r.format in ("EAN13", "EAN8", "UPCA", "UPCE", "DataBar") or (r.format is None and r.checksum_ok)
        r.kind = "model" if gtin_fmt else "serial"
        return
    for i, r in enumerate(read):
        r.kind = "serial" if i == 0 else ("model" if i == len(read) - 1 else "other")


def sort_results(results: list[BarcodeResult], prefer: str = "serial") -> list[BarcodeResult]:
    def key(r):
        first = 0 if prefer == "top" else int(r.kind != prefer)
        return (r.text is None, first, box_top(r))

    return sorted(results, key=key)


def draw(img: np.ndarray, results: list[BarcodeResult]) -> np.ndarray:
    out = img.copy()
    t = max(2, int(max(img.shape[:2]) / 600))
    for i, r in enumerate(results):
        if r.barcode_box:
            cv2.polylines(out, [np.array(r.barcode_box, np.int32)], True, (0, 0, 255), t)
        if r.number_box:
            cv2.polylines(out, [np.array(r.number_box, np.int32)], True, (0, 200, 0), t)
        anchor = np.array(r.barcode_box or r.number_box, np.float32).min(axis=0).astype(int)
        label = f"{i + 1}. {r.text or '?'} [{r.kind or r.source}]"
        fs = t * 0.5
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        y = max(th + 4, anchor[1] - 6)
        cv2.rectangle(out, (anchor[0], y - th - 4), (anchor[0] + tw + 4, y + 4), (0, 0, 0), -1)
        cv2.putText(out, label, (anchor[0] + 2, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)
    return out
