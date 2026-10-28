"""Image enhancement for hard capture conditions: low light, blur, noise, low contrast, glare.

`analyze` measures the image, `auto_enhance` builds one cleaned image for the detector, and
`variants` yields many alternative versions of a crop so the decoder and OCR can try each one.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Quality:
    brightness: float  # mean luma, 0-255
    contrast: float  # luma standard deviation
    sharpness: float  # variance of the Laplacian, scale independent (computed at 1024 px)
    noise: float  # estimated sigma of the noise

    @property
    def dark(self) -> bool:
        return self.brightness < 90

    @property
    def bright(self) -> bool:
        return self.brightness > 200

    @property
    def low_contrast(self) -> bool:
        return self.contrast < 40

    @property
    def blurry(self) -> bool:
        return self.sharpness < 120

    @property
    def noisy(self) -> bool:
        return self.noise > 6


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def estimate_noise(gray: np.ndarray) -> float:
    # Immerkaer's fast noise estimate.
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def analyze(img: np.ndarray) -> Quality:
    g = to_gray(resize_max(img, 1024))
    return Quality(
        brightness=float(g.mean()),
        contrast=float(g.std()),
        sharpness=float(cv2.Laplacian(g, cv2.CV_64F).var()),
        noise=estimate_noise(g),
    )


# --- single operations -------------------------------------------------------------------------

def gamma(img: np.ndarray, g: float) -> np.ndarray:
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def auto_gamma(img: np.ndarray, target: float = 0.5) -> np.ndarray:
    """Pick the gamma that moves mean brightness to `target` (0-1)."""
    mean = max(to_gray(img).mean() / 255.0, 1e-3)
    g = np.clip(np.log(target) / np.log(mean), 0.3, 3.0)
    return gamma(img, float(g))


def clahe(img: np.ndarray, clip: float = 2.5, tile: int = 8) -> np.ndarray:
    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return op.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def retinex(img: np.ndarray, sigmas=(15, 80, 250)) -> np.ndarray:
    """Multi-scale Retinex on luma: removes uneven lighting and lifts shadows."""
    small = img.ndim == 2
    lab = None if small else cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = (img if small else lab[..., 0]).astype(np.float32) + 1.0
    out = np.zeros_like(L)
    for s in sigmas:
        out += np.log(L) - np.log(cv2.GaussianBlur(L, (0, 0), s) + 1.0)
    out = cv2.normalize(out / len(sigmas), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if small:
        return out
    lab[..., 0] = out
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, strength: float = 7) -> np.ndarray:
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def unsharp(img: np.ndarray, sigma: float = 2.0, amount: float = 1.5) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def wiener_deblur(gray: np.ndarray, sigma: float = 1.5, snr: float = 0.01) -> np.ndarray:
    """Wiener deconvolution with a Gaussian PSF. Recovers bar edges from mild defocus blur."""
    g = gray.astype(np.float32) / 255.0
    h, w = g.shape
    k = cv2.getGaussianKernel(int(sigma * 6) | 1, sigma)
    psf = np.zeros((h, w), np.float32)
    kh = k @ k.T
    psf[: kh.shape[0], : kh.shape[1]] = kh
    psf = np.roll(psf, (-(kh.shape[0] // 2), -(kh.shape[1] // 2)), axis=(0, 1))
    H = np.fft.fft2(psf)
    G = np.fft.fft2(g)
    F = G * np.conj(H) / (np.abs(H) ** 2 + snr)
    out = np.real(np.fft.ifft2(F))
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def motion_deblur_h(gray: np.ndarray, length: int = 7, snr: float = 0.02) -> np.ndarray:
    """Wiener deconvolution for horizontal motion blur (hand shake along the bars' axis)."""
    g = gray.astype(np.float32) / 255.0
    h, w = g.shape
    psf = np.zeros((h, w), np.float32)
    psf[0, :length] = 1.0 / length
    psf = np.roll(psf, -(length // 2), axis=1)
    H = np.fft.fft2(psf)
    F = np.fft.fft2(g) * np.conj(H) / (np.abs(H) ** 2 + snr)
    return np.clip(np.real(np.fft.ifft2(F)) * 255, 0, 255).astype(np.uint8)


def reduce_glare(img: np.ndarray) -> np.ndarray:
    """Inpaint blown-out highlights (specular reflection on glossy packaging)."""
    g = to_gray(img)
    mask = cv2.dilate((g > 245).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    if mask.mean() < 0.5 or mask.mean() > 60:
        return img
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def binarize(gray: np.ndarray, block: int = 31) -> np.ndarray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block | 1, 10)


# --- pipelines -------------------------------------------------------------------------------

def auto_enhance(img: np.ndarray, q: Quality | None = None) -> np.ndarray:
    """One cleaned image for the detector, chosen from the measured quality."""
    q = q or analyze(img)
    out = img
    if q.noisy:
        # NL-means is slow on 12 MP photos, so denoise a smaller copy when the image is big.
        out = cv2.bilateralFilter(out, 7, 40, 7) if max(out.shape[:2]) > 1600 else denoise(out, 6)
    if q.contrast < 30:
        # Whole histogram squeezed into a few gray levels (very dark or washed out): stretch it first.
        out = np.dstack([stretch(out[..., c]) for c in range(3)]) if out.ndim == 3 else stretch(out)
    if q.dark:
        out = auto_gamma(out, 0.45)
    if q.bright:
        out = reduce_glare(gamma(out, 1.6))
    if q.dark or q.low_contrast or q.bright:
        out = clahe(out, 2.0)
    if q.blurry:
        out = unsharp(out, 2.0, 1.2)
    return out


def stretch(gray: np.ndarray, lo: float = 1, hi: float = 99) -> np.ndarray:
    """Percentile contrast stretch. Recovers images whose whole histogram sits in a few gray levels."""
    a, b = np.percentile(gray, [lo, hi])
    if b - a < 2:
        return gray
    return np.clip((gray.astype(np.float32) - a) * 255.0 / (b - a), 0, 255).astype(np.uint8)


# Variants that only rescale or lightly filter. Anything else (deblur, thresholding, inversion) can
# invent bars, so a decode from them needs a second opinion.
SAFE_VARIANTS = {"gray", "clahe", "gamma+clahe", "unsharp", "denoise", "denoise+unsharp"}


def vertical_blur(gray: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """Average along the bars. On a rectified crop the bars run vertically, so smoothing along y removes
    noise (it drops by the square root of the averaged rows) while the bar edges stay sharp."""
    k = max(3, int(gray.shape[0] * frac)) | 1
    return cv2.GaussianBlur(gray, (1, k), sigmaX=0, sigmaY=k / 3)


def variants(crop: np.ndarray, deep: bool = True):
    """Yield (name, gray image) alternatives of a barcode crop, cheapest and most likely first."""
    g = to_gray(crop)
    yield "gray", g
    q = analyze(g)
    if q.contrast < 30:
        st = stretch(g)
        yield "stretch", st
        yield "stretch+denoise", denoise(cv2.GaussianBlur(st, (3, 3), 0), 12)
        yield "stretch+vblur", stretch(vertical_blur(st))
        yield "stretch+clahe", clahe(st, 3.0)
    yield "clahe", clahe(g, 3.0)
    if q.dark or q.low_contrast:
        yield "gamma+clahe", clahe(auto_gamma(g, 0.5), 3.0)
        yield "retinex", retinex(g)
    yield "unsharp", unsharp(g, 1.5, 2.0)
    if q.noisy or q.contrast < 30:
        yield "vblur", clahe(vertical_blur(g), 2.0)
    if q.noisy:
        dn = denoise(g, 10)
        yield "denoise", dn
        yield "denoise+unsharp", unsharp(dn, 1.5, 1.5)
    if not deep:
        return
    for s in (1.0, 2.0, 3.0):
        yield f"wiener{s}", wiener_deblur(g, s, 0.01 if s < 2 else 0.02)
    for n in (5, 9, 15):
        yield f"motion{n}", motion_deblur_h(g, n)
    yield "otsu", cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    yield "adaptive", binarize(clahe(g, 2.0))
    yield "glare", to_gray(reduce_glare(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)))
    yield "invert", 255 - g
