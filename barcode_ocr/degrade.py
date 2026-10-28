"""Random capture degradations used to train the detector for any condition.

Each function takes and returns a BGR uint8 image. `random_degrade` chains a random subset.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def low_light(img, rng: random.Random):
    # Darken, crush the gamma, then add the sensor noise that a dark exposure brings.
    f = rng.uniform(0.15, 0.5)
    out = (img.astype(np.float32) / 255.0) ** rng.uniform(1.2, 2.2) * f
    out += np.random.normal(0, rng.uniform(0.005, 0.03), out.shape)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def overexpose(img, rng):
    out = img.astype(np.float32) * rng.uniform(1.3, 2.0) + rng.uniform(10, 50)
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur(img, rng):
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 3.5))


def motion_blur(img, rng):
    n = rng.randint(5, 21)
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0 / n
    rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1)
    k = cv2.warpAffine(k, rot, (n, n))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def defocus(img, rng):
    r = rng.randint(2, 7)
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1, -1)
    return cv2.filter2D(img, -1, k / k.sum())


def noise(img, rng):
    sigma = rng.uniform(5, 30)
    return np.clip(img.astype(np.float32) + np.random.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def jpeg(img, rng):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(10, 45)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def low_contrast(img, rng):
    a = rng.uniform(0.3, 0.6)
    return np.clip(img.astype(np.float32) * a + 128 * (1 - a), 0, 255).astype(np.uint8)


def shadow(img, rng):
    # A soft linear shadow across the frame (hand or shelf shadow).
    h, w = img.shape[:2]
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * np.cos(ang) + yy * np.sin(ang))
    t = (t - t.min()) / max(t.max() - t.min(), 1)
    edge = rng.uniform(0.3, 0.7)
    m = 1 - rng.uniform(0.4, 0.8) / (1 + np.exp(-(t - edge) * rng.uniform(8, 30)))
    return np.clip(img.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)


def glare(img, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (rng.randint(0, w), rng.randint(0, h)),
                (rng.randint(w // 10, w // 3), rng.randint(h // 20, h // 6)), rng.uniform(0, 180), 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(h, w) / 30) * rng.uniform(0.5, 1.0)
    return np.clip(img.astype(np.float32) + mask[..., None] * 255, 0, 255).astype(np.uint8)


def color_cast(img, rng):
    gains = np.array([rng.uniform(0.6, 1.3) for _ in range(3)], np.float32)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def downscale(img, rng):
    h, w = img.shape[:2]
    s = rng.uniform(0.25, 0.6)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


LIGHT = [low_light, overexpose, low_contrast, shadow, glare, color_cast]
BLUR = [gaussian_blur, motion_blur, defocus, downscale]
SIGNAL = [noise, jpeg]


def random_degrade(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    """Apply 0-4 random degradations: at most one from each group, plus optional extra light ops."""
    out = img
    groups = [LIGHT, BLUR, SIGNAL, LIGHT]
    probs = [0.6, 0.6, 0.5, 0.2]
    for g, p in zip(groups, probs):
        if rng.random() < p * strength:
            out = rng.choice(g)(out, rng)
    return out
