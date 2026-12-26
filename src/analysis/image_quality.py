"""Image-only features for document preprocessing."""

import cv2
import numpy as np


def _skew(gray):
    """Maximize horizontal ink alignment after rotating by the candidate angle."""
    h, w = gray.shape
    if min(h, w) < 32:
        return 0.0, 0.0
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    # Ignore scanner borders and reject images with little usable evidence.
    dy, dx = max(1, h // 50), max(1, w // 50)
    y, x = np.nonzero(ink[dy:-dy, dx:-dx])
    if len(x) < 100 or len(x) > 0.35 * h * w or np.ptp(x) < w / 4:
        return 0.0, 0.0
    if len(x) > 24000:
        idx = np.random.default_rng(42).choice(len(x), 24000, replace=False)
        x, y = x[idx], y[idx]
    x = x.astype(np.float32) - w / 2
    y = y.astype(np.float32) - h / 2

    def score(angle):
        rad = np.deg2rad(angle)
        rows = np.rint(y * np.cos(rad) - x * np.sin(rad)).astype(np.int32)
        profile = np.bincount(rows - rows.min()).astype(float)
        # Differences suppress slow variations caused by the page outline.
        diff = profile[3:] - profile[:-3]
        return diff @ diff

    angles = np.arange(-15, 16)
    scores = np.array([score(a) for a in angles])
    best = angles[scores.argmax()]
    fine = np.arange(max(-150, best * 10 - 9), min(150, best * 10 + 9) + 1) / 10
    angle = max(fine, key=score)
    peak = score(angle)
    rival = scores[np.abs(angles - angle) >= 3].max()
    confidence = np.clip(1.5 * (peak - rival) / max(peak, 1), 0, 1)
    if abs(angle) == 15:
        confidence = 0.0
    return float(angle), float(confidence)


def quality(image):
    """Return flat numeric features for a nonempty uint8 BGR page."""
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or not image.size):
        raise ValueError("Expected a nonempty uint8 BGR image")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1, 1280 / max(height, width))
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    mean, std = cv2.meanStdDev(gray)
    pixels = gray.astype(np.float32)
    local_mean = cv2.blur(pixels, (31, 31))
    local_var = cv2.blur(pixels * pixels, (31, 31)) - local_mean**2
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    background = cv2.resize(cv2.dilate(gray, np.ones((21, 21), np.uint8)),
                            (8, 8), interpolation=cv2.INTER_AREA)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    p05, median, p95 = np.percentile(gray, [5, 50, 95])
    laplacian = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    angle, confidence = _skew(gray)
    return {
        "brightness": mean.item(),
        "contrast": std.item(),
        "local_contrast": float(np.sqrt(np.maximum(local_var, 0)).mean()),
        "median": float(median),
        "p05": float(p05),
        "p95": float(p95),
        "dynamic_range": int(np.ptp(gray)),
        "sharpness": laplacian,
        "laplacian": laplacian,
        "tenengrad": float(np.mean(gradient_x**2 + gradient_y**2)),
        "noise": float(np.median(residual)),
        "angle": angle,
        "skew_confidence": confidence,
        "background": float(background.std()),
        "dark_density": float(np.mean(gray < 128)),
        "overexposed": float(np.mean(gray >= 250)),
        "empty_space": float(np.mean((local_var < 25) & (local_mean >= 180))),
        "aspect": width / height,
        "width": width,
        "height": height,
    }
