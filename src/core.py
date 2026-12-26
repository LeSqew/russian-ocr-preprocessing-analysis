"""Geometry, image I/O, deterministic transforms and DB inference."""

import hashlib
import json
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import requests
import yaml

CONFIG = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf8"))
D = CONFIG["detector"]
P = CONFIG["preprocessing"]
LOCAL = threading.local()
cv2.setNumThreads(1)


def load_image(image_path: str) -> np.ndarray:
    path, _, member = str(image_path).partition("::")
    if member:
        if getattr(LOCAL, "archive", None) != path:
            LOCAL.zip = zipfile.ZipFile(path)
            LOCAL.archive = path
        data = LOCAL.zip.read(member)
    else:
        data = Path(path).read_bytes()
    image = (
        cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if data
        else None
    )
    if image is None:
        raise ValueError(f"Не удалось декодировать {image_path}")
    return image


def references(dataset: str) -> dict:
    with open(f"data/cache/{dataset}.jsonl", encoding="utf-8-sig") as f:
        return {r["sample_id"]: r["polygons"] for r in map(json.loads, f)}


def cache_path(sample_id: str, method: str) -> Path:
    return Path("data/cache/predictions") / method / f"{sample_id}.json"


def cached(sample_id: str, method: str) -> dict:
    return json.loads(cache_path(sample_id, method).read_bytes())


def rotate(image: np.ndarray, angle: float):
    """Expand canvas to avoid clipping; matrix maps source into result."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
    size = np.ceil(np.abs(matrix[:, :2]) @ [w, h]).astype(int)
    matrix[:, 2] += (size - [w, h]) / 2
    return cv2.warpAffine(image, matrix, tuple(size), borderValue=(255, 255, 255)), matrix


def restore(polygons, matrix, shape):
    if not len(polygons):
        return []
    points = cv2.transform(np.asarray(polygons, np.float32), cv2.invertAffineTransform(matrix))
    return np.clip(points, 0, [shape[1], shape[0]]).round(3).tolist()


def preprocess(image: np.ndarray, method: str, q: dict):
    affine = np.eye(2, 3)
    if method not in P["methods"]:
        raise ValueError(method)
    if method in ("P07", "P08b"):
        angle = q["angle"]
        if q["skew_confidence"] >= P["confidence"] and P["min_angle"] <= abs(angle) <= P["max_angle"]:
            image, affine = rotate(image, angle)
    if method in ("P00", "P07"):
        return image, affine
    if method == "P05":
        return cv2.medianBlur(image, P["median"]), affine
    if method == "P06":
        blurred = cv2.GaussianBlur(image, (0, 0), P["unsharp_sigma"])
        a = P["unsharp_amount"]
        return cv2.addWeighted(image, 1 + a, blurred, -a, 0), affine
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method in ("P02", "P08", "P08b"):
        gray = cv2.createCLAHE(P["clahe"], (P["tiles"],) * 2).apply(gray)
        if method == "P08":
            gray = cv2.medianBlur(gray, P["median"])
    elif method == "P03":
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    elif method == "P04":
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            P["adaptive_window"],
            P["adaptive_c"],
        )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), affine


def weights() -> Path:
    path = Path("weights/det.onnx")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        response = requests.get(D["url"], timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != D["sha256"]:
            raise ValueError("SHA-256 загруженной модели")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != D["sha256"]:
        raise ValueError("SHA-256 локальной модели")
    return path


class Detector:
    def __init__(self, device="auto"):
        dml = "DmlExecutionProvider"
        if device == "auto":
            device = "dml" if dml in ort.get_available_providers() else "cpu"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.enable_mem_pattern = False
        providers = [dml] if device == "dml" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(weights()), opts, providers=providers)
        self.backend = self.session.get_providers()[0]
        if self.backend != providers[0]:
            raise RuntimeError(f"Недоступен {device}")
        self.key = self.session.get_inputs()[0].name

    def forward(self, image):
        h, w = image.shape[:2]
        n = D["size"]
        ratio = n / max(h, w)
        oh, ow = round(h * ratio), round(w * ratio)
        resized = cv2.resize(image, (ow, oh))
        canvas = np.zeros((3, n, n), np.float32)
        for channel, (mean, std) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
            cv2.multiply(
                resized[:, :, channel], 1 / (255 * std), dst=canvas[channel, :oh, :ow], dtype=cv2.CV_32F
            )
            canvas[channel, :oh, :ow] -= mean / std
        prob = self.session.run(None, {self.key: canvas[None]})[0][0, 0, :oh, :ow]
        return prob, (w / ow, h / oh)

    @staticmethod
    def decode(prob, scale):
        # DB: approximate each component by a minimum-area rectangle. For
        # rectangles offsetting sides by area/perimeter gives the expanded box.
        contours = cv2.findContours(
            (prob > D["threshold"]).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        polys, scores = [], []
        for c in contours:
            center, (w, h), angle = cv2.minAreaRect(c)
            if min(w, h) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            mask = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(mask, [c], 0, 1, -1, offset=(-x, -y))
            score = cv2.mean(prob[y : y + bh, x : x + bw], mask)[0]
            if score < D["confidence"]:
                continue
            delta = D["expansion"] * w * h / (w + h)
            box = cv2.boxPoints((center, (w + delta, h + delta), angle))
            polys.append(box)
            scores.append(round(score, 6))
        if polys:
            polys = (np.clip(polys, 0, prob.shape[::-1]) * scale).tolist()
        return polys, scores

    def detect(self, image):
        return self.decode(*self.forward(image))
