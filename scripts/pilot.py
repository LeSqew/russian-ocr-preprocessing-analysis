"""Pilot on the first 20 CRC-verified members, even during the initial download."""

import json
import struct
import time
import zipfile
import zlib
from pathlib import Path

import pandas as pd
import psutil
from src.core import Detector, cv2, np


def pages(path):
    with path.open("rb") as f:
        while True:
            magic, _, flags, method, _, _, crc, size, _, n, m = struct.unpack("<4s5H3I2H", f.read(30))
            assert magic == b"PK\x03\x04" and not flags & 8
            name = f.read(n).decode()
            f.read(m)
            raw = f.read(size)
            if method == 8:
                raw = zlib.decompress(raw, -15)
            assert zlib.crc32(raw) == crc
            if name.endswith(".jpg"):
                yield Path(name).name, cv2.imdecode(np.frombuffer(raw, np.uint8), 1)


def main():
    root = Path("data/raw/YAT")
    model = Detector()
    rows = []
    thumb = []
    with zipfile.ZipFile(next(root.rglob("jsons 1.zip"))) as z:
        for name, image in pages(next(root.rglob("images 1.zip*"))):
            start = time.perf_counter()
            pred, scores = model.detect(image)
            elapsed = time.perf_counter() - start
            data = json.loads(z.read("jsons 1/" + Path(name).stem + ".json"))
            info = data["images"][0]
            h, w = image.shape[:2]
            assert info["file_name"] == name
            ref = [
                np.reshape(a["segmentation"][0], (-1, 2)) * [w / info["width"], h / info["height"]]
                for a in data["annotations"]
            ]
            assert all(np.all(np.asarray(p) <= [w, h]) and np.min(p) >= 0 for p in pred)
            rows.append(
                dict(
                    name=name,
                    backend=model.backend,
                    ms=elapsed * 1000,
                    reference=len(ref),
                    detected=len(pred),
                    rss_mb=psutil.Process().memory_info().rss / 2**20,
                )
            )
            if len(thumb) < 4:
                for boxes, color in [(ref, (0, 200, 0)), (pred, (255, 0, 0))]:
                    cv2.polylines(image, [np.int32(x) for x in boxes], True, color, 2)
                thumb.append(cv2.resize(image, (500, 350)))
            if len(rows) == 20:
                break
    Path("examples").mkdir(exist_ok=True)
    cv2.imwrite("examples/pilot.jpg", np.vstack([np.hstack(thumb[:2]), np.hstack(thumb[2:])]))
    df = pd.DataFrame(rows)
    df.to_csv("results/pilot.csv", index=False)
    print(df.describe())


if __name__ == "__main__":
    main()
