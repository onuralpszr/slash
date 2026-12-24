"""Answers the tile requests of `slash predict --model-command` with an ultralytics model.

Usage: python bridge/ultralytics_detect.py WEIGHTS [DEVICE] REQUEST_JSON
The request path is added by slash. Predictions go to stdout as JSON, one list per image.
"""

import contextlib
import json
import sys

import cv2
from ultralytics import YOLO


def main() -> None:
    weights, *device, request_path = sys.argv[1:]
    with open(request_path, encoding="utf-8") as f:
        request = json.load(f)
    answer = []
    # ultralytics prints to stdout, which is kept for the answer
    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(weights)
        for path in request["images"]:
            result = model.predict(
                cv2.imread(path), conf=request["confidence"], device=device[0] if device else "cpu", verbose=False
            )[0]
            masks = result.masks.xy if result.masks is not None else None
            tile = []
            for i, (x0, y0, x1, y1, score, category) in enumerate(result.boxes.data.tolist()):
                row = {
                    "bbox": [x0, y0, x1, y1],
                    "score": score,
                    "category_id": int(category),
                    "category_name": result.names[int(category)],
                }
                if masks is not None:
                    if len(masks[i]) < 3:
                        continue
                    row["segmentation"] = [masks[i].reshape(-1).tolist()]
                tile.append(row)
            answer.append(tile)
    json.dump(answer, sys.stdout)


if __name__ == "__main__":
    main()
