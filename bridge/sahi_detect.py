"""Answers the tile requests of `slash predict --model-command` with any model SAHI can load.

Usage: python bridge/sahi_detect.py MODEL_TYPE WEIGHTS [DEVICE] REQUEST_JSON
MODEL_TYPE is a SAHI name such as ultralytics, huggingface, torchvision, mmdet, detectron2 or yolov5.
The request path is added by slash. Predictions go to stdout as JSON, one list per image.
"""

import contextlib
import json
import sys

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_prediction


def main() -> None:
    model_type, weights, *device, request_path = sys.argv[1:]
    with open(request_path, encoding="utf-8") as f:
        request = json.load(f)
    answer = []
    # the libraries print to stdout, which is kept for the answer
    with contextlib.redirect_stdout(sys.stderr):
        model = AutoDetectionModel.from_pretrained(
            model_type=model_type,
            model_path=weights,
            confidence_threshold=request["confidence"],
            device=device[0] if device else "cpu",
        )
        for path in request["images"]:
            picture = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            answer.append(
                [
                    {
                        "bbox": [float(v) for v in p.bbox.to_xyxy()],
                        "score": float(p.score.value),
                        "category_id": int(p.category.id),
                        "category_name": str(p.category.name),
                        "segmentation": p.mask.segmentation if p.mask else [],
                    }
                    for p in get_prediction(picture, model, verbose=0).object_prediction_list
                ]
            )
    json.dump(answer, sys.stdout)


if __name__ == "__main__":
    main()
