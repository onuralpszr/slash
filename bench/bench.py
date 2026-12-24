"""Times whole commands of SLASH against SAHI and writes bench/results.json.

Run it with a Python that has sahi, ultralytics, onnxruntime and pycocotools:
  python bench/bench.py --onnx yolo11n.onnx --pt yolo11n.pt --photo photo.jpg \
      --coco-dir DIR --coco-json DIR/x.json --truth gt.json --results res.json
"""

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SLASH = str(Path(__file__).resolve().parent.parent / "slash")

PREDICT = """
import sys
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
weights, device, *photos = sys.argv[1:]
m = AutoDetectionModel.from_pretrained("ultralytics", model_path=weights, confidence_threshold=0.25, device=device)
for p in photos:
    r = get_sliced_prediction(p, m, slice_height=256, slice_width=256, overlap_height_ratio=0.2,
                              overlap_width_ratio=0.2, batch_size=8, verbose=0)
    print("found", len(r.object_prediction_list))
"""
SLICE = """
import sys
from sahi.slicing import slice_coco
slice_coco(sys.argv[1], sys.argv[2], "x", output_dir=sys.argv[3], out_ext=".jpg", slice_height=256, slice_width=256,
           overlap_height_ratio=0.1, overlap_width_ratio=0.1)
"""
EVALUATE = """
import sys
from sahi.scripts.coco_evaluation import evaluate
evaluate(sys.argv[1], sys.argv[2], out_dir=sys.argv[3])
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("onnx", "pt", "photo", "coco-dir", "coco-json", "truth", "results"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--photos", type=int, default=16)
    parser.add_argument("--no-gpu", action="store_true")
    a = parser.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="slash-bench-"))
    commands = {}
    for n in (1, a.photos):
        folder = tmp / f"photos{n}"
        folder.mkdir()
        photos = [str(folder / f"{i:03d}{Path(a.photo).suffix}") for i in range(n)]
        for p in photos:
            shutil.copy(a.photo, p)
        for device in ("cpu",) if a.no_gpu else ("cpu", "cuda"):
            slash = [SLASH, "predict", "--model", a.onnx, "--device", device, "--source", str(folder)]
            slash += ["--slice-height", "256", "--slice-width", "256", "--novisual", "--project", str(tmp / "runs")]
            commands[f"yolo {device} {n}", "slash onnx"] = slash
            commands[f"yolo {device} {n}", "sahi pytorch"] = [sys.executable, "-c", PREDICT, a.pt, device, *photos]
            if device == "cpu":
                commands[f"yolo {device} {n}", "sahi onnx"] = [sys.executable, "-c", PREDICT, a.onnx, device, *photos]
    size = ["--slice-size", "256", "--overlap-ratio", "0.1"]
    commands["coco slice", "slash"] = [SLASH, "coco", "slice", "--image-dir", a.coco_dir, "--dataset-json-path", a.coco_json, *size, "--output-dir", str(tmp / "a")]
    commands["coco slice", "sahi"] = [sys.executable, "-c", SLICE, a.coco_json, a.coco_dir, str(tmp / "b")]
    commands["coco evaluate", "slash"] = [SLASH, "coco", "evaluate", "--dataset-json-path", a.truth, "--result-json-path", a.results, "--out-dir", str(tmp / "c")]
    commands["coco evaluate", "sahi"] = [sys.executable, "-c", EVALUATE, a.truth, a.results, str(tmp / "d")]

    times = {key: [] for key in commands}
    # one unmeasured round fills the disk cache, then every round runs all commands once
    for round_ in range(a.repeat + 1):
        for key, command in commands.items():
            started = time.perf_counter()
            done = subprocess.run(command, capture_output=True, text=True, check=False)
            took = time.perf_counter() - started
            if done.returncode:
                sys.exit(f"{key} failed:\n{done.stderr[-2000:]}")
            if round_ == 0 and key[0].startswith("yolo"):
                print(key, done.stdout.strip().splitlines()[-1 if key[1].startswith("sahi") else 0])
            elif round_:
                times[key].append(took * 1000)
    rows = [
        {"task": t, "program": p, "median_ms": round(statistics.median(v), 1), "min_ms": round(min(v), 1), "max_ms": round(max(v), 1)}
        for (t, p), v in times.items()
    ]
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps({"machine": platform.machine(), "repeat": a.repeat, "photos": a.photos, "rows": rows}, indent=2) + "\n")
    for r in rows:
        print(f"{r['task']:14} {r['program']:15} {r['median_ms']:9.1f} ms  ({r['min_ms']:.0f} to {r['max_ms']:.0f})")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
