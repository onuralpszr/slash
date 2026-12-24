# Models

## YOLO

Export a detection model to ONNX with ultralytics:

```bash
yolo export model=yolo11n.pt format=onnx dynamic=True
```

Then use it on the CPU or on an NVIDIA GPU:

```bash
./slash predict --model yolo11n.onnx --source photos/
./slash predict --model yolo11n.onnx --device cuda --source photos/
```

The GPU needs the CUDA build of ONNX Runtime. Segmentation and rotated boxes do not work yet.

| Option | Default | Meaning |
| --- | --- | --- |
| `--image-size` | 640 | Size a tile is resized to |
| `--model-batch` | 8 | Tiles in one run |
| `--model-iou` | 0.5 | Overlap at which the model drops a duplicate |
| `--threads` | up to 8 | CPU threads |

On a chip with fast and slow cores it helps to stay on the fast ones, for example with `taskset`.

---

## Any other program

`--model-command` runs a program of your choice. The bridge for ultralytics is one:

```bash
./slash predict --source photo.jpg \
  --model-command "python bridge/ultralytics_detect.py yolo11n.pt cpu"
```

The program gets the path of a JSON file:

```json
{"images": ["tile_0.png", "tile_1.png"], "confidence": 0.25}
```

It prints one list of predictions for each image. `segmentation` is optional:

```json
[[{"bbox": [10, 20, 50, 80], "score": 0.9, "category_id": 2, "category_name": "car"}], []]
```
