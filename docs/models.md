# Models

## YOLO

Export a model to ONNX with ultralytics:

```bash
yolo export model=yolo11n.pt format=onnx dynamic=True
```

Then use it on the CPU or on an NVIDIA GPU:

```bash
./slash predict --model yolo11n.onnx --source photos/
./slash predict --model yolo11n.onnx --device cuda --source photos/
```

The GPU needs the CUDA build of ONNX Runtime.

| Option | Default | Meaning |
| --- | --- | --- |
| `--image-size` | from the model | Size a tile is resized to |
| `--model-batch` | 8 | Tiles in one run |
| `--model-iou` | 0.5 | Overlap at which the model drops a duplicate |
| `--threads` | up to 8 | CPU threads |

### Masks

A segmentation model gives every object a mask. Masks that a cut went through are joined again.

```bash
yolo export model=yolo11n-seg.pt format=onnx dynamic=True
./slash predict --model yolo11n-seg.onnx --source photo.jpg
```

![Cars on a motorway, each one covered by a red mask](assets/masks.jpg)

### Rotated boxes

An obb model finds things at any angle, like ships from above. Duplicates are always dropped with NMS, since two joined boxes would not be a box any more.

```bash
yolo export model=yolo11n-obb.pt format=onnx dynamic=True
./slash predict --model yolo11n-obb.onnx --source harbor.jpg
```

---

On a chip with fast and slow cores it helps to stay on the fast ones, for example with `taskset`.

---

## Any other program

`--model-command` runs a program of your choice. With the SAHI bridge that is any model SAHI can load, such as huggingface, torchvision, mmdet, detectron2 or yolov5:

```bash
./slash predict --source photo.jpg \
  --model-command "python bridge/sahi_detect.py huggingface hustvl/yolos-tiny cpu"
```

There is a smaller one that only needs ultralytics:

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
