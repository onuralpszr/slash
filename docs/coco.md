# COCO tools

## Slice a dataset

```bash
./slash coco slice --image-dir images --dataset-json-path coco.json --slice-size 512
```

Cuts the images and their annotations into `runs/slice_coco`. An annotation is dropped when less than a tenth of it is left, `--min-area-ratio` changes that.

## Convert to YOLO

```bash
./slash coco yolo --image-dir images --dataset-json-path coco.json --train-split 0.9
```

Writes `train`, `val` and `data.yml`. The same seed gives the same split as SAHI.

## Score predictions

```bash
./slash predict --model yolo11n.onnx --source images --dataset-json-path coco.json
./slash coco evaluate --dataset-json-path coco.json --result-json-path runs/predict/exp/result.json
```

Prints the box mAP and saves it as `eval.json`. Add `--classwise` for each class.

## Count

```bash
./slash coco stats --dataset-json-path coco.json
```

RLE masks are not supported, those annotations use their box.
