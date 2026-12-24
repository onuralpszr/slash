# First blood

## What you need

- [Blood](https://github.com/anomalyco/blood) 0.0.22
- A C compiler
- ONNX Runtime with its headers, `onnxruntime-devel` on Fedora

The headers are needed to build. The library itself is only loaded when you use a model.

## Build

```bash
git clone https://github.com/onuralpszr/slash
cd slash
blood test
blood build --release
```

This leaves one program, `slash`, in the folder.

## Predict

```bash
./slash predict --model yolo11n.onnx --source photo.jpg --slice-height 256 --slice-width 256
```

`--source` takes an image or a folder. JPEG, PNG and BMP work. The pictures go to `runs/predict/exp/visuals`.

No model at hand? Leave `--model` out and SLASH marks everything blood red in the image.

```bash
./slash predict --source photo.jpg
```

Too much gore? `--classic` draws plain boxes in the colors of SAHI.
