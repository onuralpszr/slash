<p align="center"><img src="docs/assets/logo.svg" alt="SLASH, Slicing Aided Small-object Hunting" width="860"></p>

<p align="center">
  <img src="https://img.shields.io/badge/language-Blood-8a0303?style=for-the-badge&labelColor=0d0001" alt="language: Blood">
  <img src="https://img.shields.io/badge/status-experimental-c00010?style=for-the-badge&labelColor=0d0001" alt="status: experimental">
  <img src="https://img.shields.io/badge/license-MIT-ff2020?style=for-the-badge&labelColor=0d0001" alt="license: MIT">
</p>

# 🩸 SLicing Aided Small-object Hunting

Big image, tiny objects. A detector that sees the whole picture at once misses them. SLASH cuts the image into tiles, looks at each one up close and puts the findings back together.

It is a port of [SAHI](https://github.com/obss/sahi) to the [Blood](https://github.com/anomalyco/blood) language.

> [!CAUTION]
> SLASH is experimental. Blood itself is young, so things can change or break at any time. For real work, use SAHI.

<p align="center"><img src="docs/assets/slash.gif" alt="A blade cuts a motorway photo into tiles, cars get dripping red boxes and blood floods the picture" width="100%"></p>

<img src="docs/assets/drip.svg" alt="" width="100%">

## 🔪 First blood

You need [Blood](https://github.com/anomalyco/blood) 0.0.22, a C compiler and ONNX Runtime with its headers.

```bash
git clone https://github.com/onuralpszr/slash
cd slash
blood build --release
./slash predict --model yolo11n.onnx --source photo.jpg --slice-height 256 --slice-width 256
```

Add `--device cuda` for an NVIDIA GPU. Without `--model`, SLASH marks everything blood red in the image.

## 🫀 What it does

- Cuts images into overlapping tiles and merges the results with GREEDYNMM, NMM or NMS
- Runs YOLO models in ONNX form on the CPU or the GPU, for boxes, masks and rotated boxes
- Takes any other program as a model, with bridges for ultralytics and for everything SAHI can load
- Slices, scores and counts COCO datasets and converts them to YOLO
- Draws boxes that drip

## ⚔️ Bloodbath

<p align="center"><img src="docs/assets/bench.svg" alt="Times of SLASH and SAHI, SLASH is faster in every group" width="100%"></p>

How it was measured is on the [benchmark page](https://onuralpszr.github.io/slash/benchmark/).

## 💀 What it does not do

- PyTorch models without the Python bridge
- Video, TIFF, FiftyOne and mask mAP

<img src="docs/assets/drip.svg" alt="" width="100%">

## 🧛 Docs

Read them at **[onuralpszr.github.io/slash](https://onuralpszr.github.io/slash/)**, or on your own machine:

```bash
uvx zensical serve
```

## ⚰️ License

MIT, like SAHI.
