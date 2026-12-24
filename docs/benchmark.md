# Bloodbath

![Times of SLASH and SAHI, SLASH is faster in every group](assets/bench.svg)

| Task | SLASH | SAHI, ONNX | SAHI, PyTorch |
| --- | --- | --- | --- |
| 1 photo, CPU | 0.21 s | 2.3 s | 3.0 s |
| 16 photos, CPU | 2.1 s | 6.9 s | 17.7 s |
| 1 photo, GPU | 0.74 s | | 3.1 s |
| 16 photos, GPU | 1.4 s | | 3.9 s |

| Task | SLASH | SAHI |
| --- | --- | --- |
| Slice a COCO dataset | 42 ms | 341 ms |
| Score predictions | 22 ms | 1265 ms |

## Where the time goes

Much of the difference is startup, because Python has to load PyTorch and ultralytics first. With the model loaded, one more photo takes 128 ms on the CPU against 309 ms for SAHI with ONNX. On the GPU it is close, 47 ms against 56 ms.

## How it was measured

- yolo11n on 256 pixel tiles of a 1068 by 580 photo, batches of 8
- Whole commands with startup, median of 5 rounds, all programs in turns
- A 20 core ARM machine with an NVIDIA GPU, so expect other numbers on yours
- SLASH uses all 20 cores, SAHI runs with its defaults
- SLASH finds 36 objects in the photo and SAHI 37, because they resize tiles a little differently

## Run it yourself

`bench/bench.py` runs everything and `bench/chart.py` draws the picture.
