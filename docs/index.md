---
title: Home
---

![SLASH](assets/logo.svg)

# SLicing Aided Small-object Hunting

Big image, tiny objects. A detector that sees the whole picture at once misses them. SLASH cuts the image into tiles, looks at each one up close and puts the findings back together.

It is a port of [SAHI](https://github.com/obss/sahi) to the [Blood](https://github.com/anomalyco/blood) language.

!!! danger "Experimental"

    SLASH is an experiment. Blood itself is young, so things can change or break at any time. For real work, use SAHI.

![Cars on a motorway, each in a dripping red box](assets/demo.jpg)

yolo11n on 256 pixel tiles. The two boxes on the empty road are mistakes of the model.

---

## Where to go

- [First blood](first-blood.md): build it and run it
- [The cut](the-cut.md): how slicing and merging work
- [Models](models.md): YOLO in ONNX form, or any program you like
- [COCO tools](coco.md): slice, convert, score and count datasets
- [Bloodbath](benchmark.md): SLASH against SAHI
