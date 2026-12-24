# Commands

| Command | What it does |
| --- | --- |
| `slash predict` | Predict on an image or a folder |
| `slash coco slice` | Cut a COCO dataset |
| `slash coco yolo` | Convert a COCO dataset to YOLO |
| `slash coco evaluate` | Score a result file |
| `slash coco stats` | Count images, annotations and areas |
| `slash version` | Print the logo and the version |

Every command explains its options with `--help`.

## Output of predict

| Option | Meaning |
| --- | --- |
| `--project`, `--name` | Where the run goes, `runs/predict/exp` by default |
| `--novisual` | Draw nothing |
| `--export-crop` | Save every box as an image |
| `--dataset-json-path` | Use the images of a COCO file and write `result.json` |
| `--visual-bbox-thickness` | Thickness of the boxes |
| `--visual-hide-labels`, `--visual-hide-conf` | Leave out labels or scores |
| `--visual-export-format` | `png` or `jpg` |
| `--exclude-classes-by-name`, `--exclude-classes-by-id` | Classes to leave out |

Set `NO_COLOR` if you want the logo without red.
