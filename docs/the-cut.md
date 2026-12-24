# The cut

![A blade cuts a motorway photo into tiles and finds the cars in each one](assets/slash.gif)

**1. Slice.** The image is cut into overlapping tiles. A tile that would hang over the border is pushed back inside.

**2. Hunt.** Each tile goes to the model. The whole image goes too, for the big objects no tile can hold.

**3. Return.** Boxes and masks move from their tile back to their place in the image.

**4. Clot.** An object on a cut is found twice, so matching pieces are merged.

![Two tiles each find a part of a car and the parts become one box](assets/clot.svg)

**5. Stain.** The result is drawn in ten shades of red, and every box drips.

---

## Tiles

| Option | Default | Meaning |
| --- | --- | --- |
| `--slice-height`, `--slice-width` | 512 | Size of a tile |
| `--overlap-height-ratio`, `--overlap-width-ratio` | 0.2 | How much neighbours share |
| `--no-standard-prediction` | off | Skip the whole image |
| `--no-sliced-prediction` | off | Only use the whole image |

## Merging

| Option | Default | Choices |
| --- | --- | --- |
| `--postprocess-type` | GREEDYNMM | GREEDYNMM, NMM, NMS |
| `--postprocess-match-metric` | IOS | IOS, IOU |
| `--postprocess-match-threshold` | 0.5 | 0 to 1 |
| `--postprocess-class-agnostic` | off | Match across classes |

NMS keeps the best box of a group and drops the rest. NMM and GREEDYNMM join them into one.

Below a confidence of 0.1 SLASH uses NMS with IOU, because merging that many weak boxes makes them grow too large. `--force-postprocess-type` turns this off.
