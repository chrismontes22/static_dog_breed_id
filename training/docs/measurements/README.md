# Measurement files

[Results and graphics](../README.md) · [Full report](../before-and-after.md) · [Download report and tables](https://github.com/chrismontes22/static_dog_breed_id/raw/refs/heads/main/training/docs/downloads/dog-breed-before-and-after.zip)

For a direct comparison, use the rows for the **same 1,075 test photos**. The old Space is the archived ResNet service. The historical EfficientNet-B0 notebook supplied aggregate results only.

## Same-photo comparison

| File | What it contains |
| --- | --- |
| [Test scores](test_scores.csv) | Six evaluations. The first two use 1,095 and 1,087 test photos. The final four share the 1,075 V2 paths. |
| [Paired comparisons](paired_comparisons.csv) | Both right, corrected, newly wrong, both wrong, change in accuracy, 95% interval and exact p-value. |
| [Predictions](same_photos.csv) | One row per photo with the top three choices, probabilities, rank of the true breed, group overlap and local FP32 inference time in seconds. |
| [Breed scores](same_photos_by_breed.csv) | Four sets of 73 rows with counts, precision, recall, F1 and top-3 accuracy. |
| [Calibration bins](same_photos_calibration.csv) | Counts and accuracy by model and confidence band. Bin 9 covers 90% through 100%. |
| [Review thresholds](thresholds.csv) | Coverage, accuracy and the number of errors flagged at each threshold. |
| [Probability matrices](same_photos_probabilities.npz) | Four arrays of shape (1075, 73), plus the file paths, integer labels and ordered breed names. |

### Reproduce the error counts

Run this from the directory containing `same_photos_probabilities.npz`. Each row corresponds to the same photo across all four models. Column `j` belongs to `classes[j]`.

```python
import numpy as np

with np.load("same_photos_probabilities.npz", allow_pickle=False) as data:
    y = data["labels"]
    old = data["old_space"].argmax(axis=1) == y
    new = data["v2_fp32"].argmax(axis=1) == y
    print("Old errors", (~old).sum())      # 82
    print("V2 errors", (~new).sum())       # 41
    print("Corrected", (~old & new).sum()) # 51
    print("New errors", (old & ~new).sum()) # 10
```

The other two matrices, `v1` and `v2`, use cached features from the training runs. The `v2_fp32` matrix comes from the deployed model code run locally in full precision. All V2 first choices match, although some lower-ranked choices and confidence values differ.

## Image inventory and historical runs

| File | What it contains |
| --- | --- |
| [Image inventory](image_inventory.csv) | All 10,608 paths, hashes, dimensions, file sizes, visual groups and filtering decisions. |
| [Breed inventory](breed_inventory.csv) | Original and retained split sizes, exclusions and review counts for each breed. |
| [Original epoch history](original_epochs_percent.csv) | Training and validation accuracy and F1 in percent, plus three batch loss samples per epoch. |
| [Archived website predictions](old_space_reconstructed_test.csv) | First choices on the 1,095 reconstructed test images. The `v2_test` flag identifies the shared subset. |
| [Checkpoint scores](checkpoint_scores.csv) | V1 and V2 results on each split. The `raw` rows use unscaled logits and the `probabilities` rows include temperature scaling. |

- **Paths** refer to the source archive. In the image inventory, `source` is the folder of origin and `split` is the assigned partition. The `v1_keep` and `keep` flags indicate V1 and V2 inclusion respectively.
- **Units** are proportions for rates and probabilities, except the original epoch history uses percentages. Multiply accuracy changes and their bounds by 100 for percentage points.
- **Run exports** live in [V1](../../runs/v1/) and [V2](../../runs/v2/). The ZIP includes their CSV and JSON tables for offline use. V1’s own test set has 1,087 photos. The shared comparison uses the 1,075 retained by V2.
