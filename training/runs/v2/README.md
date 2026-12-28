# Dog breed classifier · Version 2

## Run a prediction

From this run directory, use Python 3.10 or newer. Install a matched [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your hardware, especially for CUDA. You can also install the default wheels with the following commands.

```sh
python -m pip install -r requirements.txt
python predict.py "/path/to/dog.jpg"
```

The script loads `breed_head.pt` from this folder and downloads about 105 MiB of verified, frozen DINOv2 and EfficientNet-B0 weights on first use. Pass `--cache /path/to/breed_cache` to reuse a notebook cache. For an offline machine, copy a populated cache first. Inference runs locally. Use `--top 5` for a longer shortlist. The classifier always predicts one of 73 known breeds. Low confidence prompts manual review. High confidence cannot establish that a dog belongs to a supported breed.

## Open the reports

- Open `report.html` locally with JavaScript enabled to explore all breeds and their errors.
- Open `label_review.html` to see the conflicting groups and 434 training disagreements. Search by folder, breed or path. This page contains thumbnails and works offline. Changing any label requires independent evidence. A wrong prediction alone does not establish that a label is wrong.
- `pair_audit.csv` records candidate pairs. Thumbnail or aligned matches create links. A pair marked `review` creates no link. `manifest.csv` gives every file’s hash, assigned split, group, decision and final inclusion flag. `label_conflicts.csv` contains all 50 photos set aside due to mixed labels.
- `training_oof.csv` contains all five-fold training predictions. `training_review.csv` lists disagreements, ordered by the difference in logits between the suggested and labeled breeds. Neither file changes the training labels.
- `strategies.csv` compares classifier choices by validation macro F1. `validation.csv` and `learning_curves.csv` cover the initial single-head runs. `metrics.json` includes the paired comparison, confidence intervals and review counts. `predictions.csv` contains the top choices, probabilities, baseline prediction and review flag. `probabilities.npz` contains the ordered classes, labels and all probabilities.
- `confusion.csv` has actual breeds as rows and predictions as columns. The CSV and PNG files include per-breed performance, calibration and examples of errors.

## Results and limits

Averaging three heads at their best epochs (11, 12, 7) gave the highest validation macro F1. The average is saved as one linear layer. The winner uses one view per image. Two views and a regularized discriminant blend were also compared on validation. One temperature was fit per strategy on validation.

| Test metric | Result |
|---|---:|
| Top-1 accuracy | 96.19% |
| Top-3 accuracy | 99.16% |
| Macro F1 | 96.20% |
| Balanced accuracy | 96.20% |

The previous single-head recipe retrained on these same images got 1031 correct. The selected model got 1034 correct. The change of +0.28 percentage points has a paired 95% bootstrap interval of -0.09 to +0.65 points. This is inconclusive. Intervals assume independent photos, hold the model fixed and exclude training variation. This archive has been evaluated previously. Use fresh dogs to measure performance on a genuinely independent sample.

The 90% review threshold flagged 106 of 1075 photos, including 29 of the 41 errors. The remaining 969 photos had 98.76% accuracy. This subset result excludes flagged examples. The headline result counts every retained test image.

## Reproduce the run

Use the companion notebook with the original local `Data.zip` or an extracted folder. For a folder that has already been split by the old file-moving cell, set `SPLIT_MODE = 'folders'`. Default settings reconstruct the original split in memory. The run used CPU bfloat16 and cached frozen features. Hardware and package changes can affect results. See `settings.json`.

Of 10,608 files, 136 exact copies, 1,082 likely repeat photos and 50 images from 20 visually matched groups with conflicting labels were excluded. The retained split has 7,249 training, 1,016 validation and 1,075 test photos. All three splits participated in the visual integrity audit. Only training images fit the heads. Validation determined the strategy and temperature. Test performance was checked after selection. The match rules can miss edited copies or group similar photos incorrectly. They do not establish dog identity.

To regenerate the metrics report from another extracted V2 notebook run, use `python report.py "/path/to/extracted/results"`. The notebook itself generates the photo review page. This folder includes selected source thumbnails and example photos. It omits the training archive and frozen weights.
