# Dog breed classifier

## Included run

This classifier uses DINOv2 ViT-S/14 and EfficientNet-B0 together. Only the classification head was trained. The encoders stayed frozen. Validation macro F1 selected epoch 4. A single validation-fitted temperature calibrates probabilities.

| Test metric | Value |
| --- | ---: |
| Top-1 accuracy | 95.86% |
| Top-3 accuracy | 99.26% |
| Macro F1 | 95.85% |
| Balanced accuracy | 95.88% |

The original archive contained 10,608 images across 73 dog breeds. We reconstructed the old notebook’s first-run split without moving files. SHA-256 grouping found 72 groups that crossed partitions. Removing 136 additional copies within and across partitions left 8,304 training, 1,081 validation and 1,087 test images. The old notebook reported 94.89% test accuracy with overlapping splits. Differences from that number cannot be attributed solely to the new model.

## Predict a breed

Open a terminal in this run directory. Use Python 3.10 or newer. Install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) first if needed, especially for CUDA. The following commands also work for a fresh environment with compatible wheels.

```sh
python -m pip install -r requirements.txt
python predict.py "/path/to/dog.jpg"
```

The script reads `breed_head.pt` beside it. Its first run downloads about 105 MiB of public encoder weights to `breed_cache`, verifies their hashes and reuses them. You can supply an existing notebook cache with `--cache /path/to/breed_cache`. For an offline machine, copy the populated cache first. Image data stays local. Use `--top 5` to print five choices. All probabilities are conditional on these 73 labels. The classifier has no unknown-breed or non-dog class.

## Review results

- Open `report.html` in a local browser with JavaScript enabled. It works offline. Select a breed to inspect false negatives and false positives.
- The numbered PNGs show data distribution, learning curves, test metrics, calibration, common confusions, error examples and per-breed performance.
- `metrics.json` contains headline scores and intervals based on 2,000 stratified bootstrap replicates of test images. Intervals assume independent images and exclude retraining uncertainty. Similar photos of one dog could still appear in different splits.
- `predictions.csv` contains paths relative to the original data folder and the top three probabilities for each test photo. `probabilities.npz` holds all probabilities, true label indices and ordered classes.
- `confusion.csv` uses actual breeds as rows and predictions as columns. `per_breed.csv` and `confused_pairs.csv` give exact scores and error counts.
- `manifest.csv` includes all original files, their hashes and their inclusion flags. `counts.csv` summarizes retained images.
- The source archive and frozen encoder weights are omitted. The error gallery contains selected photographs from the source data.

## Retrain

Run the companion Jupyter notebook from the top. It can download the verified original archive, read an existing `Data.zip` or use an extracted folder. Choose `SPLIT_MODE = 'folders'` if you already ran the old cell that moved images. With the untouched archive, use the notebook defaults.

For this run, the notebook reused cached features extracted locally with its frozen encoders. The settings and package versions are in `settings.json`. The full run used CPU bfloat16 feature extraction. Device and package changes may shift predictions slightly. The test partition was used for final scoring only.

To regenerate the standalone HTML after training again, extract the new results ZIP and run the following from this folder.

```sh
python report.py "/path/to/extracted/results"
```
