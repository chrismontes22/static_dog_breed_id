# Dog breed classification with PyTorch

[![Open V2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chrismontes22/static_dog_breed_id/blob/main/training/notebooks/v2.ipynb)

This project combines DINOv2 and EfficientNet-B0 to classify photos into 73 dog breeds. The two pretrained networks produce 3,200 features per image. Three independently trained linear classifiers share those features. Averaging their weights gives a single compact classifier for prediction.

## Predict a breed

Use Python 3.10 or newer. Run these commands from the `training/` directory with a compatible PyTorch and torchvision installation.

```sh
python -m pip install -r runs/v2/requirements.txt
python runs/v2/predict.py "/path/to/dog.jpg" --top 3
```

The first prediction downloads about 105 MiB of pretrained weights and checks their hashes. Future runs reuse the files in `breed_cache/`. The [V2 checkpoint](runs/v2/breed_head.pt) contains the learned classifier, feature centers, class names and calibration settings. Prediction runs locally. The model always chooses among the 73 listed breeds, even for mixed breeds or unrelated pictures.

## Evaluation

[Results and graphics](docs/) · [Before and after](docs/before-and-after.md) · [Original notebook review](docs/original-notebook-review.md) · [Measurement files](docs/measurements/)

### Each run on its own test set

| Run | Test photos | Top-1 accuracy | Top-3 accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Original notebook | — | 94.89% | — | — |
| V1 with exact duplicate filtering | 1,087 | 95.86% | 99.26% | 95.85% |
| V2 with visual duplicate and label checks | 1,075 | 96.19% | 99.16% | 96.20% |

The original notebook recorded validation macro F1 of 94.98%. Dashes indicate unavailable original test results. Filtering changed the evaluation sets, so the differences between versions cannot establish the effect of any one change.

### Comparisons on the same 1,075 photos

The archived website ResNet got 993 right, V1 got 1,032 right, and V2 got 1,034 right. The [paired comparisons](docs/before-and-after.md#paired-changes-in-accuracy) show which predictions changed and how precise each estimate is.

Within V2, the first classifier got 1,031 right and the average got 1,034 right. The paired 95% interval for the change ranged from −0.09 to +0.65 percentage points. The gain remains uncertain.

## Reproduce the experiment

Open the [V2 notebook](notebooks/v2.ipynb) in Jupyter or [launch it in Colab](https://colab.research.google.com/github/chrismontes22/static_dog_breed_id/blob/main/training/notebooks/v2.ipynb) and follow its setup cells. Supply the original `Data.zip` in the working directory or set `DATA_ROOT` to the extracted folder with `train/`, `valid/` and `test/`. For folders already split by the original notebook, select `SPLIT_MODE = 'folders'`. Logging to Weights & Biases is optional and disabled by default.

This training folder excludes the full dataset, its Drive ID, pretrained encoder weights and cached features. Notebook outputs were cleared for sharing. The run folders preserve the results. Visual reports and documents contain selected dataset images. Confirm image usage rights before redistributing the examples.

## Project files

- [V2 results and model instructions](runs/v2/README.md) cover evaluation, calibration, and the label audit. Download the repository and open [report.html](runs/v2/report.html) or the [label review gallery](runs/v2/label_review.html) locally.
- [Five infographics](docs/dog-breed-five-infographics.pdf) cover the results, training process, scores, methods and proposed next steps.
- [Photo review worksheet](docs/dog-breed-review-84.pdf) contains 84 flagged training examples. Disagreement alone does not establish a labeling error.
- [V1 notebook](notebooks/v1.ipynb) and [V1 results](runs/v1/README.md) document the earlier experiment.
- [Original notebook](notebooks/original.ipynb) is a historical reference. Its original split logic moves files. Use a separate copy of the data.
