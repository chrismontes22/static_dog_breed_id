# Dog breed classification before and after

[Results and graphics](README.md) · [Measurement files](measurements/) · [Download report and tables (ZIP, 3.1 MB)](https://github.com/chrismontes22/static_dog_breed_id/raw/refs/heads/main/training/docs/downloads/dog-breed-before-and-after.zip)

**73 breeds · 10,608 source images · 1,075 photos scored by both website models**

On the same 1,075 photos, the previous website classifier made **82 mistakes** and V2 made **41**. Top‑1 accuracy rose from **92.37% to 96.19%**, a gain of **3.81 percentage points** from the unrounded counts. V2 fixed 51 misses and lost 10 previously correct calls. Its top three choices included the folder label for 1,066 photos.

The original PyTorch notebook is a separate baseline. Its saved output records **94.89% test accuracy** for EfficientNet‑B0. The model previously hosted on Hugging Face was a ResNet. Only the archived website model and newer models have photo‑level predictions available for a paired comparison.

**Sections**  [Scores](#scores-on-the-same-photos) · [Image audit](#image-inventory-and-filtering) · [Training](#training-and-model-selection) · [Confidence](#confidence-and-review) · [Errors](#where-the-models-disagree) · [All 73 breeds](#breed-tables) · [Sources](#sources-and-reproducibility)

## What each number represents

| Evidence | Model and data | Result |
| --- | --- | --- |
| Original notebook | EfficientNet‑B0, partially fine-tuned. Saved run output, seven epochs. | 94.89% test accuracy, 94.98% **validation** macro F1 |
| Old Space | Archived ResNet ONNX model, rerun locally with its previous image processing. | 92.33% on 1,095 reconstructed test photos, 92.37% on the 1,075 shared photos |
| V1 | Frozen DINOv2 and EfficientNet‑B0, one classifier, exact repeats removed. | 95.86% on its 1,087 photos, 96.00% on the 1,075 shared photos |
| V2 saved | Same two encoders, visual filtering, three fitted classifiers averaged into one. | 96.19% on 1,075 photos, 96.20% test macro F1 |
| V2 FP32 | Local replay of the deployed classifier code in full precision, one original image at a time. | All 1,075 first choices matched V2 saved. |

**Scope.** This is a retrospective comparison on a reused, closed set of breeds. The archive has informed development, the old Space’s training membership is unknown, and some photos may depict the same dog. Results measure agreement with the dataset labels. They do not estimate performance on new owners’ photos, mixed breeds, unsupported breeds or non-dog images. All original scores below are transcribed. All replay scores were computed locally with existing weights, without retraining.

## Scores on the same photos

Each column uses the same ordered paths and the same 73 labels. FP32 means 32-bit floating-point inference. The two website columns use the archived and current backend pipelines on the original files, before browser JPEG conversion and API rounding. The saved V2 column uses cached features from the training run.

| Metric | Old Space | V1 | V2 saved | V2 FP32 |
| --- | ---: | ---: | ---: | ---: |
| Correct first choices | 993 | 1,032 | 1,034 | 1,034 |
| Wrong first choices | 82 | 43 | 41 | 41 |
| Top‑1 accuracy | 92.37% | 96.00% | 96.19% | 96.19% |
| Top‑2 accuracy | 97.58% | 98.98% | 98.79% | 98.79% |
| Top‑3 accuracy | 98.51% | 99.26% | 99.16% | 99.16% |
| Top‑5 accuracy | 99.07% | 99.72% | 99.63% | 99.63% |
| Top‑10 accuracy | 99.63% | 99.81% | 99.81% | 99.81% |
| Macro precision | 93.11% | 96.34% | 96.46% | 96.46% |
| Macro recall / balanced accuracy | 92.42% | 96.03% | 96.20% | 96.20% |
| Macro F1 | 92.33% | 96.00% | 96.20% | 96.20% |
| Weighted precision | 93.12% | 96.33% | 96.45% | 96.45% |
| Weighted F1 | 92.32% | 95.98% | 96.19% | 96.19% |
| Cohen’s κ | 0.92266 | 0.95944 | 0.96133 | 0.96133 |
| Multiclass Matthews correlation | 0.92278 | 0.95950 | 0.96137 | 0.96137 |
| Mean reciprocal rank | 0.95519 | 0.97719 | 0.97764 | 0.97772 |
| Mean rank of the true label ↓ | 1.19442 | 1.08651 | 1.08279 | 1.08000 |
| Log loss ↓ | 0.33816 | 0.14688 | 0.14452 | 0.14465 |
| Multiclass Brier score ↓ | 0.13927 | 0.06388 | 0.06115 | 0.06125 |
| Expected calibration error ↓ | 10.40% | 1.22% | 0.84% | 0.83% |
| Mean confidence | 81.97% | 96.51% | 96.28% | 96.28% |
| Mean confidence when right | 84.46% | 97.35% | 97.16% | 97.16% |
| Mean confidence when wrong | 51.93% | 76.27% | 74.00% | 74.15% |
| Mean probability on true label | 79.44% | 94.13% | 94.05% | 94.05% |

An arrow pointing down marks a score where smaller is better. V2 halved top‑1 errors relative to the old Space. Compared with V1 on this same set, V2 got two more first choices right but placed the correct breed in its top three **one fewer time**. The largest gain came between the archived website pipeline and the first combined-feature model.

### Paired changes in accuracy

| Comparison | Both right | Fixed | Lost | Both wrong | Change, pp | 95% interval, pp | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Space to V2 FP32 | 983 | 51 | 10 | 31 | +3.81 | +2.42 to +5.12 | 9.62e-08 |
| V1 to V2 saved | 1022 | 12 | 10 | 31 | +0.19 | -0.65 to +1.02 | 0.832 |
| V2 single to V2 saved | 1030 | 4 | 1 | 40 | +0.28 | -0.09 to +0.65 | 0.375 |

“Fixed” means the later model alone was correct. “Lost” means the earlier model alone was correct. One image changes top‑1 by 0.093 percentage points (pp). The old Space comparison shows a clear difference on this set. Both smaller differences include zero in their intervals. V1 and the V2 single classifier used different training sets.

The intervals resample paired images within each breed 2,000 times, preserving the breed counts, with NumPy seed 42 and percentile endpoints. The p-values use two-sided exact McNemar tests on the discordant pairs. These describe fixed models and assume independent photos. They exclude training variation, repeated model selection, residual duplication and uncertainty in the labels.

### How far down the list was the correct breed?

| True breed rank | Old Space | V1 | V2 saved | V2 FP32 |
| --- | ---: | ---: | ---: | ---: |
| First | 993 | 1,032 | 1,034 | 1,034 |
| Second | 56 | 32 | 28 | 28 |
| Third | 10 | 3 | 4 | 4 |
| Fourth or fifth | 6 | 5 | 5 | 5 |
| Sixth to tenth | 6 | 1 | 2 | 2 |
| Below tenth | 4 | 2 | 2 | 2 |

Among the 41 V2 top‑1 misses, **32 of 41 (78.05%)** had the right breed in second or third place. Nine fell outside the three results displayed by the site.

### Original and saved run results

| Evaluation | Photos | Right | Wrong | Top‑1 | Top‑3 | Macro F1 | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original notebook | 1,095† | 1,039† | 56† | 94.89% | — | — | — | — |
| Old Space on reconstructed split | 1,095 | 1,011 | 84 | 92.33% | 98.54% | 92.27% | 0.3395 | 10.26% |
| V1 on V1 split | 1,087 | 1,042 | 45 | 95.86% | 99.26% | 95.85% | 0.1552 | 1.38% |
| V2 on V2 split | 1,075 | 1,034 | 41 | 96.19% | 99.16% | 96.20% | 0.1445 | 0.84% |

† The original notebook saved the test percentage only. Applying its split once to the source archive produces 1,095 test images. At that size, 1,039 correct is the only integer count that rounds to 94.89%. Those counts are inferred. The other counts come from predictions. A dash means no original test output was available for that metric.

The **+1.30 pp** gap between 94.89% and 96.19% is descriptive. The test sets differ, and the original EfficientNet checkpoint and prediction list were unavailable. The original test macro F1, test top‑3 score and per-breed scores cannot be recovered from accuracy alone.

| Saved evaluation | 95% interval for top‑1 | 95% interval for top‑3 | 95% interval for macro F1 |
| --- | ---: | ---: | ---: |
| V1, 1,087 photos | 94.66% to 96.87% | 98.80% to 99.72% | 94.64% to 96.88% |
| V2, 1,075 photos | 94.98% to 97.21% | 98.60% to 99.63% | 94.96% to 97.24% |

Of the 12 V1 test photos excluded from V2, 10 were classified correctly and two incorrectly. Removing those 12 changes V1 from 1,042/1,087 (95.86%) to 1,032/1,075 (96.00%) without changing any weights. V2 then adds two correct calls.

## Image inventory and filtering

All 10,608 extracted files matched the source ZIP and their manifest SHA‑256 digests. All decoded as JPEG. All 73 breed folders were represented in every split at every stage. The original assignment was reconstructed from sorted filenames in memory. All splits were included in the file and visual checks. Only retained training photos were used to fit the new classifier weights. Validation determined the selected models and temperatures.

| Stage | Training | Validation | Test | Total | Share of source |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive folders | 9,148 | 730 | 730 | 10,608 | 100.00% |
| Original assignment, reconstructed | 8,418 | 1,095 | 1,095 | 10,608 | 100.00% |
| V1 after exact matching | 8,304 | 1,081 | 1,087 | 10,472 | 98.72% |
| V2 after visual checks | 7,249 | 1,016 | 1,075 | 9,340 | 88.05% |

The archive contained ten validation and ten test photos per breed. For each breed, the first five sorted training files joined test and the next five joined validation. That assigned 365 more files to each held-out split. Of the 1,075 V2 test photos, 713 came from the archive’s test folder and 362 from its train folder. Those 362 were held out before fitting.

| Excluded at each step | Training | Validation | Test | Total | Share of source |
| --- | ---: | ---: | ---: | ---: | ---: |
| Byte-identical copies | 114 | 14 | 8 | 136 | 1.28% |
| Likely visual copies | 1,009 | 64 | 9 | 1,082 | 10.20% |
| Mixed-label groups | 46 | 1 | 3 | 50 | 0.47% |
| All exclusions | 1,169 | 79 | 20 | 1,268 | 11.95% |

The three exclusion categories are mutually exclusive. **1,268 files were set aside**. Filtering retained 86.11% of the reconstructed training split, 92.79% of validation and 98.17% of test. Each pass preferred the test representative, then validation, then training. Mixed-label groups contributed no representative. No folder label was changed.

### File characteristics

| Files | Count | Bytes | Median bytes | 224 × 224 | Share | Landscape | Portrait | Square |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All files | 10,608 | 485,170,582 | 24,743 | 8,467 | 79.82% | 1,491 | 413 | 8,704 |
| V2 train | 7,249 | 333,209,285 | 24,682 | 5,840 | 80.56% | 961 | 295 | 5,993 |
| V2 validation | 1,016 | 34,629,506 | 24,680 | 901 | 88.68% | 85 | 17 | 914 |
| V2 test | 1,075 | 42,486,661 | 23,818 | 941 | 87.53% | 90 | 31 | 954 |
| All V2 | 9,340 | 410,325,452 | 24,591 | 7,682 | 82.25% | 1,136 | 343 | 7,861 |

The compressed ZIP measured 479,894,903 bytes. Of 10,608 decoded photos, 10,607 were RGB and one was grayscale. Width ranged from 168 to 8,256 pixels, height from 143 to 8,192, and file size from 2,616 to 8,408,163 bytes. The median image measured 224 × 224. All source images had normal or unspecified EXIF orientation.

Resolution varies by breed. **49 breeds** used only 224 × 224 files, 6 used none, and 18 had both. A difference between resolution groups can also reflect differences in breed mix or image origin.

### Class balance

| Stage | Split | Min | Mean | Median | Max | SD | Max / min | Gini |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | train | 81 | 125.32 | 120 | 198 | 25.60 | 2.44× | 0.1146 |
| Source | valid | 10 | 10.00 | 10 | 10 | 0.00 | 1.00× | 0.0000 |
| Source | test | 10 | 10.00 | 10 | 10 | 0.00 | 1.00× | 0.0000 |
| Original | train | 71 | 115.32 | 110 | 188 | 25.60 | 2.65× | 0.1245 |
| Original | valid | 15 | 15.00 | 15 | 15 | 0.00 | 1.00× | 0.0000 |
| Original | test | 15 | 15.00 | 15 | 15 | 0.00 | 1.00× | 0.0000 |
| V1 | train | 69 | 113.75 | 107 | 186 | 25.05 | 2.70× | 0.1231 |
| V1 | valid | 12 | 14.81 | 15 | 15 | 0.51 | 1.25× | 0.0114 |
| V1 | test | 13 | 14.89 | 15 | 15 | 0.39 | 1.15× | 0.0069 |
| V2 | train | 52 | 99.30 | 97 | 176 | 22.69 | 3.38× | 0.1272 |
| V2 | valid | 10 | 13.92 | 14 | 15 | 1.13 | 1.50× | 0.0428 |
| V2 | test | 13 | 14.73 | 15 | 15 | 0.53 | 1.15× | 0.0148 |

SD is the population standard deviation across the 73 breed counts. Gini is zero when every breed has the same count. V2 training ranges from **52 Vizsla** to **176 Shih Tzu** images. Test support is 13–15 per breed, so one additional error changes a breed’s recall by 6.67–7.69 pp.

### Overlap across splits

A group can contain several files and span all three splits. A test file counts once in a given column even when it has several matching training files. The last three columns count affected files. Multiple matching pairs can involve one file.

| Grouping and population | Groups | Multi-file groups | Cross-split groups | Valid with train match | Test with train match | Test with valid match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identical bytes on original assignment | 10,472 | 127 | 72 | 37 | 30 | 10 |
| Visual groups after exact filtering | 9,360 | 854 | 348 | 178 | 189 | 35 |
| Exact and visual groups on original assignment | 9,360 | 951 | 410 | 218 | 218 | 45 |
| Groups among V2 retained photos | 9,340 | 0 | 0 | 0 | 0 | 0 |

Of 1,095 reconstructed test files, **30 (2.74%)** had an exact training copy. Counting visual matches as well gives **218 (19.91%)**, including those 30. Another 218 validation files had an exact or visual training match. The effect of this overlap on the original model’s accuracy is unknown.

The exact pass identified 119 pairs, seven triplets and one four-file set of identical bytes. The visual pass used 10,472 exact representatives. It checked thumbnail correlations, reflected images and nearest neighbors in DINOv2 features. It then accepted close thumbnail matches or verified overlapping details using SIFT features and geometric alignment.

| Visual pair result | Pairs | Cross-split | Different labels | Mirrored flag |
| --- | ---: | ---: | ---: | ---: |
| Thumbnail | 382 | 102 | 2 | 1 |
| Geometric alignment | 1,045 | 409 | 31 | 65 |
| Review only | 1,619 | 559 | 56 | 18 |
| Total candidates | 3,046 | 1,070 | 89 | 84 |

The 1,427 accepted pairs formed links in an undirected graph. All files connected by a chain of accepted links belong to one group. Review-only pairs added no links. There were 9,360 groups including singletons. The 20 groups with conflicting labels contained 50 distinct files after exact matching. Visual matching can miss edits or join similar pictures incorrectly. A group does not establish the identity of a dog.

<details>
<summary>Matching rules and all 20 mixed-label groups</summary>

The thumbnail screen used 16 × 16 grayscale correlation ≥ 0.92 followed by 64 × 64 correlation ≥ 0.85, testing both orientations. The feature screen considered four nearest neighbors with cosine similarity ≥ 0.93. Direct acceptance required 64 × 64 correlation ≥ 0.985, or ≥ 0.93 with cosine ≥ 0.98. Other accepted pairs required affine alignment, at least eight inliers with an inlier share ≥ 55%, spatial coverage and scale checks, at least 25% overlap and aligned correlation ≥ 0.80.

| Group ID | Folder labels and file counts | Train | Valid | Test | Files |
| --- | --- | ---: | ---: | ---: | ---: |
| 273 | Akita (2), Shiba Inu (2) | 4 | 0 | 0 | 4 |
| 492 | American Hairless Terrier (1), Xoloitzcuintli (1) | 2 | 0 | 0 | 2 |
| 614 | American Water Spaniel (3), Irish Water Spaniel (1) | 4 | 0 | 0 | 4 |
| 622 | American Water Spaniel (2), Irish Water Spaniel (1) | 3 | 0 | 0 | 3 |
| 641 | American Water Spaniel (1), Irish Water Spaniel (1) | 2 | 0 | 0 | 2 |
| 648 | Irish Water Spaniel (2), American Water Spaniel (1) | 3 | 0 | 0 | 3 |
| 665 | American Water Spaniel (1), Irish Water Spaniel (1) | 2 | 0 | 0 | 2 |
| 1888 | Border Collie (1), Collie (1) | 1 | 0 | 1 | 2 |
| 1929 | Border Collie (1), Collie (1) | 2 | 0 | 0 | 2 |
| 2355 | Bulldog (1), French Bulldog (1) | 2 | 0 | 0 | 2 |
| 2654 | Cairn Terrier (2), Scottish Terrier (1) | 3 | 0 | 0 | 3 |
| 2791 | Cavalier King Charles Spaniel (1), Japanese Chin (1) | 2 | 0 | 0 | 2 |
| 2820 | Cavalier King Charles Spaniel (1), Japanese Chin (1) | 2 | 0 | 0 | 2 |
| 3476 | Cockapoo (1), Labradoodle (1) | 2 | 0 | 0 | 2 |
| 4137 | French Bulldog (1), Pug (1) | 1 | 1 | 0 | 2 |
| 4480 | Golden Retriever (1), Labrador Retriever (1) | 2 | 0 | 0 | 2 |
| 5639 | Lhasa Apso (1), Shih Tzu (1) | 2 | 0 | 0 | 2 |
| 6830 | Vizsla (3), Rhodesian Ridgeback (2) | 5 | 0 | 0 | 5 |
| 6832 | Rhodesian Ridgeback (1), Vizsla (1) | 2 | 0 | 0 | 2 |
| 8827 | American Water Spaniel (1), Irish Water Spaniel (1) | 0 | 0 | 2 | 2 |

</details>

### Checks on subsets of the same test photos

| Subset | Photos | Old Space | V1 | V2 saved |
| --- | ---: | ---: | ---: | ---: |
| All shared test photos | 1,075 | 993 / 1,075 (92.37%) | 1,032 / 1,075 (96.00%) | 1,034 / 1,075 (96.19%) |
| No group in original train or validation | 843 | 773 / 843 (91.70%) | 801 / 843 (95.02%) | 807 / 843 (95.73%) |
| Group in original train or validation | 232 | 220 / 232 (94.83%) | 231 / 232 (99.57%) | 227 / 232 (97.84%) |
| Group in original train | 209 | 199 / 209 (95.22%) | 208 / 209 (99.52%) | 204 / 209 (97.61%) |
| From archive test folder | 713 | 662 / 713 (92.85%) | 688 / 713 (96.49%) | 691 / 713 (96.91%) |
| From archive train folder | 362 | 331 / 362 (91.44%) | 344 / 362 (95.03%) | 343 / 362 (94.75%) |
| 224 × 224 source | 941 | 879 / 941 (93.41%) | 904 / 941 (96.07%) | 907 / 941 (96.39%) |
| Other dimensions | 134 | 114 / 134 (85.07%) | 128 / 134 (95.52%) | 127 / 134 (94.78%) |

On the 843 photos with no detected match in the reconstructed original training or validation data, V2 got **34 more** right than the old Space (+4.03 pp, paired 95% interval +2.49 to +5.46 pp). This check reduces one overlap concern. It cannot establish how the older ResNet was trained. These subsets overlap and should not be added together.

## Training and model selection

| Setting | Original notebook | V1 | V2 |
| --- | --- | --- | --- |
| Encoder | EfficientNet‑B0, ImageNet‑1K | Frozen B0 + DINOv2 ViT‑S/14 | Same as V1 |
| Learned layers | B0 features from index 6 and linear layer | One linear layer | Three fits, one averaged linear layer |
| Input to classifier | 1,280 values | 3,200 values | 3,200 values |
| Trainable parameters per combined fit | 3,249,253 | 233,673 | 233,673 |
| Training photos | 8,418 reconstructed | 8,304 | 7,249 |
| Training batch | 16 images | 256 vectors | 256 vectors |
| Image batch size | 16 | 24 | 24 |
| Optimizer | AdamW | AdamW | AdamW |
| Starting or target learning rate | 0.00113751 head, 0.000113751 backbone | 0.003 peak | 0.003 peak |
| Weight decay | 0.01 | 0.05 | 0.05 |
| Label smoothing | 0.10 | 0.02 | 0.02 |
| Classifier dropout | 0.20, B0 default | 0.15 | 0.15 |
| Schedule | Cosine across 7 epochs | 8% warm-up then cosine | 8% warm-up then cosine |
| Training limit | 7 epochs | 24 epochs, patience 6 | 24 epochs, patience 6 |
| Seed(s) for final fit | 42 | 42 | 42, 43, 44 |
| Selected epoch(s) | 7 | 4 | 11, 12, 7 |
| Compute | CUDA, automatic mixed precision | CPU, bfloat16 encoders | CPU, bfloat16 encoders |
| Optuna trials in these runs | 0 | 0 | 0 |
| Weights & Biases | Enabled | Disabled | Disabled |

Each new combined fit optimized **92.81% fewer parameters** than the original notebook. The two pretrained encoders still run for each new photograph. B0 contributes 1,280 pooled values and DINOv2 contributes 1,920 values from four class tokens and the last layer’s mean patch vector. Training-set means center each branch. Each centered branch is normalized to equal length before concatenation.

The original training pipeline used 256 × 256 resizing, a random crop to 224, RandAugment, horizontal flips and random erasing. Its evaluation pipeline resized to 256 × 256 and center cropped to 224. V1 and V2 used deterministic processing, the official B0 weights transform and a short-edge bicubic resize with a 224 × 224 center crop for DINOv2. They regularized the classifier using dropout, label smoothing and gradient clipping at 1.0. The archived Space used direct bilinear resizing to 224 × 224. All pipelines applied ImageNet normalization.

### Original seven-epoch history

| Epoch | Train accuracy | Train macro F1 | Valid accuracy | Valid macro F1 | Accuracy gap, pp | Loss at batch 0 | 250 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 89.31% | 89.89% | 91.32% | 91.05% | -2.01 | 4.37 | 2.08 | 1.72 |
| 2 | 93.00% | 93.41% | 91.87% | 91.76% | +1.13 | 1.16 | 1.22 | 2.13 |
| 3 | 95.49% | 95.34% | 93.61% | 93.50% | +1.88 | 1.25 | 1.02 | 1.28 |
| 4 | 96.26% | 96.47% | 94.52% | 94.43% | +1.74 | 1.04 | 1.13 | 1.09 |
| 5 | 97.08% | 97.16% | 94.06% | 93.98% | +3.02 | 1.05 | 1.21 | 1.26 |
| 6 | 97.36% | 97.63% | 95.07% | 94.96% | +2.29 | 1.03 | 1.04 | 1.27 |
| 7 | 97.68% | 97.70% | 95.07% | 94.98% | +2.61 | 1.01 | 0.93 | 1.12 |

The training columns use augmented inputs. Each displayed loss is a single logged batch from the 527 batches per epoch. From epoch 1 to 7, validation accuracy increased by 3.75 pp and validation macro F1 by 3.93 pp. Epochs 6 and 7 tied on displayed validation accuracy. Epoch 7 had the highest validation macro F1 and yielded the reported test score.

The final W&B summary stored in the notebook for `astral-wave-13` lists validation accuracy 0.95068, validation macro F1 0.94980, training minus validation accuracy 0.02615, last training batch loss 2.01951, and displayed learning rates 0.00006 for the head and 0.00001 for the backbone. These values are from the saved output. No remote W&B data was used.

### Which feature combination worked best?

| Run | Features | Epochs run | Best epoch | Train acc. | Train F1 | Valid acc. | Valid F1 | Valid log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | B0 | 13 | 7 | 98.30% | 98.43% | 96.30% | 96.23% | 0.17408 |
| V1 | DINOv2 | 24 | 24 | 99.49% | 99.54% | 96.30% | 96.26% | 0.18225 |
| V1 | Combined | 10 | 4 | 98.01% | 98.16% | 96.76% | 96.72% | 0.16305 |
| V2 | B0 | 14 | 8 | 98.80% | 98.93% | 95.67% | 95.48% | 0.18612 |
| V2 | DINOv2 | 15 | 9 | 98.91% | 99.08% | 95.08% | 94.79% | 0.21427 |
| V2 | Combined | 17 | 11 | 99.89% | 99.91% | 96.16% | 96.00% | 0.17156 |

All F1 scores here are macro averages. The first pass ranked the candidates by validation macro F1 and used lower log loss for ties. Losses in this table precede calibration. In V2 the combined classifier gained 0.52 pp over B0 alone and 1.21 pp over DINOv2 alone on validation macro F1. V1 and V2 have different validation populations.

### Six V2 validation strategies

| Method | Views | Valid accuracy | Valid macro F1 | Calibrated log loss | Temperature | Selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single head | One | 96.161% | 96.001% | 0.13666 | 0.68954 | — |
| Single head | Two | 95.768% | 95.581% | 0.13570 | 0.68939 | — |
| Seed average | One | 96.161% | 96.015% | 0.13313 | 0.68281 | Yes |
| Seed average | Two | 96.161% | 96.004% | 0.13241 | 0.68281 | — |
| Average + LDA | One | 95.866% | 95.691% | 0.13455 | 0.75363 | — |
| Average + LDA | Two | 95.669% | 95.469% | 0.13395 | 0.75333 | — |

Two views average logits from the original image and its horizontal reflection. LDA adds a regularized linear discriminant. The one-view seed average ranked first on validation macro F1, narrowly ahead of the two-view version. Averaging the three linear weight matrices and biases produces the same logits as averaging three outputs on identical features. The saved model therefore needs one final matrix multiplication.

### Final checkpoint measurements

| Run | Split | Photos | Right | Top‑1 | Top‑3 | Precision | Recall | F1 | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | train | 8,304 | 8,139 | 98.01% | 99.92% | 98.20% | 98.17% | 98.16% | 0.06887 |
| V1 | valid | 1,081 | 1,046 | 96.76% | 99.72% | 97.07% | 96.78% | 96.72% | 0.11269 |
| V1 | test | 1,087 | 1,042 | 95.86% | 99.26% | 96.20% | 95.88% | 95.85% | 0.15518 |
| V2 | train | 7,249 | 7,234 | 99.79% | 100.00% | 99.82% | 99.84% | 99.83% | 0.01853 |
| V2 | valid | 1,016 | 977 | 96.16% | 99.61% | 96.48% | 96.06% | 96.02% | 0.13313 |
| V2 | test | 1,075 | 1,034 | 96.19% | 99.16% | 96.46% | 96.20% | 96.20% | 0.14452 |

Reapplying each saved head to its cached features reproduced every saved test probability exactly. The precision, recall and F1 columns use macro averages. Log loss includes the fitted temperature. V2 training accuracy exceeded validation accuracy by 3.63 pp and test accuracy by 3.61 pp. Validation contributed to model selection and calibration.

| V2 head on same test | Correct | Top‑1 | Top‑3 | Macro F1 | Macro precision | Macro recall | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 42 alone | 1,031 | 95.91% | 99.16% | 95.93% | 96.19% | 95.92% | 0.14598 | 0.66% |
| Seeds 42–44 averaged | 1,034 | 96.19% | 99.16% | 96.20% | 96.46% | 96.20% | 0.14452 | 0.84% |

Averaging increased top‑1 by three correct calls. Top‑3 stayed the same in aggregate. The single head had slightly lower calibration error and the average had slightly lower log loss. The single-head figures use the archived seed comparison and the baseline predictions in the V2 export.

<details>
<summary>All logged V1 and V2 learning curves for the first-pass candidates</summary>

The rate is the scheduler value logged at the end of each epoch. Loss is mean cross-entropy on the full split before temperature scaling. The best row of each candidate is marked ★. The two additional seed fits have selected epochs but no exported per-epoch histories.

#### V1 · 47 logged epochs across three feature sets

| Features | Epoch | Rate | Train loss | Train acc. | Train F1 | Valid loss | Valid acc. | Valid F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 1 | 0.0016190 | 1.59390 | 87.24% | 87.15% | 1.55049 | 89.73% | 89.04% |
| B0 | 2 | 0.0029999 | 0.34147 | 93.30% | 93.63% | 0.29067 | 94.82% | 94.76% |
| B0 | 3 | 0.0029829 | 0.22995 | 95.26% | 95.49% | 0.21595 | 95.10% | 94.99% |
| B0 | 4 | 0.0029375 | 0.18582 | 96.53% | 96.73% | 0.19574 | 95.84% | 95.78% |
| B0 | 5 | 0.0028645 | 0.15988 | 97.28% | 97.47% | 0.18338 | 95.65% | 95.62% |
| B0 | 6 | 0.0027656 | 0.13850 | 97.93% | 98.08% | 0.17517 | 96.21% | 96.15% |
| B0 | 7 ★ | 0.0026426 | 0.12347 | 98.30% | 98.43% | 0.17408 | 96.30% | 96.23% |
| B0 | 8 | 0.0024980 | 0.11249 | 98.59% | 98.71% | 0.17183 | 95.84% | 95.76% |
| B0 | 9 | 0.0023348 | 0.10447 | 98.82% | 98.94% | 0.16754 | 96.02% | 95.93% |
| B0 | 10 | 0.0021563 | 0.09655 | 99.05% | 99.13% | 0.16914 | 95.93% | 95.83% |
| B0 | 11 | 0.0019660 | 0.09112 | 99.19% | 99.25% | 0.16730 | 95.84% | 95.76% |
| B0 | 12 | 0.0017678 | 0.08665 | 99.30% | 99.33% | 0.16645 | 95.74% | 95.66% |
| B0 | 13 | 0.0015658 | 0.08344 | 99.34% | 99.36% | 0.16418 | 95.84% | 95.75% |
| DINOv2 | 1 | 0.0016190 | 1.81193 | 85.28% | 85.07% | 1.79893 | 84.00% | 82.97% |
| DINOv2 | 2 | 0.0029999 | 0.43412 | 92.87% | 93.22% | 0.42346 | 93.43% | 93.25% |
| DINOv2 | 3 | 0.0029829 | 0.26821 | 95.45% | 95.71% | 0.27956 | 94.73% | 94.57% |
| DINOv2 | 4 | 0.0029375 | 0.21059 | 96.84% | 97.03% | 0.23877 | 95.37% | 95.32% |
| DINOv2 | 5 | 0.0028645 | 0.17771 | 97.46% | 97.65% | 0.22168 | 95.65% | 95.55% |
| DINOv2 | 6 | 0.0027656 | 0.15401 | 98.05% | 98.19% | 0.20555 | 95.47% | 95.38% |
| DINOv2 | 7 | 0.0026426 | 0.13830 | 98.35% | 98.49% | 0.20196 | 95.93% | 95.84% |
| DINOv2 | 8 | 0.0024980 | 0.12456 | 98.63% | 98.75% | 0.19194 | 95.74% | 95.69% |
| DINOv2 | 9 | 0.0023348 | 0.11566 | 98.71% | 98.86% | 0.19066 | 95.74% | 95.69% |
| DINOv2 | 10 | 0.0021563 | 0.10816 | 98.98% | 99.08% | 0.18743 | 96.02% | 95.96% |
| DINOv2 | 11 | 0.0019660 | 0.10220 | 99.11% | 99.21% | 0.18627 | 95.93% | 95.90% |
| DINOv2 | 12 | 0.0017678 | 0.09776 | 99.17% | 99.27% | 0.18347 | 96.02% | 95.98% |
| DINOv2 | 13 | 0.0015658 | 0.09394 | 99.17% | 99.25% | 0.18383 | 95.84% | 95.79% |
| DINOv2 | 14 | 0.0013639 | 0.09064 | 99.33% | 99.39% | 0.18435 | 96.11% | 96.07% |
| DINOv2 | 15 | 0.0011663 | 0.08811 | 99.33% | 99.40% | 0.18370 | 96.11% | 96.07% |
| DINOv2 | 16 | 0.0009769 | 0.08630 | 99.36% | 99.44% | 0.18363 | 96.02% | 95.98% |
| DINOv2 | 17 | 0.0007997 | 0.08478 | 99.41% | 99.47% | 0.18225 | 96.21% | 96.18% |
| DINOv2 | 18 | 0.0006380 | 0.08352 | 99.40% | 99.46% | 0.18314 | 96.21% | 96.16% |
| DINOv2 | 19 | 0.0004953 | 0.08254 | 99.46% | 99.51% | 0.18282 | 96.21% | 96.16% |
| DINOv2 | 20 | 0.0003744 | 0.08189 | 99.47% | 99.52% | 0.18176 | 96.21% | 96.16% |
| DINOv2 | 21 | 0.0002777 | 0.08133 | 99.49% | 99.54% | 0.18231 | 96.30% | 96.26% |
| DINOv2 | 22 | 0.0002073 | 0.08092 | 99.49% | 99.54% | 0.18250 | 96.30% | 96.26% |
| DINOv2 | 23 | 0.0001644 | 0.08064 | 99.48% | 99.53% | 0.18238 | 96.30% | 96.26% |
| DINOv2 | 24 ★ | 0.0001500 | 0.08038 | 99.49% | 99.54% | 0.18225 | 96.30% | 96.26% |
| Combined | 1 | 0.0016190 | 1.08953 | 90.16% | 90.29% | 1.06395 | 90.84% | 90.34% |
| Combined | 2 | 0.0029999 | 0.24445 | 95.28% | 95.55% | 0.22606 | 95.00% | 94.87% |
| Combined | 3 | 0.0029829 | 0.16284 | 97.16% | 97.39% | 0.17247 | 96.39% | 96.35% |
| Combined | 4 ★ | 0.0029375 | 0.13134 | 98.01% | 98.16% | 0.16305 | 96.76% | 96.72% |
| Combined | 5 | 0.0028645 | 0.10829 | 98.54% | 98.66% | 0.15727 | 96.48% | 96.46% |
| Combined | 6 | 0.0027656 | 0.09493 | 99.04% | 99.10% | 0.15374 | 96.58% | 96.53% |
| Combined | 7 | 0.0026426 | 0.08351 | 99.24% | 99.29% | 0.14884 | 96.39% | 96.34% |
| Combined | 8 | 0.0024980 | 0.07730 | 99.39% | 99.45% | 0.15312 | 96.39% | 96.35% |
| Combined | 9 | 0.0023348 | 0.07155 | 99.51% | 99.53% | 0.15100 | 96.48% | 96.44% |
| Combined | 10 | 0.0021563 | 0.06623 | 99.61% | 99.64% | 0.15153 | 96.48% | 96.44% |

#### V2 · 46 logged epochs across three feature sets

| Features | Epoch | Rate | Train loss | Train acc. | Train F1 | Valid loss | Valid acc. | Valid F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 1 | 0.0016071 | 1.83332 | 87.01% | 86.14% | 1.79855 | 88.98% | 87.70% |
| B0 | 2 | 0.0029999 | 0.37731 | 92.81% | 92.87% | 0.33200 | 94.29% | 94.05% |
| B0 | 3 | 0.0029835 | 0.24293 | 95.27% | 95.43% | 0.23332 | 94.88% | 94.64% |
| B0 | 4 | 0.0029386 | 0.19570 | 96.52% | 96.68% | 0.21017 | 95.28% | 95.02% |
| B0 | 5 | 0.0028662 | 0.16633 | 97.14% | 97.29% | 0.20181 | 95.47% | 95.25% |
| B0 | 6 | 0.0027676 | 0.14511 | 97.83% | 97.99% | 0.19880 | 95.37% | 95.10% |
| B0 | 7 | 0.0026448 | 0.12798 | 98.37% | 98.51% | 0.19328 | 95.08% | 94.82% |
| B0 | 8 ★ | 0.0025005 | 0.11625 | 98.80% | 98.93% | 0.18612 | 95.67% | 95.48% |
| B0 | 9 | 0.0023374 | 0.10576 | 98.90% | 99.00% | 0.19033 | 95.28% | 95.00% |
| B0 | 10 | 0.0021589 | 0.09813 | 99.10% | 99.19% | 0.18689 | 95.67% | 95.41% |
| B0 | 11 | 0.0019685 | 0.09281 | 99.24% | 99.33% | 0.18553 | 95.57% | 95.36% |
| B0 | 12 | 0.0017702 | 0.08817 | 99.32% | 99.42% | 0.18813 | 95.28% | 95.04% |
| B0 | 13 | 0.0015680 | 0.08403 | 99.45% | 99.53% | 0.18435 | 95.37% | 95.14% |
| B0 | 14 | 0.0013659 | 0.08073 | 99.46% | 99.52% | 0.18748 | 95.28% | 95.02% |
| DINOv2 | 1 | 0.0016071 | 2.04095 | 84.70% | 83.80% | 2.02296 | 81.30% | 80.07% |
| DINOv2 | 2 | 0.0029999 | 0.49531 | 91.93% | 91.99% | 0.49891 | 90.65% | 89.83% |
| DINOv2 | 3 | 0.0029835 | 0.29157 | 95.01% | 95.26% | 0.31559 | 93.11% | 92.64% |
| DINOv2 | 4 | 0.0029386 | 0.22472 | 96.62% | 96.80% | 0.26906 | 94.19% | 93.84% |
| DINOv2 | 5 | 0.0028662 | 0.18653 | 97.49% | 97.68% | 0.24435 | 94.98% | 94.59% |
| DINOv2 | 6 | 0.0027676 | 0.16253 | 98.00% | 98.17% | 0.23422 | 94.78% | 94.51% |
| DINOv2 | 7 | 0.0026448 | 0.14304 | 98.48% | 98.63% | 0.22289 | 94.78% | 94.47% |
| DINOv2 | 8 | 0.0025005 | 0.12933 | 98.69% | 98.85% | 0.21579 | 94.98% | 94.74% |
| DINOv2 | 9 ★ | 0.0023374 | 0.11880 | 98.91% | 99.08% | 0.21427 | 95.08% | 94.79% |
| DINOv2 | 10 | 0.0021589 | 0.11039 | 99.12% | 99.24% | 0.21498 | 95.08% | 94.76% |
| DINOv2 | 11 | 0.0019685 | 0.10428 | 99.19% | 99.31% | 0.21051 | 94.98% | 94.66% |
| DINOv2 | 12 | 0.0017702 | 0.09938 | 99.23% | 99.36% | 0.21291 | 94.88% | 94.58% |
| DINOv2 | 13 | 0.0015680 | 0.09499 | 99.39% | 99.49% | 0.21064 | 95.08% | 94.75% |
| DINOv2 | 14 | 0.0013659 | 0.09159 | 99.46% | 99.57% | 0.21110 | 94.88% | 94.62% |
| DINOv2 | 15 | 0.0011680 | 0.08898 | 99.48% | 99.58% | 0.21069 | 94.98% | 94.73% |
| Combined | 1 | 0.0016071 | 1.31276 | 89.42% | 89.15% | 1.28741 | 88.98% | 88.04% |
| Combined | 2 | 0.0029999 | 0.26653 | 94.99% | 95.22% | 0.25502 | 94.29% | 93.82% |
| Combined | 3 | 0.0029835 | 0.16881 | 97.13% | 97.29% | 0.19169 | 94.88% | 94.60% |
| Combined | 4 | 0.0029386 | 0.13253 | 98.18% | 98.34% | 0.18692 | 95.18% | 94.79% |
| Combined | 5 | 0.0028662 | 0.11067 | 98.81% | 98.95% | 0.17195 | 95.87% | 95.61% |
| Combined | 6 | 0.0027676 | 0.09452 | 99.12% | 99.20% | 0.17292 | 95.87% | 95.60% |
| Combined | 7 | 0.0026448 | 0.08409 | 99.39% | 99.49% | 0.17237 | 95.47% | 95.20% |
| Combined | 8 | 0.0025005 | 0.07597 | 99.61% | 99.68% | 0.16814 | 96.06% | 95.86% |
| Combined | 9 | 0.0023374 | 0.07129 | 99.67% | 99.74% | 0.17172 | 96.06% | 95.80% |
| Combined | 10 | 0.0021589 | 0.06596 | 99.86% | 99.89% | 0.17281 | 95.96% | 95.76% |
| Combined | 11 ★ | 0.0019685 | 0.06248 | 99.89% | 99.91% | 0.17156 | 96.16% | 96.00% |
| Combined | 12 | 0.0017702 | 0.05953 | 99.92% | 99.93% | 0.17303 | 95.77% | 95.54% |
| Combined | 13 | 0.0015680 | 0.05745 | 99.92% | 99.94% | 0.17440 | 95.77% | 95.54% |
| Combined | 14 | 0.0013659 | 0.05568 | 99.94% | 99.96% | 0.17350 | 95.96% | 95.75% |
| Combined | 15 | 0.0011680 | 0.05427 | 99.94% | 99.96% | 0.17248 | 95.96% | 95.76% |
| Combined | 16 | 0.0009784 | 0.05324 | 99.99% | 99.99% | 0.17434 | 95.87% | 95.65% |
| Combined | 17 | 0.0008008 | 0.05236 | 99.99% | 99.99% | 0.17340 | 96.06% | 95.89% |

</details>

### Time and storage

| Operation | Measured duration | Scope |
| --- | --- | --- |
| Original Colab notebook | 1,501.97 s (25 min 2 s) | Training loop, metric passes, checkpoint writes and final test on CUDA |
| Initial standard feature cache | About 19 min | Wall-clock span of two overlapping CPU encoding logs for 10,472 images |
| DINOv2 extraction | 11:05 / 4:09 / 3:39 | Train / validation / test, minutes and seconds |
| B0 extraction | 5:58 / 0:39 / 0:39 | Train / validation / test, minutes and seconds |
| Thumbnail scan and match verification | 0:30 and 1:13 | Progress logs for two audit stages, excluding feature extraction |
| B0 and DINOv2 candidate refits | 3.12 s and 3.06 s | Separate CPU fits on cached V2 data |
| Three combined classifier fits | 17.78 s total | 5.95 s + 6.42 s + 5.41 s for seeds 42, 43 and 44 |
| Cached V2 run | About 46 s | Run directory creation through ZIP export with features and visual audit cached |
| V2 FP32 local replay | 176.23 s | 1,075 images, median 161 ms, 95th percentile 259 ms |

The 17.78-second measurement starts with the features in memory. The 46-second measurement comes from a different run. Reusing a cache makes refitting cheap. Hardware and timing boundaries differ, and the component times overlap. There is no measured end-to-end first-run speedup relative to Colab. Local replay includes file decoding and inference on two CPU threads and excludes model startup, browser processing, upload and network time.

| Stored asset | Bytes | MiB |
| --- | ---: | ---: |
| V1 learned checkpoint | 952,123 | 0.91 |
| V2 learned checkpoint | 952,251 | 0.91 |
| Frozen B0 | 21,444,401 | 20.45 |
| Frozen DINOv2 | 88,240,510 | 84.15 |
| V2 checkpoint plus both encoders | 110,637,162 | 105.51 |
| Old ONNX graph plus weights | 44,987,142 | 42.90 |
| Six standard feature-cache files | 134,052,230 | 127.84 |

The small V2 checkpoint stores the classifier, training feature means, breed ordering and calibration settings. Prediction also needs both frozen encoders. The six cache files are for reuse during experiments.

## Confidence and review

A temperature was fitted on validation logits to reduce log loss. Dividing every score by the same positive temperature changes probabilities while preserving the breed ranking.

| Run and split | Temperature | Raw log loss | Scaled log loss | Raw ECE | Scaled ECE | Raw Brier | Scaled Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 valid | 0.60413 | 0.16305 | 0.11269 | 6.73% | 0.79% | 0.06467 | 0.05350 |
| V1 test | 0.60413 | 0.18724 | 0.15518 | 5.74% | 1.38% | 0.07340 | 0.06678 |
| V2 valid | 0.68281 | 0.16861 | 0.13313 | 5.35% | 1.30% | 0.06937 | 0.06136 |
| V2 test | 0.68281 | 0.17346 | 0.14452 | 5.03% | 0.84% | 0.06661 | 0.06115 |

V2 test calibration error fell from 5.03% to 0.84%. Among the 969 predictions at or above 90% confidence, the average stated probability was 98.90% and observed accuracy was 98.76%. The small number of images in lower bins makes those bin estimates much less precise.

### Reliability by confidence band

| V2 saved band | Photos | Right | Wrong | Mean confidence | Observed accuracy | Confidence minus accuracy, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–20% | 1 | 0 | 1 | 17.71% | 0.00% | +17.71 |
| 20–30% | 1 | 0 | 1 | 28.18% | 0.00% | +28.18 |
| 40–50% | 4 | 1 | 3 | 45.67% | 25.00% | +20.67 |
| 50–60% | 16 | 11 | 5 | 56.26% | 68.75% | -12.49 |
| 60–70% | 20 | 14 | 6 | 66.39% | 70.00% | -3.61 |
| 70–80% | 27 | 18 | 9 | 75.70% | 66.67% | +9.03 |
| 80–90% | 37 | 33 | 4 | 85.62% | 89.19% | -3.57 |
| 90–100% | 969 | 957 | 12 | 98.90% | 98.76% | +0.14 |

Bands include their lower limit and exclude their upper limit, except the final band includes 100%. Empty bands are omitted. ECE weights absolute band gaps by their photo counts.

### What the 90% review threshold catches

| Model | Kept | Coverage | Kept accuracy | Kept errors | Flagged | Flagged errors | Errors caught | Flagged error rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Space | 523 | 48.65% | 99.62% | 2 | 552 | 80 | 97.56% | 14.49% |
| V1 | 965 | 89.77% | 98.65% | 13 | 110 | 30 | 69.77% | 27.27% |
| V2 saved | 969 | 90.14% | 98.76% | 12 | 106 | 29 | 70.73% | 27.36% |
| V2 FP32 | 971 | 90.33% | 98.87% | 11 | 104 | 30 | 73.17% | 28.85% |

For V2 saved, **106** fell below 90%. Of these, 29 were wrong and 77 were right. The remaining **969** contained 957 correct choices and 12 mistakes. The 98.76% accuracy applies only to retained cases. All 1,075 count in the headline result. This analysis simulates a review rule. It does not assume a reviewer fixes every flagged case or that the website withholds predictions.

| V2 cutoff | Kept | Coverage | Kept accuracy | Kept errors | Flagged | Flagged errors | Errors caught | Flagged error rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 1,069 | 99.44% | 96.63% | 36 | 6 | 5 | 12.20% | 83.33% |
| 60% | 1,053 | 97.95% | 97.06% | 31 | 22 | 10 | 24.39% | 45.45% |
| 70% | 1,033 | 96.09% | 97.58% | 25 | 42 | 16 | 39.02% | 38.10% |
| 80% | 1,006 | 93.58% | 98.41% | 16 | 69 | 25 | 60.98% | 36.23% |
| 85% | 993 | 92.37% | 98.59% | 14 | 82 | 27 | 65.85% | 32.93% |
| 90% | 969 | 90.14% | 98.76% | 12 | 106 | 29 | 70.73% | 27.36% |
| 95% | 903 | 84.00% | 99.34% | 6 | 172 | 35 | 85.37% | 20.35% |
| 97.5% | 831 | 77.30% | 99.40% | 5 | 244 | 36 | 87.80% | 14.75% |
| 99% | 708 | 65.86% | 99.44% | 4 | 367 | 37 | 90.24% | 10.08% |
| 99.5% | 601 | 55.91% | 99.67% | 2 | 474 | 39 | 95.12% | 8.23% |
| 99.9% | 315 | 29.30% | 100.00% | 0 | 760 | 41 | 100.00% | 5.39% |

**Saved features versus full precision.** The ordered top three changed on 42 photos. The unordered set changed on 31. First choices were identical. The mean absolute difference in top confidence was 0.153 pp and the largest was 5.89 pp. Four photos crossed the 90% cutoff. Precision can affect which examples receive a flag.

## Where the models disagree

Compared with the old Space on the same files, **28 breeds improved** in number correct, **41 tied** and **4 declined**. V2 had perfect observed recall for 47 breeds and perfect observed F1 for 35. With only 13–15 examples per breed, those perfect scores carry substantial uncertainty.

The biggest gain was Miniature Schnauzer, from 6/15 to 12/15. Alaskan Malamute, Cane Corso and Staffordshire Bull Terrier each gained three correct predictions. American Water Spaniel, Cavalier King Charles Spaniel, Great Pyrenees and Pekingese each lost one.

### Lowest V2 F1 scores

| Breed | Correct / actual | False positives | Precision | Recall | F1 | Top‑3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Labradoodle | 13 / 15 | 5 | 72.22% | 86.67% | 78.79% | 100.00% |
| Miniature Schnauzer | 12 / 15 | 3 | 80.00% | 80.00% | 80.00% | 100.00% |
| Cockapoo | 11 / 14 | 2 | 84.62% | 78.57% | 81.48% | 100.00% |
| Bulldog | 11 / 15 | 0 | 100.00% | 73.33% | 84.62% | 86.67% |
| Lhasa Apso | 13 / 15 | 2 | 86.67% | 86.67% | 86.67% | 100.00% |
| Belgian Malinois | 14 / 15 | 3 | 82.35% | 93.33% | 87.50% | 100.00% |
| Staffordshire Bull Terrier | 14 / 15 | 3 | 82.35% | 93.33% | 87.50% | 93.33% |
| American Foxhound | 12 / 15 | 0 | 100.00% | 80.00% | 88.89% | 93.33% |
| Scottish Terrier | 13 / 15 | 1 | 92.86% | 86.67% | 89.66% | 86.67% |
| Shih Tzu | 13 / 15 | 1 | 92.86% | 86.67% | 89.66% | 93.33% |

Labradoodle was predicted 18 times, including five false positives, which lowered its precision. Bulldog was predicted correctly whenever selected, but four of the 15 actual Bulldogs received other labels. These are different types of classification error.

### Repeated mistakes

| Actual breed | First choice | V2 errors | Share of actual breed | Old Space errors on same pair |
| --- | --- | ---: | ---: | ---: |
| Cockapoo | Labradoodle | 2 | 14.29% | 3 |
| Bulldog | Bullmastiff | 2 | 13.33% | 2 |
| Bulldog | Staffordshire Bull Terrier | 2 | 13.33% | 2 |
| Cavalier King Charles Spaniel | Cocker Spaniel | 2 | 13.33% | 1 |
| German Shepherd | Belgian Malinois | 2 | 13.33% | 3 |
| Miniature Schnauzer | Labradoodle | 2 | 13.33% | 3 |
| Scottish Terrier | Miniature Schnauzer | 2 | 13.33% | 1 |

V2 made 34 distinct directional mistakes across 41 test errors. The most confident wrong call was an American Foxhound labeled Beagle by the model at 99.72% confidence. The folder labels are the reference throughout.

<details>
<summary>All 41 V2 first-choice mistakes, ordered by confidence</summary>

| Source path including true breed | Old Space | V2 saved | Confidence | True rank | True probability | Flagged |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `train/American-Foxhound/002.jpg` | Beagle | Beagle | 99.72% | 5 | 0.014% | No |
| `test/Cane-Corso/143.jpg` | Bullmastiff | Bullmastiff | 99.51% | 2 | 0.326% | No |
| `train/Bulldog/004.jpg` | Bullmastiff | Bullmastiff | 99.37% | 2 | 0.496% | No |
| `test/Cockapoo/08.jpg` | Labradoodle | Labradoodle | 99.29% | 2 | 0.657% | No |
| `test/Staffordshire-Bull-Terrier/006.jpg` | Bluetick Coonhound | Bluetick Coonhound | 97.89% | 14 | 0.010% | No |
| `train/Cavalier-King-Charles-Spaniel/005.jpg` | Cocker Spaniel | Cocker Spaniel | 96.22% | 2 | 3.327% | No |
| `test/Labrador-Retriever/10.jpg` | Labrador Retriever | Rhodesian Ridgeback | 94.71% | 2 | 4.388% | No |
| `test/Miniature-Schnauzer/01.jpg` | Labradoodle | Labradoodle | 94.31% | 2 | 2.499% | No |
| `train/Bulldog/002.jpg` | Staffordshire Bull Terrier | Staffordshire Bull Terrier | 93.18% | 12 | 0.049% | No |
| `test/Great-Pyrenees/09.jpg` | Great Pyrenees | Samoyed | 92.62% | 2 | 6.411% | No |
| `train/Bulldog/001.jpg` | Bullmastiff | Bullmastiff | 90.80% | 4 | 0.218% | No |
| `test/Cockapoo/06.jpg` | Labradoodle | Labradoodle | 90.56% | 2 | 9.430% | No |
| `train/Boxer/001.jpg` | Staffordshire Bull Terrier | Staffordshire Bull Terrier | 89.13% | 4 | 1.262% | Yes |
| `train/Pekingese/002.jpg` | Pekingese | Lhasa Apso | 88.16% | 2 | 11.064% | Yes |
| `train/Borzoi/002.jpg` | Afghan Hound | Afghan Hound | 81.02% | 2 | 12.095% | Yes |
| `test/Labradoodle/08.jpg` | Cockapoo | Cockapoo | 80.11% | 2 | 19.877% | Yes |
| `train/Bichon-Frise/005.jpg` | Cockapoo | Cockapoo | 77.77% | 3 | 3.614% | Yes |
| `test/Bull-Terrier/05.jpg` | Bull Terrier | Basenji | 77.72% | 2 | 22.160% | Yes |
| `train/Bulldog/003.jpg` | Staffordshire Bull Terrier | Staffordshire Bull Terrier | 77.08% | 2 | 21.323% | Yes |
| `test/German-Shepherd/03.jpg` | Belgian Malinois | Belgian Malinois | 76.66% | 2 | 23.291% | Yes |
| `test/Belgian-Malinois/08.jpg` | Belgian Malinois | Greyhound | 76.01% | 2 | 20.856% | Yes |
| `train/Poodle/004.jpg` | Labradoodle | Labradoodle | 75.98% | 3 | 9.872% | Yes |
| `test/American-Foxhound/086.jpg` | Bluetick Coonhound | Bluetick Coonhound | 75.76% | 3 | 5.887% | Yes |
| `test/American-Water-Spaniel/05.jpg` | American Water Spaniel | Irish Water Spaniel | 72.35% | 2 | 27.509% | Yes |
| `train/Lhasa-Apso/004.jpg` | Scottish Terrier | Miniature Schnauzer | 70.93% | 2 | 19.537% | Yes |
| `train/Akita/002.jpg` | Belgian Malinois | Belgian Malinois | 69.89% | 2 | 23.321% | Yes |
| `train/Vizsla/04.jpg` | Great Dane | Labrador Retriever | 69.26% | 9 | 0.383% | Yes |
| `test/Miniature-Schnauzer/05.jpg` | Labrador Retriever | Scottish Terrier | 68.99% | 2 | 17.542% | Yes |
| `train/German-Shepherd/002.jpg` | Belgian Malinois | Belgian Malinois | 67.01% | 2 | 32.850% | Yes |
| `test/Shih-Tzu/10.jpg` | Lhasa Apso | Lhasa Apso | 62.83% | 2 | 32.024% | Yes |
| `test/Cockapoo/07.jpg` | Cockapoo | Cairn Terrier | 62.71% | 2 | 34.782% | Yes |
| `test/Irish-Water-Spaniel/01.jpg` | American Water Spaniel | American Water Spaniel | 59.68% | 2 | 39.996% | Yes |
| `train/American-Hairless-Terrier/005.jpg` | Xoloitzcuintli | Xoloitzcuintli | 59.30% | 2 | 40.339% | Yes |
| `test/Miniature-Schnauzer/09.jpg` | Labradoodle | Labradoodle | 58.19% | 2 | 40.813% | Yes |
| `test/Lhasa-Apso/05.jpg` | Lhasa Apso | Shih Tzu | 55.75% | 2 | 41.065% | Yes |
| `test/Cavalier-King-Charles-Spaniel/02.jpg` | Cavalier King Charles Spaniel | Cocker Spaniel | 53.14% | 2 | 46.227% | Yes |
| `train/Scottish-Terrier/004.jpg` | Miniature Schnauzer | Miniature Schnauzer | 47.05% | 6 | 0.565% | Yes |
| `train/Scottish-Terrier/005.jpg` | Staffordshire Bull Terrier | Miniature Schnauzer | 44.34% | 4 | 2.447% | Yes |
| `test/Labradoodle/06.jpg` | Clumber Spaniel | Clumber Spaniel | 43.25% | 2 | 38.902% | Yes |
| `train/Shih-Tzu/004.jpg` | Shih Tzu | Pekingese | 28.18% | 4 | 11.713% | Yes |
| `test/American-Foxhound/005.jpg` | Basset Hound | Cane Corso | 17.71% | 3 | 8.628% | Yes |

Source paths preserve the folder name from the archive. A path beginning with `train/` here denotes an image reassigned to test before fitting.

</details>

## Training label review

Five stratified folds produced one out-of-fold prediction for every retained training photo. Each review classifier fitted four folds and scored the remaining fold. Of **7,249** predictions, **6,815 (94.01%)** matched their folder labels and **434 (5.99%)** differed. These disagreements are separate from final test errors and the 50 images set aside because of conflicting labels.

| Held-out fold | Photos | Agreements | Disagreements | Disagreement rate |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,450 | 1,365 | 85 | 5.86% |
| 2 | 1,450 | 1,367 | 83 | 5.72% |
| 3 | 1,450 | 1,355 | 95 | 6.55% |
| 4 | 1,450 | 1,357 | 93 | 6.41% |
| 5 | 1,449 | 1,371 | 78 | 5.38% |

| Breed A | Breed B | A called B | B called A | Both directions | Share of 434 |
| --- | --- | ---: | ---: | ---: | ---: |
| Lhasa Apso | Shih Tzu | 22 | 21 | 43 | 9.91% |
| Cockapoo | Labradoodle | 23 | 18 | 41 | 9.45% |
| Border Collie | Collie | 7 | 13 | 20 | 4.61% |
| American Hairless Terrier | Xoloitzcuintli | 12 | 4 | 16 | 3.69% |
| Alaskan Malamute | Siberian Husky | 8 | 7 | 15 | 3.46% |
| Belgian Malinois | German Shepherd | 9 | 4 | 13 | 3.00% |
| American Water Spaniel | Irish Water Spaniel | 6 | 3 | 9 | 2.07% |
| Akita | Shiba Inu | 7 | 2 | 9 | 2.07% |
| Lhasa Apso | Maltese | 4 | 4 | 8 | 1.84% |
| Bichon Frise | Maltese | 3 | 4 | 7 | 1.61% |

The existing 84-photo worksheet covers the two most frequent pairs, Lhasa Apso ↔ Shih Tzu (43) and Cockapoo ↔ Labradoodle (41). These account for 19.35% of disagreements. The model’s suggested alternative is a reason to inspect a source. None of the 434 were automatically relabeled or removed by the review.

## Breed tables

The tables below include all 73 breeds. The first shows where images went. The second compares all three classifiers on identical photos. In a Markdown viewer, expand each table to see every row.

<details>
<summary>All 73 breeds · counts before and after filtering</summary>

Original validation and test each have 15 per breed. Each original train count below excludes the 10 reassigned files. Exact, visual and conflict exclusions cover all three splits. Review counts are out-of-fold disagreements among retained V2 training photos.

| Breed | Source | Original train | V1 train | Exact | Visual | Conflict | V2 train | V2 valid | V2 test | Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Afghan Hound | 125 | 95 | 93 | 2 | 5 | 0 | 88 | 15 | 15 | 1 |
| Airedale Terrier | 137 | 107 | 104 | 3 | 5 | 0 | 101 | 14 | 14 | 1 |
| Akita | 137 | 107 | 102 | 6 | 31 | 2 | 70 | 14 | 14 | 13 |
| Alaskan Malamute | 122 | 92 | 90 | 2 | 29 | 0 | 65 | 11 | 15 | 11 |
| American Foxhound | 152 | 122 | 115 | 7 | 30 | 0 | 85 | 15 | 15 | 6 |
| American Hairless Terrier | 159 | 129 | 128 | 1 | 37 | 1 | 91 | 14 | 15 | 19 |
| American Water Spaniel | 109 | 79 | 79 | 0 | 10 | 9 | 63 | 13 | 14 | 15 |
| Basenji | 119 | 89 | 89 | 0 | 22 | 0 | 70 | 12 | 15 | 1 |
| Basset Hound | 179 | 149 | 149 | 0 | 16 | 0 | 134 | 15 | 14 | 3 |
| Beagle | 143 | 113 | 113 | 0 | 13 | 0 | 100 | 15 | 15 | 7 |
| Bearded Collie | 171 | 141 | 140 | 1 | 40 | 0 | 100 | 15 | 15 | 3 |
| Belgian Malinois | 184 | 154 | 154 | 1 | 20 | 0 | 135 | 13 | 15 | 11 |
| Belgian Sheepdog | 139 | 109 | 107 | 3 | 9 | 0 | 98 | 15 | 14 | 2 |
| Bernese Mountain Dog | 151 | 121 | 121 | 0 | 2 | 0 | 119 | 15 | 15 | 0 |
| Bichon Frise | 125 | 95 | 91 | 5 | 24 | 0 | 69 | 13 | 14 | 5 |
| Bloodhound | 167 | 137 | 137 | 0 | 14 | 0 | 123 | 15 | 15 | 3 |
| Bluetick Coonhound | 127 | 97 | 97 | 0 | 10 | 0 | 88 | 14 | 15 | 4 |
| Border Collie | 132 | 102 | 100 | 4 | 8 | 2 | 93 | 12 | 13 | 8 |
| Borzoi | 130 | 100 | 100 | 0 | 23 | 0 | 78 | 14 | 15 | 2 |
| Boston Terrier | 121 | 91 | 91 | 1 | 8 | 0 | 83 | 14 | 15 | 3 |
| Boxer | 154 | 124 | 121 | 3 | 28 | 0 | 94 | 14 | 15 | 3 |
| Bull Terrier | 121 | 91 | 91 | 0 | 26 | 0 | 67 | 13 | 15 | 1 |
| Bulldog | 156 | 126 | 122 | 4 | 32 | 1 | 91 | 13 | 15 | 3 |
| Bullmastiff | 148 | 118 | 113 | 6 | 6 | 0 | 107 | 14 | 15 | 5 |
| Cairn Terrier | 131 | 101 | 101 | 0 | 7 | 2 | 93 | 14 | 15 | 7 |
| Cane Corso | 144 | 114 | 106 | 10 | 26 | 0 | 81 | 12 | 15 | 10 |
| Cavalier King Charles Spaniel | 133 | 103 | 103 | 0 | 0 | 2 | 101 | 15 | 15 | 1 |
| Chihuahua | 183 | 153 | 153 | 1 | 22 | 0 | 131 | 15 | 14 | 5 |
| Chinese Crested | 138 | 108 | 102 | 6 | 8 | 0 | 96 | 13 | 15 | 4 |
| Chinese Shar Pei | 111 | 81 | 81 | 0 | 9 | 0 | 75 | 12 | 15 | 1 |
| Chow Chow | 130 | 100 | 100 | 0 | 3 | 0 | 97 | 15 | 15 | 2 |
| Clumber Spaniel | 141 | 111 | 108 | 3 | 12 | 0 | 98 | 13 | 15 | 2 |
| Cockapoo | 191 | 161 | 156 | 6 | 40 | 1 | 117 | 13 | 14 | 29 |
| Cocker Spaniel | 150 | 120 | 120 | 0 | 9 | 0 | 112 | 14 | 15 | 8 |
| Collie | 134 | 104 | 103 | 1 | 4 | 2 | 98 | 15 | 14 | 14 |
| Dachshund | 180 | 150 | 143 | 8 | 32 | 0 | 113 | 12 | 15 | 3 |
| Dalmatian | 108 | 78 | 78 | 0 | 12 | 0 | 70 | 12 | 14 | 0 |
| Doberman Pinscher | 140 | 110 | 107 | 4 | 11 | 0 | 97 | 13 | 15 | 2 |
| French Bulldog | 113 | 83 | 83 | 0 | 2 | 2 | 80 | 14 | 15 | 6 |
| German Shepherd | 129 | 99 | 98 | 1 | 2 | 0 | 97 | 14 | 15 | 6 |
| German Shorthaired Pointer | 152 | 122 | 122 | 0 | 29 | 0 | 93 | 15 | 15 | 1 |
| Golden Retriever | 147 | 117 | 117 | 0 | 6 | 1 | 112 | 13 | 15 | 2 |
| Great Dane | 143 | 113 | 112 | 1 | 3 | 0 | 111 | 14 | 14 | 7 |
| Great Pyrenees | 103 | 73 | 73 | 0 | 3 | 0 | 70 | 15 | 15 | 3 |
| Greyhound | 129 | 99 | 97 | 3 | 11 | 0 | 87 | 14 | 14 | 3 |
| Irish Water Spaniel | 139 | 109 | 109 | 0 | 16 | 7 | 90 | 13 | 13 | 3 |
| Irish Wolfhound | 112 | 82 | 82 | 0 | 3 | 0 | 79 | 15 | 15 | 1 |
| Japanese Chin | 144 | 114 | 114 | 0 | 7 | 2 | 107 | 13 | 15 | 10 |
| Komondor | 125 | 95 | 95 | 0 | 20 | 0 | 75 | 15 | 15 | 1 |
| Labradoodle | 195 | 165 | 159 | 7 | 27 | 1 | 133 | 12 | 15 | 23 |
| Labrador Retriever | 181 | 151 | 149 | 2 | 19 | 1 | 130 | 14 | 15 | 3 |
| Lhasa Apso | 193 | 163 | 158 | 5 | 22 | 1 | 135 | 15 | 15 | 31 |
| Maltese | 149 | 119 | 118 | 1 | 9 | 0 | 110 | 14 | 15 | 10 |
| Miniature Schnauzer | 183 | 153 | 152 | 1 | 37 | 0 | 115 | 15 | 15 | 6 |
| Newfoundland | 136 | 106 | 105 | 3 | 11 | 0 | 94 | 15 | 13 | 4 |
| Norwegian Elkhound | 120 | 90 | 90 | 0 | 9 | 0 | 83 | 13 | 15 | 6 |
| Pekingese | 123 | 93 | 93 | 0 | 12 | 0 | 81 | 15 | 15 | 4 |
| Pembroke Welsh Corgi | 133 | 103 | 103 | 0 | 17 | 0 | 87 | 14 | 15 | 0 |
| Pomeranian | 169 | 139 | 139 | 0 | 0 | 0 | 139 | 15 | 15 | 2 |
| Poodle | 137 | 107 | 104 | 3 | 17 | 0 | 87 | 15 | 15 | 7 |
| Pug | 168 | 138 | 138 | 0 | 7 | 1 | 130 | 15 | 15 | 8 |
| Rhodesian Ridgeback | 145 | 115 | 110 | 6 | 8 | 3 | 99 | 14 | 15 | 4 |
| Rottweiler | 118 | 88 | 88 | 0 | 1 | 0 | 87 | 15 | 15 | 0 |
| Saint Bernard | 151 | 121 | 120 | 1 | 12 | 0 | 108 | 15 | 15 | 2 |
| Samoyed | 124 | 94 | 94 | 0 | 5 | 0 | 89 | 15 | 15 | 3 |
| Scottish Terrier | 170 | 140 | 137 | 3 | 8 | 1 | 128 | 15 | 15 | 4 |
| Shiba Inu | 118 | 88 | 88 | 0 | 3 | 2 | 84 | 14 | 15 | 3 |
| Shih Tzu | 218 | 188 | 186 | 2 | 10 | 1 | 176 | 14 | 15 | 29 |
| Siberian Husky | 176 | 146 | 146 | 0 | 11 | 0 | 135 | 15 | 15 | 11 |
| Staffordshire Bull Terrier | 199 | 169 | 165 | 4 | 29 | 0 | 137 | 14 | 15 | 5 |
| Vizsla | 101 | 71 | 69 | 5 | 16 | 4 | 52 | 10 | 14 | 1 |
| Xoloitzcuintli | 169 | 139 | 139 | 0 | 21 | 1 | 119 | 14 | 14 | 5 |
| Yorkshire Terrier | 174 | 144 | 144 | 0 | 26 | 0 | 119 | 14 | 15 | 2 |
| **All breeds** | 10,608 | 8,418 | 8,304 | 136 | 1,082 | 50 | 7,249 | 1,016 | 1,075 | 434 |

</details>

<details>
<summary>All 73 breeds · results on the same 1,075 photos</summary>

The three “right” columns are counts. Precision, recall and top‑3 are for V2 saved. Each model’s F1 uses both false positives and false negatives. Old is the archived website classifier.

| Breed | Test n | Old right | V1 right | V2 right | V2 − old | Old F1 | V1 F1 | V2 F1 | Precision | Recall | Top‑3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Afghan Hound | 15 | 15 | 15 | 15 | +0 | 93.8% | 96.8% | 96.8% | 93.8% | 100.0% | 100.0% |
| Airedale Terrier | 14 | 13 | 14 | 14 | +1 | 96.3% | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% |
| Akita | 14 | 13 | 14 | 13 | +0 | 92.9% | 100.0% | 96.3% | 100.0% | 92.9% | 100.0% |
| Alaskan Malamute | 15 | 12 | 15 | 15 | +3 | 88.9% | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% |
| American Foxhound | 15 | 12 | 13 | 12 | +0 | 85.7% | 92.9% | 88.9% | 100.0% | 80.0% | 93.3% |
| American Hairless Terrier | 15 | 12 | 11 | 14 | +2 | 88.9% | 84.6% | 96.6% | 100.0% | 93.3% | 100.0% |
| American Water Spaniel | 14 | 14 | 13 | 13 | -1 | 93.3% | 96.3% | 92.9% | 92.9% | 92.9% | 100.0% |
| Basenji | 15 | 15 | 15 | 15 | +0 | 93.8% | 100.0% | 96.8% | 93.8% | 100.0% | 100.0% |
| Basset Hound | 14 | 14 | 14 | 14 | +0 | 87.5% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Beagle | 15 | 13 | 15 | 15 | +2 | 86.7% | 96.8% | 96.8% | 93.8% | 100.0% | 100.0% |
| Bearded Collie | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Belgian Malinois | 15 | 14 | 14 | 14 | +0 | 84.8% | 93.3% | 87.5% | 82.4% | 93.3% | 100.0% |
| Belgian Sheepdog | 14 | 14 | 14 | 14 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Bernese Mountain Dog | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Bichon Frise | 14 | 12 | 12 | 13 | +1 | 92.3% | 92.3% | 96.3% | 100.0% | 92.9% | 100.0% |
| Bloodhound | 15 | 14 | 15 | 15 | +1 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Bluetick Coonhound | 15 | 14 | 15 | 15 | +1 | 90.3% | 93.8% | 93.8% | 88.2% | 100.0% | 100.0% |
| Border Collie | 13 | 12 | 13 | 13 | +1 | 96.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Borzoi | 15 | 13 | 14 | 14 | +1 | 92.9% | 96.6% | 96.6% | 100.0% | 93.3% | 100.0% |
| Boston Terrier | 15 | 13 | 15 | 15 | +2 | 89.7% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Boxer | 15 | 14 | 14 | 14 | +0 | 96.6% | 96.6% | 96.6% | 100.0% | 93.3% | 93.3% |
| Bull Terrier | 15 | 12 | 15 | 14 | +2 | 88.9% | 100.0% | 96.6% | 100.0% | 93.3% | 100.0% |
| Bulldog | 15 | 11 | 11 | 11 | +0 | 84.6% | 84.6% | 84.6% | 100.0% | 73.3% | 86.7% |
| Bullmastiff | 15 | 15 | 15 | 15 | +0 | 90.9% | 90.9% | 90.9% | 83.3% | 100.0% | 100.0% |
| Cairn Terrier | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 96.8% | 93.8% | 100.0% | 100.0% |
| Cane Corso | 15 | 11 | 13 | 14 | +3 | 84.6% | 89.7% | 93.3% | 93.3% | 93.3% | 100.0% |
| Cavalier King Charles Spaniel | 15 | 14 | 14 | 13 | -1 | 93.3% | 96.6% | 92.9% | 100.0% | 86.7% | 100.0% |
| Chihuahua | 14 | 14 | 14 | 14 | +0 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Chinese Crested | 15 | 15 | 15 | 15 | +0 | 96.8% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Chinese Shar Pei | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Chow Chow | 15 | 15 | 15 | 15 | +0 | 96.8% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Clumber Spaniel | 15 | 15 | 15 | 15 | +0 | 96.8% | 100.0% | 96.8% | 93.8% | 100.0% | 100.0% |
| Cockapoo | 14 | 11 | 12 | 11 | +0 | 71.0% | 85.7% | 81.5% | 84.6% | 78.6% | 100.0% |
| Cocker Spaniel | 15 | 14 | 15 | 15 | +1 | 93.3% | 96.8% | 93.8% | 88.2% | 100.0% | 100.0% |
| Collie | 14 | 14 | 14 | 14 | +0 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Dachshund | 15 | 14 | 15 | 15 | +1 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Dalmatian | 14 | 14 | 14 | 14 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Doberman Pinscher | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| French Bulldog | 15 | 13 | 15 | 15 | +2 | 92.9% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| German Shepherd | 15 | 12 | 14 | 13 | +1 | 85.7% | 96.6% | 92.9% | 100.0% | 86.7% | 100.0% |
| German Shorthaired Pointer | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Golden Retriever | 15 | 15 | 15 | 15 | +0 | 96.8% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Great Dane | 14 | 14 | 14 | 14 | +0 | 90.3% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Great Pyrenees | 15 | 15 | 14 | 14 | -1 | 100.0% | 96.6% | 96.6% | 100.0% | 93.3% | 100.0% |
| Greyhound | 14 | 14 | 14 | 14 | +0 | 96.6% | 96.6% | 96.6% | 93.3% | 100.0% | 100.0% |
| Irish Water Spaniel | 13 | 12 | 13 | 12 | +0 | 96.0% | 96.3% | 92.3% | 92.3% | 92.3% | 100.0% |
| Irish Wolfhound | 15 | 15 | 15 | 15 | +0 | 96.8% | 96.8% | 100.0% | 100.0% | 100.0% | 100.0% |
| Japanese Chin | 15 | 14 | 14 | 15 | +1 | 96.6% | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% |
| Komondor | 15 | 14 | 15 | 15 | +1 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Labradoodle | 15 | 11 | 14 | 13 | +2 | 64.7% | 82.4% | 78.8% | 72.2% | 86.7% | 100.0% |
| Labrador Retriever | 15 | 14 | 14 | 14 | +0 | 87.5% | 93.3% | 93.3% | 93.3% | 93.3% | 100.0% |
| Lhasa Apso | 15 | 12 | 13 | 13 | +1 | 80.0% | 86.7% | 86.7% | 86.7% | 86.7% | 100.0% |
| Maltese | 15 | 14 | 15 | 15 | +1 | 90.3% | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% |
| Miniature Schnauzer | 15 | 6 | 10 | 12 | +6 | 54.5% | 74.1% | 80.0% | 80.0% | 80.0% | 100.0% |
| Newfoundland | 13 | 12 | 13 | 13 | +1 | 96.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Norwegian Elkhound | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Pekingese | 15 | 15 | 14 | 14 | -1 | 100.0% | 93.3% | 93.3% | 93.3% | 93.3% | 100.0% |
| Pembroke Welsh Corgi | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Pomeranian | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Poodle | 15 | 13 | 14 | 14 | +1 | 92.9% | 96.6% | 96.6% | 100.0% | 93.3% | 100.0% |
| Pug | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Rhodesian Ridgeback | 15 | 14 | 15 | 15 | +1 | 93.3% | 96.8% | 96.8% | 93.8% | 100.0% | 100.0% |
| Rottweiler | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Saint Bernard | 15 | 15 | 15 | 15 | +0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Samoyed | 15 | 15 | 15 | 15 | +0 | 100.0% | 96.8% | 96.8% | 93.8% | 100.0% | 100.0% |
| Scottish Terrier | 15 | 13 | 13 | 13 | +0 | 81.2% | 83.9% | 89.7% | 92.9% | 86.7% | 86.7% |
| Shiba Inu | 15 | 14 | 15 | 15 | +1 | 96.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Shih Tzu | 15 | 12 | 14 | 13 | +1 | 85.7% | 96.6% | 89.7% | 92.9% | 86.7% | 93.3% |
| Siberian Husky | 15 | 15 | 13 | 15 | +0 | 93.8% | 92.9% | 100.0% | 100.0% | 100.0% | 100.0% |
| Staffordshire Bull Terrier | 15 | 11 | 13 | 14 | +3 | 71.0% | 83.9% | 87.5% | 82.4% | 93.3% | 93.3% |
| Vizsla | 14 | 13 | 13 | 13 | +0 | 92.9% | 96.3% | 96.3% | 100.0% | 92.9% | 92.9% |
| Xoloitzcuintli | 14 | 14 | 14 | 14 | +0 | 84.8% | 87.5% | 96.6% | 93.3% | 100.0% | 100.0% |
| Yorkshire Terrier | 15 | 15 | 15 | 15 | +0 | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

</details>

## Metric definitions

| Measure | How to read it |
| --- | --- |
| Top‑k accuracy | Fraction of images whose assigned breed is in the first k predictions. Top‑1 is ordinary accuracy. Each image counts once. |
| Precision and recall | Precision divides true positives by all predictions of that breed. Recall divides true positives by all actual examples of that breed. |
| F1 and averaging | F1 is the harmonic mean of precision and recall. Macro averages give each of 73 breeds the same weight. Weighted averages use the number of test photos per breed. Balanced accuracy is macro recall. |
| Micro F1 | Equal to top‑1 accuracy for this single-label, all-class evaluation. Weighted recall is also equal to accuracy. |
| Cohen’s κ and Matthews correlation | κ measures agreement beyond the level expected from marginal frequencies. The multiclass Matthews coefficient measures association between predicted and actual labels. Both reach 1 for perfect classification. |
| Mean reciprocal rank | Average of one divided by the true breed’s rank. A correct first choice contributes 1, a second choice contributes 0.5. |
| Log loss | Mean negative natural logarithm of the probability assigned to the true class. Confident errors are costly. |
| Brier score | Mean per image of the sum of squared differences between all 73 probabilities and the one-hot label, without dividing by the class count. Range 0–2. |
| Expected calibration error (ECE) | Mean absolute difference between bucket accuracy and confidence, weighted by the number of photos in each of 10 equal-width buckets. |
| Coverage and review | Coverage is the fraction at or above the confidence threshold. Errors caught divides flagged errors by all errors. Flagged error rate divides flagged errors by all flagged predictions. |
| Percent vs pp | A change from 92.37% to 96.19% is about 3.81 percentage points using the unrounded counts. The relative drop in errors from 82 to 41 is 50%. |

## Sources and reproducibility

- **Original run.** The [original notebook with saved output](../../train_image_model_full.ipynb) contains the seven-epoch log for `astral-wave-13`. The [copy in the training folder](https://github.com/chrismontes22/static_dog_breed_id/blob/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/notebooks/original.ipynb) preserves the code with outputs cleared. The seven epochs are also available as a [CSV](measurements/original_epochs_percent.csv).
- **Training exports.** [V1](https://github.com/chrismontes22/static_dog_breed_id/tree/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/runs/v1) and [V2](https://github.com/chrismontes22/static_dog_breed_id/tree/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/runs/v2) at Git revision `ff0bac388317` contain the split manifests, settings, learning curves, predictions, full probabilities, confusion matrices and classifier weights. [Notebook code](https://github.com/chrismontes22/static_dog_breed_id/tree/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/notebooks) and [review worksheet](https://github.com/chrismontes22/static_dog_breed_id/blob/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/docs/dog-breed-review-84.pdf) document the workflow.
- **Archived website model.** [Old Space revision](https://huggingface.co/spaces/chrismontes/dog_image_classifier_backend/tree/b5035429f040bd670948c78659d7a810357758d4) contains the ONNX graph, external weights, 73 labels and image processing. The graph identifies a torchvision ResNet. Both files matched their SHA‑256 pointers. The CPU replay used ONNX Runtime 1.32.0 and the former backend’s RGB conversion, bilinear 224 × 224 resize, normalization and softmax. No earlier website score was assumed.
- **Current model.** [V2 Space revision](https://huggingface.co/spaces/chrismontes/dog_image_classifier_backend/tree/75ddd785390545861d7b66d121194a6bd1f3a4f9) uses [the learned head](https://github.com/chrismontes22/static_dog_breed_id/blob/ff0bac3883173feabc6de837a5f2f3ac30bfe0f2/training/runs/v2/breed_head.pt). The full-precision check ran the local probability function with bfloat16 disabled. This was a local replay of the model code, separate from any HTTP or browser benchmark.
- **Recalculation.** All V1 and V2 test labels and class orders matched their manifests. Both full probability matrices reproduced the saved top choices, 73 × 73 confusion matrices and reported aggregate scores. The shared comparison matched paths and labels before scoring. The image inventory was verified against the ZIP byte by byte. The source dataset and the fitted weights were left unchanged.
- **Environment.** The saved run settings list PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, timm 1.0.32, Python 3.12.14 and OpenCV 5.1.0 for the V2 audit. The saved training and timing outputs were used for training durations. The full-precision inference timings were measured during this replay.

<details>
<summary>File fingerprints · SHA-256</summary>

| File | SHA-256 |
| --- | --- |
| Source Data.zip | `4fba25eeabbe5c350ca6e3f6a67c6541af524b4502e89620c1a7874426a62c9f` |
| Original notebook with output | `5773130ef5beaedb1b8bd9dde96f329d4f0cdc83631ed9efded496b171c06e94` |
| V1 manifest | `9f9f8283941af62eea63a6f8b4a9eeba5fe1ab07e01e77b56da9042dd994ced3` |
| V2 manifest | `a44aa8a1d2be194a691f48b6b631bfac395ba88aae08837068ef9e85f8819dd8` |
| V1 head | `0220cb8b762f8f11d0ab6a4e54b2d3babee34da312e5fc4f894cb2d93c968040` |
| V2 head | `58a8065021f019c36304e92d1c67afd9397badf44e2965482871d4da4eaf36f4` |
| Old graph | `98340231ca13be320cb38d520d6990530e5f0f2a771997dc38ed4a8b019f04dd` |
| Old weights | `d0597e85b1b373d5e0eabbb9629d33dd68bdd8bb9895912ce8d568ba6bafee65` |
| DINOv2 | `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081` |
| B0 | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |

</details>

**Companion files.** [Browse the measurement files](measurements/) for the counts, predictions and all 73 probabilities per shared photo. Percentages are rounded for display and changes use unrounded values where available.
