# Experiment Settings - Assignment 1 (CIFAR-10)


## 1. Data

| Setting | Value |
|---|---|
| Dataset | `torchvision.datasets.CIFAR10`, downloaded to `data/` |
| Train / validation split | 45,000 / 5,000 from the official 50,000 training images |
| Split method | Stratified (500 images per class in validation) |
| Split seed | 42 - the same split for every exercise |
| Test set | Official 10,000 images - only for final evaluation, never for training, tuning or choosing a model |
| Normalisation | Per-channel mean and std computed from the 45,000 training images only (in `common.py`) |
| Data augmentation | None, except in the Ex3 augmentation experiment - and then only on the training set, never on validation or test |

## 2. Training

| Setting | Value |
|---|---|
| Batch size | 128 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Epochs | 30 (fixed - no early stopping, so every model trains for the same time) |
| Loss function | CrossEntropyLoss |
| Seeds | 0, 1, 2 - every experiment runs 3 times; report mean ± std |
| Device | Auto-select: CUDA, then MPS, then CPU. Ex4 can run on a Colab GPU (upload the whole repo folder, not only the notebook) |

## 3. What to record for every run

Every run adds one row to the exercise's `results/` CSV file. Use these columns, in this order:

`exercise, experiment, variant, seed, epochs, train_loss, val_loss, train_acc, val_acc, test_acc, params, train_time_s, notes`

- `train_acc`, `val_acc`, `test_acc` as percentages (e.g. 54.32)
- `params` = number of trainable parameters
- `train_time_s` = total training time in seconds
- Also save the loss and accuracy for every epoch, so we can draw learning curves

## 4. What each exercise must report

| Exercise | Owner(s) | Must report |
|---|---|---|
| Ex1 - MLP | Ravindu | Train / val / test accuracy, train vs val loss plot, parameter count |
| Ex2 - CNN | Ravindu, Chamoth | Same as Ex1 + comparison table MLP vs CNN (accuracy, loss, parameters) |
| Ex3 - Regularisation | Poodithya (dropout), Ravindu (augmentation) | Train acc, test acc and the gap for baseline vs dropout vs augmentation |
| Ex4 - Width & depth | Divya (width), Chamoth (depth) | Val acc, train loss, parameters and training time for all 6 variations |

Ex2 baseline CNN: Ex3 and Ex4 must use the exact same baseline CNN as Ex2. Chamoth pushes it first; everyone copies it from there.

## 5. Graphs and tables

- Use matplotlib. Line plots use figure size `(8, 5)`; bigger plots (confusion matrix, side-by-side comparisons) can be larger
- Every graph has a title, axis labels with units, and a legend when there is more than one line
- Save as PNG at 300 dpi in the exercise's `figures/` folder
- File names: `ex<number>_<what>.png` - e.g. `ex1_loss_curves.png`, `ex3_gap_comparison.png`
- Show accuracy to 2 decimal places, written as mean ± std (e.g. 54.32 ± 0.41)

## 6. Rules

1. Change one thing at a time compared to the baseline.
2. Never look at the test set before the final evaluation.
3. Notebooks must run from top to bottom with Restart & Run All without errors.
4. Keep failed attempts - comment them instead of deleting.
5. `git pull` before you start, commit and push when you finish.
