# PUSL3123 AI and Machine Learning - Assignment 1 (Set Exercises)

Group coursework for PUSL3123. We train an MLP and several CNNs on the CIFAR-10 dataset and look at how the network architecture, regularisation, data augmentation and model size change the classification results.

## Group members

| Name | Student ID |
|---|---|
| Poththage Fernando | 10965499 |
| Yommeregna Silva | 10965616 |
| Hewa Vithanayaka | 10965631 |
| Tharushi Diyana | 10965646 |

## Folder structure

```
PUSL3123-assignment1/
├── Ex1_MLP/
│   ├── Ex1_MLP.ipynb
│   ├── results/               # CSV files with the results of each run
│   └── figures/               # plots used in the report
├── Ex2_CNN/
│   ├── Ex2_CNN.ipynb
│   ├── results/
│   └── figures/
├── Ex3_Regularisation/
│   ├── Ex3_Regularisation.ipynb
│   ├── results/
│   └── figures/
├── Ex4_Width_Depth/
│   ├── Ex4_Width_Depth.ipynb
│   ├── results/
│   └── figures/
├── docs/
│   ├── EXPERIMENT_CONFIG.md   # settings used in all experiments
│   └── CONTRIBUTIONS.md       # who did what
├── common.py                  # data loading, training and evaluation code used by all notebooks
├── requirements.txt
└── README.md
```

## Setup

You need Python 3.14 (we used 3.14.0) and about 1 GB of free space for CIFAR-10. A GPU is not required. The code uses CUDA, Apple MPS or the CPU, whichever is available.

```bash
# unzip the submitted code (or clone the GitHub repo)
unzip PUSL3123_A1_source_code.zip -d PUSL3123-assignment1
cd PUSL3123-assignment1

python3 -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebooks

```bash
jupyter notebook
```

Open the notebook inside its exercise folder and run it from top to bottom (Kernel > Restart & Run All). CIFAR-10 is downloaded to `data/` the first time.

Things to know:
- The notebooks import `common.py` from the folder above, so keep the folder structure as it is.
- Ex2 compares the CNN with the MLP using the Ex1 results in `Ex1_MLP/results/`. These files are included, but if you re-run Ex1, run it before Ex2.
- Ex3 uses the Ex2 results in `Ex2_CNN/results/` as its baseline, so if you re-run Ex2, run it before Ex3.
- The `data/` folder and model files (`.pt`) are in `.gitignore`, so they are not in the repo.

## Troubleshooting

**`CERTIFICATE_VERIFY_FAILED` when downloading CIFAR-10 (macOS)**
Python from python.org does not use the macOS certificates by default. Run this once in the terminal (change 3.14 to your Python version) and restart the kernel:

    open "/Applications/Python 3.14/Install Certificates.command"

If it still fails, download "CIFAR-10 python version" from https://www.cs.toronto.edu/~kriz/cifar.html and put `cifar-10-python.tar.gz` (not extracted) in the `data/` folder.

**`ModuleNotFoundError: No module named 'common'`**
Run the notebook from inside its own folder (for example `Ex1_MLP/`), not from the repo root.

## Experiment settings

All experiments use the same settings so the results can be compared fairly. More detail is in `docs/EXPERIMENT_CONFIG.md`.

| Setting | Value |
|---|---|
| Training set | 45,000 images (taken from the 50,000 official training images) |
| Validation set | the other 5,000 images (stratified split, fixed seed), used for model selection and loss curves |
| Test set | the official 10,000 test images, only used for the final evaluation |
| Pre-processing | convert to tensor, then normalise each channel with the mean and std of the 45,000 training images |
| Loss | cross-entropy |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | 30 (no early stopping) |
| Seeds | 0, 1, 2 (we report mean ± std) |

In Ex3 and Ex4 we change only one thing at a time and compare it with the unchanged Ex2 CNN.

## Exercises

**Ex1 - MLP:** a fully connected network with three trainable layers. The images are flattened before going into the network. We report training, validation and test results and the training and validation loss curves.

**Ex2 - CNN:** a CNN with three trainable layers, trained on the same data split with the same settings as Ex1. We compare it with the MLP on accuracy, loss and number of parameters.

**Ex3 - Regularisation:** starting from the Ex2 CNN, we test dropout and data augmentation separately and compare training accuracy, test accuracy and the gap between them.

**Ex4 - Width and depth:** three widths (more kernels per layer) and three depths (more layers). For each of the six models we record validation accuracy, training loss, number of parameters and training time.

## What we submit

1. The report (PDF, 3,000 words) covering the four exercises in order, with the individual contributions at the start, a conclusion and references.
2. This code as a ZIP: the four notebooks with their results and figures, `common.py`, `requirements.txt`, the `docs/` folder and this README.

## Notes for the group

- Don't use the test set for tuning, only for the final results.
- Use the settings in `docs/EXPERIMENT_CONFIG.md` for every experiment.
- Only work inside your own exercise folder. Pull before you start and push when you finish.
- Ex3 and Ex4 use the Ex2 CNN as the baseline, copy it exactly.
- Commit from your own GitHub account with a clear message (e.g. `Ex3: add dropout experiment`).
- Add a line to `docs/CONTRIBUTIONS.md` when you finish something.
- Don't delete code that didn't work, comment it out and keep it.
- Restart & Run All every notebook before submitting.
