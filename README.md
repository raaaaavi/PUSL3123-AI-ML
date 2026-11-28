# PUSL3123 AI and Machine Learning - Assignment 1 (Set Exercises)

This is our group's code for the four set exercises. We train an MLP and a few CNNs on CIFAR-10 and compare how the type of network, regularisation, data augmentation and the size of the model affect the results.

## Group members

| Name | Student ID |
|---|---|
| Poththage Fernando | 10965499 |
| Yommeregna Silva | 10965616 |
| Hewa Vithanayaka | 10965631 |
| Tharushi Diyana | 10965646 |

## What is in the folder

```
PUSL3123-assignment1/
├── Ex1_MLP/
│   ├── Ex1_MLP.ipynb
│   ├── results/               # CSV results for every run
│   └── figures/               # graphs we used in the report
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
│   ├── EXPERIMENT_CONFIG.md   # the settings we kept the same in every exercise
│   └── CONTRIBUTIONS.md       # who did which part
├── common.py                  # data loading, training and evaluation code shared by the notebooks
├── requirements.txt
└── README.md
```

Each exercise has its own notebook. The results and figures from our full runs are already saved in the `results/` and `figures/` folders, so the notebooks can be read without running them again.

## Setting it up

We used Python 3.14.0. You also need around 1 GB of free disk space for CIFAR-10. A GPU is not needed, the code picks CUDA, Apple MPS or the CPU depending on what the machine has.

```bash
# unzip the code (or clone the GitHub repo instead)
unzip PUSL3123_A1_source_code.zip -d PUSL3123-assignment1
cd PUSL3123-assignment1

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebooks

```bash
jupyter notebook
```

Open a notebook from inside its exercise folder and use Kernel > Restart & Run All. The first time, CIFAR-10 is downloaded into `data/`.

A few things to keep in mind:
- The notebooks import `common.py` from the parent folder, so don't move the files around.
- Ex2 reads the Ex1 results from `Ex1_MLP/results/` to compare the MLP and the CNN. If you run Ex1 again, do it before Ex2.
- Ex3 and Ex4 use the Ex2 CNN results in `Ex2_CNN/results/` as their baseline (in Ex4 it is the medium width and also the medium depth). If you run Ex2 again, do it before Ex3 and Ex4.
- If you only want to check that a notebook runs, change the settings cell to `SEEDS = (0,)` and `EPOCHS = 1`. That only takes a few minutes. Put them back to `(0, 1, 2)` and `30` to get the results in the report.
- `data/` and saved model files (`.pt`) are ignored by git, so they are not included.

## How long the full runs take

These are the times for a full run (3 seeds, 30 epochs each) on our MacBook Air M1 with 8 GB RAM, using the MPS GPU:

| Notebook | Time |
|---|---|
| Ex1_MLP | about 10 min |
| Ex2_CNN | about 16 min |
| Ex3_Regularisation | about 1 hour |
| Ex4_Width_Depth | about 72 min |

On a CPU only it will take a lot longer. Because we fix the seeds, running again on the same machine gives the same numbers. GPU calculations are not completely deterministic though, so on a different computer or with different library versions the numbers may be a little different.

## If something goes wrong

**`CERTIFICATE_VERIFY_FAILED` while downloading CIFAR-10 on a Mac**
The python.org installer does not use the macOS certificates by default. Run this once in the terminal (use your own Python version instead of 3.14), then restart the kernel:

    open "/Applications/Python 3.14/Install Certificates.command"

If the download still fails, get "CIFAR-10 python version" from https://www.cs.toronto.edu/~kriz/cifar.html and put the `cifar-10-python.tar.gz` file (do not extract it) in the `data/` folder.

**`ModuleNotFoundError: No module named 'common'`**
The notebook has to be started from its own folder (for example `Ex1_MLP/`), not from the main folder.

## Settings used in every exercise

To make the comparisons fair, all four exercises use the same settings. `docs/EXPERIMENT_CONFIG.md` has more detail.

| Setting | Value |
|---|---|
| Training set | 45,000 of the 50,000 official training images |
| Validation set | the remaining 5,000 images (stratified split with a fixed seed), used to choose settings and for the loss curves |
| Test set | the official 10,000 test images, only used for the final results |
| Pre-processing | convert to a tensor and normalise each colour channel with the mean and std of the 45,000 training images |
| Loss | cross-entropy |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | 30, no early stopping |
| Seeds | 0, 1 and 2 (results are given as mean ± std) |

In Ex3 and Ex4 only one thing is changed at a time, and the result is compared with the Ex2 CNN as it is.

## The exercises

**Ex1 - MLP:** a fully connected network with three trainable layers that takes the flattened images as input. We report the training, validation and test results and plot the training and validation loss.

**Ex2 - CNN:** a CNN with three trainable layers, trained on the same split with the same settings as the MLP. We compare the two on accuracy, loss and number of parameters.

**Ex3 - Regularisation:** we add dropout and data augmentation to the Ex2 CNN, first one at a time and then together, and compare training accuracy, test accuracy and the gap between them.

**Ex4 - Width and depth:** we try three widths (fewer or more kernels per layer) and three depths (one, two or three conv layers). For all six models we record validation accuracy, training loss, number of parameters and training time.

## What we hand in

1. The report as a PDF (up to 3,000 words). It covers the four exercises in order and has the individual contributions at the start, a conclusion and references.
2. This code as a ZIP file: the four notebooks with their results and figures, `common.py`, `requirements.txt`, the `docs/` folder and this README.

## How we worked

- We used the settings in `docs/EXPERIMENT_CONFIG.md` for every experiment.
- The test set was only used for the final results, never to tune anything or pick a model.
- Ex3 and Ex4 reuse the Ex2 CNN as the baseline. Each of these notebooks checks the number of parameters to make sure it really is the same model.
- We tested every part with 1 seed and 1 epoch first, and then did the full run with Restart & Run All.
- Every step was committed to GitHub with a short message, and `docs/CONTRIBUTIONS.md` lists who did what.
