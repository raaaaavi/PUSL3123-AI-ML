# PUSL3123 AI & Machine Learning – Assignment 1: Set Exercises

**Investigating how architecture, regularisation, data augmentation and model complexity affect image classification on CIFAR-10.**

---

## Group members

| Name | Student ID |
|---|---|
| Poththage Fernando | 10965499 |
| Yommeregna Silva | 10965616 |
| Hewa Vithanayaka | 10965631 |
| Tharushi Diyana | 10965646 |

---

## Repository structure

```
PUSL3123-assignment1/
├── Ex1_MLP/
│   ├── Ex1_MLP.ipynb
│   ├── results/            # CSV logs of every training run
│   └── figures/            # Loss and accuracy plots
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
│   ├── EXPERIMENT_CONFIG.md  
│   └── CONTRIBUTIONS.md       
├── common.py
├── requirements.txt
└── README.md
```

---
### Troubleshooting

**`CERTIFICATE_VERIFY_FAILED` when downloading CIFAR-10 (macOS)**
Python from python.org does not use the macOS certificates by default. Run this once in the terminal (change 3.14 to your Python version), then restart the kernel:

    open "/Applications/Python 3.14/Install Certificates.command"

If the download still fails, download "CIFAR-10 python version" from https://www.cs.toronto.edu/~kriz/cifar.html and put `cifar-10-python.tar.gz` (not extracted) in the `data/` folder in the repo root.

**`ModuleNotFoundError: No module named 'common'`**
Open and run the notebook from inside its own folder (e.g. `Ex1_MLP/`). The notebooks load `common.py` from the folder above.

---

## How to run

### Requirements

- Python 3.14 (tested with Python 3.14.0)
- About 1 GB of free disk space for CIFAR-10
- A GPU is recommended but not required. The notebooks automatically use CUDA (NVIDIA), MPS (Apple Silicon) or CPU, whichever is available.

### Installation

```bash
git clone https://github.com/raaaaavi/PUSL3123-AI-ML.git
cd PUSL3123-AI-ML

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running a notebook

```bash
jupyter notebook
```

Open any exercise folder and run the notebook from top to bottom (**Kernel → Restart & Run All**). CIFAR-10 is downloaded automatically to `data/` on the first run.

**Google Colab:** upload the notebook, set **Runtime → Change runtime type → GPU**, and run all cells. No other setup is needed.

Don't push the `data/` folder or model files (`.pt`) – they are listed in `.gitignore`.

---

## Experimental protocol

To make the comparisons between models fair, every experiment follows the same rules. The full settings are in [`docs/EXPERIMENT_CONFIG.md`](docs/EXPERIMENT_CONFIG.md).

| Setting | Value |
|---|---|
| Training set | 45,000 images (from the official 50,000 training images) |
| Validation set | 5,000 images, stratified, fixed seed – used for model selection and loss curves |
| Test set | Official 10,000 images – **used only for final evaluation, never for training or tuning** |
| Pre-processing | Conversion to tensor, then per-channel normalisation with the mean and std of the 45,000 training images |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 30 (no early stopping) |
| Loss function | Cross-entropy |
| Random seeds | 0, 1, 2 (results reported as mean ± standard deviation) |

**Controlled experiments:** in Ex3 and Ex4 only one factor is changed at a time, compared against the unchanged Ex2 baseline.

---

## Exercises

### Ex1 – Multi-Layer Perceptron
A fully connected network with three trainable layers. Images are flattened into vectors before being passed to the network. We report training, validation and test performance, together with training and validation loss curves.

### Ex2 – Convolutional Neural Network
A CNN with three trainable layers, trained with the same data partitions and settings as Ex1. We compare the MLP and CNN on accuracy, loss and number of parameters, and discuss how convolution helps the network learn image features.

### Ex3 – Regularisation and generalisation
Using the Ex2 CNN as the baseline, we test two techniques independently:
- **Dropout** added to the CNN
- **Data augmentation** applied to the training images

For each one we compare training accuracy, test accuracy and the gap between them.

### Ex4 – Width and depth
- **Width:** three versions with an increasing number of kernels per layer
- **Depth:** three versions with an increasing number of layers

For all six variations we record validation accuracy, training loss, number of trainable parameters and training time.

---

## What we submit

1. **Experimental report** – PDF, 3,000 words, covering all four exercises in order, with the Individual Contributions section at the start, a conclusion and references
2. **Source code** – ZIP containing the four exercise notebooks, `common.py`, `requirements.txt`, the `docs/` folder and this README




---

## Notes for the group

- Don't use the test set for tuning. Only for final results.
- Use the same settings from `docs/EXPERIMENT_CONFIG.md` for every experiment.
- Only work inside your own exercise folder. Pull before you start, push when you finish.
- Ex3 and Ex4 use the same baseline CNN from Ex2 – copy it exactly.
- Commit from your own GitHub account with clear messages (e.g. `Ex3: add dropout experiment`).
- Add a line to `docs/CONTRIBUTIONS.md` every time you finish something.
- Don't delete code that didn't work – comment it and keep it.
- Run every notebook from the start (**Restart & Run All**) before submitting.
