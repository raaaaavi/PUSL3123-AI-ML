import random
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets
from sklearn.model_selection import train_test_split


DATA_DIR = Path(__file__).resolve().parent / "data"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  

def load_cifar10(val_size=5000, split_seed=42):
    train_set = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True)

    # (N, 32, 32, 3) numpy array -> (N, 3, 32, 32) tensor, as PyTorch expects
    X = torch.from_numpy(train_set.data).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(train_set.targets)

    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=val_size,
        stratify=y.numpy(), random_state=split_seed)

    X_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).contiguous()
    y_test = torch.tensor(test_set.targets)

    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X_test, y_test)


def compute_mean_std(X_train):
    X = X_train.float() / 255.0
    return X.mean(dim=(0, 2, 3)), X.std(dim=(0, 2, 3))