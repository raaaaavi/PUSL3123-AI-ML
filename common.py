# shared code for all four exercises: data split, training loop, evaluation and plots
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay

# the notebooks are inside the Ex folders, so this is the data/ folder in the repo root
DATA_DIR = "../data"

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


def get_dataloaders(batch_size=128, train_transforms=None):
    # the 50,000 official training images, loaded without any transform first
    full_train = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    labels = np.array(full_train.targets)

    # 45,000 train / 5,000 validation, stratified so every class has 500 val images
    train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=5000,
                                          stratify=labels, random_state=42)

    # mean and std of each colour channel, using only the 45,000 training images
    mean, std = [], []
    for c in range(3):
        channel = full_train.data[train_idx, :, :, c] / 255.0
        mean.append(float(channel.mean()))
        std.append(float(channel.std()))

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if train_transforms is None:
        train_tf = test_tf
    else:
        # augmentation (Ex3) is only used on the training images
        train_tf = transforms.Compose(train_transforms + [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    train_set = Subset(datasets.CIFAR10(DATA_DIR, train=True, transform=train_tf), train_idx)
    val_set = Subset(datasets.CIFAR10(DATA_DIR, train=True, transform=test_tf), val_idx)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)

    # the same 45,000 training images,
    # used to measure the final training accuracy
    train_eval_set = Subset(datasets.CIFAR10(DATA_DIR, train=True, transform=test_tf), train_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    train_eval_loader = DataLoader(train_eval_set, batch_size=batch_size)

    return train_loader, val_loader, test_loader, train_eval_loader


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    if np.isnan(avg_loss):
        raise ValueError("Training loss is NaN - try a smaller learning rate")
    return avg_loss, 100 * correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100 * correct / total


def train_model(model, train_loader, val_loader, device, epochs=30, lr=0.001):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:2d}/{epochs} | train loss {train_loss:.3f}, acc {train_acc:.2f}% "
                  f"| val loss {val_loss:.3f}, acc {val_acc:.2f}%")

    history["train_time_s"] = time.time() - start
    return history


def run_experiment(build_model, loaders, device, exercise, experiment, variant,
                   seeds=(0, 1, 2), epochs=30, lr=0.001):
    # trains a new model for every seed, then tests it once on the test set
    train_loader, val_loader, test_loader, train_eval_loader = loaders
    loss_fn = nn.CrossEntropyLoss()
    rows, histories, models = [], [], []

    for seed in seeds:
        print(f"\n{variant} - seed {seed}")
        set_seed(seed)
        model = build_model().to(device)
        hist = train_model(model, train_loader, val_loader, device, epochs, lr)

        # final train accuracy on images without augmentation
        # so it can be compared fairly with the test accuracy
        train_loss, train_acc = evaluate(model, train_eval_loader, loss_fn, device)
        test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
        best_epoch = np.argmax(hist["val_acc"]) + 1

        rows.append({
            "exercise": exercise,
            "experiment": experiment,
            "variant": variant,
            "seed": seed,
            "epochs": epochs,
            "train_loss": train_loss,
            "val_loss": hist["val_loss"][-1],
            "train_acc": train_acc,
            "val_acc": hist["val_acc"][-1],
            "test_acc": test_acc,
            "params": count_params(model),
            "train_time_s": round(hist["train_time_s"], 1),
            "notes": f"{device}, best val acc {max(hist['val_acc']):.2f}% at epoch {best_epoch}",
        })
        histories.append({"variant": variant, "seed": seed, **hist})
        models.append(model)

    return pd.DataFrame(rows), histories, models


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_labels, all_preds = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels)
    return torch.cat(all_labels), torch.cat(all_preds)


def summarise(results, cols):
    # mean and standard deviation over the seeds for each variant
    return results.groupby("variant", sort=False)[list(cols)].agg(["mean", "std"]).round(2)


def save_histories(histories, path):
    # one row per epoch, so the curves can be redrawn later without retraining
    rows = []
    for h in histories:
        for i in range(len(h["train_loss"])):
            rows.append({"variant": h["variant"], "seed": h["seed"], "epoch": i + 1,
                         "train_loss": h["train_loss"][i], "train_acc": h["train_acc"][i],
                         "val_loss": h["val_loss"][i], "val_acc": h["val_acc"][i]})
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_loss_curves(histories, title, save_path):
    train = np.array([h["train_loss"] for h in histories])
    val = np.array([h["val_loss"] for h in histories])
    epochs = range(1, train.shape[1] + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train.mean(axis=0), label="Training loss")
    plt.fill_between(epochs, train.mean(axis=0) - train.std(axis=0),
                     train.mean(axis=0) + train.std(axis=0), alpha=0.2)
    plt.plot(epochs, val.mean(axis=0), label="Validation loss")
    plt.fill_between(epochs, val.mean(axis=0) - val.std(axis=0),
                     val.mean(axis=0) + val.std(axis=0), alpha=0.2)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASSES,
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", xticks_rotation=45,
                                            colorbar=False, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
