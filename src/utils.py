import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def pick_device(cfg_device):
    cfg_device = cfg_device.lower()
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Config requested CUDA but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if cfg_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Config requested MPS but torch.backends.mps.is_available() is False")
        return torch.device("mps")
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_mnist_loaders(cfg):
    bs = int(cfg["data"]["batch_size"])
    root = cfg["data"]["root"]
    mean = cfg["data"]["normalize"]["mean"]
    std = cfg["data"]["normalize"]["std"]

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dataset = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    val_dataset = datasets.MNIST(root=root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False)

    return train_loader, val_loader
