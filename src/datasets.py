from typing import Tuple
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from .config import (
    IMAGENET_VAL_DIR,
    IMAGENETV2_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
)

def imagenet_transforms():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

def get_imagenet_val_dataset(root: str = IMAGENET_VAL_DIR):
    """
    Returns a torchvision ImageFolder for ImageNet validation subset.
    """
    tfm = imagenet_transforms()
    ds = datasets.ImageFolder(root=root, transform=tfm)
    return ds

def split_calib_eval(
    dataset,
    n_calib: int,
    n_eval: int,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Split a dataset into calibration and evaluation subsets, return dataloaders.
    """
    total = len(dataset)
    n_calib = min(n_calib, total)
    n_eval = min(n_eval, total - n_calib)
    n_rest = total - n_calib - n_eval

    calib_ds, eval_ds, _ = random_split(
        dataset,
        [n_calib, n_eval, n_rest],
        generator=torch.Generator().manual_seed(seed),
    )

    calib_loader = DataLoader(
        calib_ds,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=False,
        num_workers=DEFAULT_NUM_WORKERS,
        pin_memory=True,
    )

    eval_loader = DataLoader(
        eval_ds,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=False,
        num_workers=DEFAULT_NUM_WORKERS,
        pin_memory=True,
    )

    return calib_loader, eval_loader

def get_imagenet_val_loaders(
    root: str = IMAGENET_VAL_DIR,
    n_calib: int = 20_000,
    n_eval: int = 20_000,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    ds = get_imagenet_val_dataset(root)
    return split_calib_eval(ds, n_calib=n_calib, n_eval=n_eval, seed=seed)

def get_imagenetv2_dataset(root: str = IMAGENETV2_DIR):
    """
    Assumes ImageNet-V2 is structured as an ImageFolder with class subdirs.
    If your dataset is in a different format, adapt this.
    """
    tfm = imagenet_transforms()
    ds = datasets.ImageFolder(root=root, transform=tfm)
    return ds

def get_imagenetv2_loaders(
    root: str = IMAGENETV2_DIR,
    n_calib: int = 5_000,
    n_eval: int = 5_000,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    ds = get_imagenetv2_dataset(root)
    return split_calib_eval(ds, n_calib=n_calib, n_eval=n_eval, seed=seed)

import torch

def logits_from_loader(model, loader, device) -> Tuple["np.ndarray", "np.ndarray"]:
    """
    Run a model on a DataLoader and return (logits, labels) as numpy arrays.
    """
    import numpy as np
    import torch.nn.functional as F
    from tqdm import tqdm

    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Infer", leave=False):
            x = x.to(device)
            logits = model(x)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_logits, all_labels
