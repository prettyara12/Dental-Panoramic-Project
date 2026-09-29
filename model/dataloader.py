# ============================================================
# model/dataloader.py
# Factory function untuk membuat DataLoader train/val/test.
# ============================================================

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Dict

from model.dataset import DentalDataset, collate_fn


def create_dataloader(
    images_dir: str,
    labels_dir: str,
    img_size: int = 640,
    batch_size: int = 16,
    mode: str = "train",
    num_workers: int = 4,
    pin_memory: bool = True,
    augmentation_config: Optional[dict] = None,
    drop_last: bool = False,
) -> DataLoader:
    """
    Buat DataLoader untuk satu split (train, val, atau test).

    Args:
        images_dir: Path ke direktori citra.
        labels_dir: Path ke direktori label.
        img_size: Ukuran target citra (default 640).
        batch_size: Ukuran batch (default 16).
        mode: "train" (shuffle + augmentasi), "val", atau "test" (tanpa shuffle).
        num_workers: Jumlah worker untuk data loading paralel.
        pin_memory: Pin memory untuk transfer GPU lebih cepat.
        augmentation_config: Konfigurasi augmentasi kustom.
        drop_last: Drop batch terakhir jika tidak penuh (berguna untuk training).

    Returns:
        PyTorch DataLoader yang siap digunakan.
    """
    dataset = DentalDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        img_size=img_size,
        mode=mode,
        augmentation_config=augmentation_config,
    )

    shuffle = mode == "train"

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=drop_last and mode == "train",
        persistent_workers=num_workers > 0,
    )

    return loader


def create_all_dataloaders(
    splits_dir: str,
    img_size: int = 640,
    batch_size: int = 16,
    num_workers: int = 4,
    augmentation_config: Optional[dict] = None,
) -> Dict[str, DataLoader]:
    """
    Buat DataLoader untuk semua split (train, val, test) sekaligus.

    Struktur direktori yang diharapkan:
        splits_dir/
            train/
                images/
                labels/
            val/
                images/
                labels/
            test/
                images/
                labels/

    Args:
        splits_dir: Path ke root direktori splits.
        img_size: Ukuran target citra.
        batch_size: Ukuran batch.
        num_workers: Jumlah worker paralel.
        augmentation_config: Konfigurasi augmentasi kustom.

    Returns:
        Dictionary {"train": DataLoader, "val": DataLoader, "test": DataLoader}.
    """
    splits_dir = Path(splits_dir)

    dataloaders = {}

    for split in ["train", "val", "test"]:
        images_dir = splits_dir / split / "images"
        labels_dir = splits_dir / split / "labels"

        if not images_dir.exists():
            print(f"[WARNING] Direktori tidak ditemukan: {images_dir}, skip {split}")
            continue

        dataloaders[split] = create_dataloader(
            images_dir=str(images_dir),
            labels_dir=str(labels_dir),
            img_size=img_size,
            batch_size=batch_size,
            mode=split if split != "test" else "val",  # test = no augmentation
            num_workers=num_workers,
            augmentation_config=augmentation_config,
            drop_last=(split == "train"),
        )

        print(
            f"[INFO] {split:5s} loader: "
            f"{len(dataloaders[split].dataset)} samples, "
            f"{len(dataloaders[split])} batches (batch_size={batch_size})"
        )

    return dataloaders


if __name__ == "__main__":
    import sys

    print("=== DataLoader Factory ===")
    print("Penggunaan:")
    print("  from model.dataloader import create_all_dataloaders")
    print()
    print('  loaders = create_all_dataloaders("dataset/splits",')
    print("                                   img_size=640,")
    print("                                   batch_size=16)")
    print()
    print("  for batch in loaders['train']:")
    print("      images = batch['images']       # (B, 3, 640, 640)")
    print("      targets = batch['targets']     # (N, 6) [batch_idx, cls, x, y, w, h]")
    print("      break")
