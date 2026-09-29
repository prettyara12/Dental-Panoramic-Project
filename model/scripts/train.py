# ============================================================
# model/scripts/train.py
# Training script untuk YOLOv8-ResNet.
# Mendukung: AMP, cosine annealing, warmup, early stopping,
#            checkpoint saving, resume training.
# ============================================================

import sys
import time
import argparse
import yaml
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import (
    SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
    LEARNING_RATE, WEIGHT_DECAY, MOMENTUM, EPOCHS,
    WARMUP_EPOCHS, PATIENCE,
    NUM_CLASSES, CLASS_NAMES,
    AUGMENTATION,
)
from model.yolov8_resnet import build_model, build_model_from_config
from model.loss import YOLOv8Loss
from model.dataloader import create_all_dataloaders


class Trainer:
    """
    Training engine untuk YOLOv8-ResNet.

    Fitur:
    - Mixed Precision Training (AMP)
    - Cosine Annealing LR Scheduler dengan Linear Warmup
    - Early Stopping berdasarkan validation loss
    - Checkpoint saving (best + last)
    - Training logging ke console dan file
    - Resume from checkpoint

    Args:
        model: YOLOv8ResNet model.
        train_loader: DataLoader training.
        val_loader: DataLoader validation.
        device: Device (cuda/cpu).
        config: Dictionary konfigurasi training.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device: torch.device,
        config: dict,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config

        # Training params
        self.epochs = config.get("epochs", EPOCHS)
        self.warmup_epochs = config.get("warmup_epochs", WARMUP_EPOCHS)
        self.patience = config.get("patience", PATIENCE)

        # Optimizer: SGD
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=config.get("learning_rate", LEARNING_RATE),
            momentum=config.get("momentum", MOMENTUM),
            weight_decay=config.get("weight_decay", WEIGHT_DECAY),
            nesterov=True,
        )

        # Scheduler: Cosine Annealing
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs - self.warmup_epochs,
            eta_min=config.get("learning_rate", LEARNING_RATE) * 0.01,
        )

        # Loss function
        self.loss_fn = YOLOv8Loss(
            num_classes=config.get("num_classes", NUM_CLASSES),
            reg_max=config.get("reg_max", 16),
            box_weight=config.get("box_weight", 7.5),
            cls_weight=config.get("cls_weight", 0.5),
            dfl_weight=config.get("dfl_weight", 1.5),
        )

        # AMP (Mixed Precision)
        self.use_amp = device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # Tracking
        self.best_val_loss = float("inf")
        self.epochs_without_improve = 0
        self.start_epoch = 0
        self.history = []

        # Directories
        self.checkpoint_dir = CHECKPOINTS_DIR
        self.results_dir = RESULTS_DIR
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _warmup_lr(self, epoch: int, batch_idx: int, num_batches: int):
        """Linear warmup learning rate."""
        if epoch >= self.warmup_epochs:
            return

        warmup_iters = self.warmup_epochs * num_batches
        current_iter = epoch * num_batches + batch_idx
        lr_scale = current_iter / max(warmup_iters, 1)

        for pg in self.optimizer.param_groups:
            pg["lr"] = self.config.get("learning_rate", LEARNING_RATE) * lr_scale

    def train_one_epoch(self, epoch: int) -> dict:
        """Jalankan satu epoch training."""
        self.model.train()
        total_loss = 0.0
        loss_items = {"box": 0.0, "cls": 0.0, "dfl": 0.0}
        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            # Warmup
            self._warmup_lr(epoch, batch_idx, num_batches)

            images = batch["images"].to(self.device)
            targets = batch["targets"].to(self.device)

            # Forward
            self.optimizer.zero_grad()

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                cls_scores, bbox_preds, raw_regs = self.model(images)
                loss, loss_dict = self.loss_fn(
                    cls_scores, bbox_preds, raw_regs, targets
                )

            # Backward
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Accumulate
            total_loss += loss.item()
            for k in loss_items:
                loss_items[k] += loss_dict[k].item()

            # Progress log
            if (batch_idx + 1) % max(1, num_batches // 5) == 0:
                avg_loss = total_loss / (batch_idx + 1)
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch+1}/{self.epochs} "
                    f"[{batch_idx+1}/{num_batches}] "
                    f"loss={avg_loss:.4f} "
                    f"box={loss_items['box']/(batch_idx+1):.4f} "
                    f"cls={loss_items['cls']/(batch_idx+1):.4f} "
                    f"dfl={loss_items['dfl']/(batch_idx+1):.4f} "
                    f"lr={lr:.6f}"
                )

        # Average
        avg = {k: v / num_batches for k, v in loss_items.items()}
        avg["total"] = total_loss / num_batches

        return avg

    @torch.no_grad()
    def validate(self) -> dict:
        """Jalankan validasi."""
        self.model.eval()
        total_loss = 0.0
        loss_items = {"box": 0.0, "cls": 0.0, "dfl": 0.0}
        num_batches = len(self.val_loader)

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            targets = batch["targets"].to(self.device)

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                cls_scores, bbox_preds, raw_regs = self.model(images)
                loss, loss_dict = self.loss_fn(
                    cls_scores, bbox_preds, raw_regs, targets
                )

            total_loss += loss.item()
            for k in loss_items:
                loss_items[k] += loss_dict[k].item()

        avg = {k: v / max(num_batches, 1) for k, v in loss_items.items()}
        avg["total"] = total_loss / max(num_batches, 1)

        return avg

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Simpan checkpoint model."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "history": self.history,
        }

        # Save last
        last_path = self.checkpoint_dir / "last.pt"
        torch.save(state, last_path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(state, best_path)
            print(f"  ✓ Best model saved (val_loss={self.best_val_loss:.4f})")

    def load_checkpoint(self, path: str):
        """Resume training dari checkpoint."""
        print(f"Loading checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.best_val_loss = checkpoint["best_val_loss"]
        self.start_epoch = checkpoint["epoch"] + 1
        self.history = checkpoint.get("history", [])

        print(f"  Resumed from epoch {self.start_epoch}")

    def save_history(self):
        """Simpan training history ke JSON."""
        history_path = self.results_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def train(self):
        """Main training loop."""
        print("=" * 70)
        print("TRAINING — YOLOv8-ResNet")
        print("=" * 70)
        print(f"Device       : {self.device}")
        print(f"Epochs       : {self.epochs}")
        print(f"Warmup       : {self.warmup_epochs} epochs")
        print(f"Patience     : {self.patience}")
        print(f"AMP          : {self.use_amp}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches  : {len(self.val_loader)}")
        print(self.model.model_info())
        print("=" * 70)

        start_time = time.time()

        for epoch in range(self.start_epoch, self.epochs):
            epoch_start = time.time()

            # Train
            train_loss = self.train_one_epoch(epoch)

            # Update scheduler (setelah warmup)
            if epoch >= self.warmup_epochs:
                self.scheduler.step()

            # Validate
            val_loss = self.validate()

            epoch_time = time.time() - epoch_start

            # Log
            print(
                f"\nEpoch {epoch+1}/{self.epochs} ({epoch_time:.1f}s) — "
                f"train_loss={train_loss['total']:.4f} "
                f"val_loss={val_loss['total']:.4f} "
                f"lr={self.optimizer.param_groups[0]['lr']:.6f}"
            )

            # Record history
            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": self.optimizer.param_groups[0]["lr"],
                "time": epoch_time,
            }
            self.history.append(record)

            # Check best
            is_best = val_loss["total"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss["total"]
                self.epochs_without_improve = 0
            else:
                self.epochs_without_improve += 1

            # Save checkpoint
            self.save_checkpoint(epoch, is_best=is_best)

            # Early stopping
            if self.epochs_without_improve >= self.patience:
                print(f"\n⚠ Early stopping: {self.patience} epochs tanpa perbaikan")
                break

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"Training selesai dalam {total_time/60:.1f} menit")
        print(f"Best val loss: {self.best_val_loss:.4f}")
        print(f"Checkpoint: {self.checkpoint_dir}")

        # Save history
        self.save_history()


def main():
    parser = argparse.ArgumentParser(
        description="Training YOLOv8-ResNet untuk deteksi penyakit gigi"
    )
    parser.add_argument(
        "--backbone", type=str, default="resnet50",
        choices=["resnet18", "resnet34", "resnet50", "resnet101"],
        help="Varian backbone ResNet (default: resnet50)"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path ke file YAML konfigurasi model (override --backbone)"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help=f"Jumlah epoch (default: {EPOCHS})"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help=f"Ukuran batch (default: {BATCH_SIZE})"
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help=f"Learning rate (default: {LEARNING_RATE})"
    )
    parser.add_argument(
        "--img-size", type=int, default=None,
        help=f"Ukuran input citra (default: {IMG_SIZE})"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path ke checkpoint untuk resume training"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cuda', 'cpu', atau 'cuda:0' (default: auto)"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help=f"Jumlah data loading workers (default: {NUM_WORKERS})"
    )
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Jangan gunakan pretrained backbone"
    )

    args = parser.parse_args()

    # Build config
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "backbone": args.backbone,
            "num_classes": NUM_CLASSES,
            "reg_max": 16,
            "pretrained": not args.no_pretrained,
        }

    # Override dari command line args
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.lr:
        config["learning_rate"] = args.lr
    if args.img_size:
        config["img_size"] = args.img_size

    # Defaults
    config.setdefault("epochs", EPOCHS)
    config.setdefault("batch_size", BATCH_SIZE)
    config.setdefault("learning_rate", LEARNING_RATE)
    config.setdefault("weight_decay", WEIGHT_DECAY)
    config.setdefault("momentum", MOMENTUM)
    config.setdefault("warmup_epochs", WARMUP_EPOCHS)
    config.setdefault("patience", PATIENCE)
    config.setdefault("img_size", IMG_SIZE)
    config.setdefault("num_classes", NUM_CLASSES)
    config.setdefault("pretrained", True)
    config.setdefault("reg_max", 16)

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Build model
    model = build_model(
        backbone_name=config["backbone"],
        num_classes=config["num_classes"],
        img_size=config["img_size"],
        pretrained=config["pretrained"],
        reg_max=config["reg_max"],
    )

    # Build dataloaders
    num_workers = args.workers if args.workers is not None else NUM_WORKERS
    dataloaders = create_all_dataloaders(
        splits_dir=str(SPLITS_DIR),
        img_size=config["img_size"],
        batch_size=config["batch_size"],
        num_workers=num_workers,
        augmentation_config=AUGMENTATION,
    )

    if "train" not in dataloaders:
        print("ERROR: Training data tidak ditemukan!")
        print(f"Pastikan dataset sudah di-split di: {SPLITS_DIR}")
        sys.exit(1)

    if "val" not in dataloaders:
        print("ERROR: Validation data tidak ditemukan!")
        sys.exit(1)

    # Build trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        device=device,
        config=config,
    )

    # Resume if requested
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train!
    trainer.train()


if __name__ == "__main__":
    main()
