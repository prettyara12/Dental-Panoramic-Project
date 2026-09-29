# ============================================================
# model/scripts/evaluate.py
# Evaluation script untuk YOLOv8-ResNet.
# Menghasilkan: mAP@0.5, mAP@0.5:0.95, per-class AP,
#               precision, recall, F1, confusion matrix.
# ============================================================

import sys
import time
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.cuda.amp import autocast

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import (
    SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
    NUM_CLASSES, CLASS_NAMES,
    CONFIDENCE_THRESHOLD, NMS_THRESHOLD,
    IOU_THRESHOLDS,
)
from model.yolov8_resnet import build_model
from model.dataloader import create_dataloader


def compute_iou_matrix(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
) -> np.ndarray:
    """
    Hitung IoU matrix antara predicted dan ground truth boxes.

    Args:
        pred_boxes: (N, 4) format [x1, y1, x2, y2].
        gt_boxes: (M, 4) format [x1, y1, x2, y2].

    Returns:
        IoU matrix: (N, M).
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)))

    x1 = np.maximum(pred_boxes[:, 0:1], gt_boxes[:, 0:1].T)
    y1 = np.maximum(pred_boxes[:, 1:2], gt_boxes[:, 1:2].T)
    x2 = np.minimum(pred_boxes[:, 2:3], gt_boxes[:, 2:3].T)
    y2 = np.minimum(pred_boxes[:, 3:4], gt_boxes[:, 3:4].T)

    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    area_pred = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_gt = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])

    union = area_pred[:, None] + area_gt[None, :] - inter

    return inter / (union + 1e-7)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Hitung Average Precision (AP) menggunakan interpolated precision.

    Metode: 11-point interpolation atau all-point (COCO style).

    Args:
        recalls: Array recall values (sorted ascending).
        precisions: Array precision values.

    Returns:
        AP value.
    """
    # Prepend sentinel values
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))

    # Monotonically decreasing precision (right to left)
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Area under curve
    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])

    return float(ap)


class Evaluator:
    """
    Evaluator untuk YOLOv8-ResNet model.

    Menghitung metrik evaluasi standar deteksi objek:
    - mAP@0.5 dan mAP@0.5:0.95
    - Per-class AP
    - Precision, Recall, F1 per kelas
    - Confusion matrix

    Args:
        model: YOLOv8ResNet model.
        dataloader: DataLoader untuk evaluasi.
        device: Device (cuda/cpu).
        num_classes: Jumlah kelas.
        conf_threshold: Confidence threshold.
        nms_threshold: NMS IoU threshold.
        img_size: Ukuran citra input.
    """

    def __init__(
        self,
        model,
        dataloader,
        device: torch.device,
        num_classes: int = NUM_CLASSES,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        img_size: int = IMG_SIZE,
    ):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.img_size = img_size

    @torch.no_grad()
    def collect_predictions(self):
        """
        Kumpulkan semua prediksi dan ground truth dari dataloader.

        Returns:
            all_preds: List of (N, 6) per citra [x1, y1, x2, y2, score, cls].
            all_gts: List of (M, 5) per citra [x1, y1, x2, y2, cls].
        """
        self.model.eval()
        all_preds = []
        all_gts = []

        use_amp = self.device.type == "cuda"

        for batch in self.dataloader:
            images = batch["images"].to(self.device)
            targets = batch["targets"]  # (N_total, 6) [batch_idx, cls, xc, yc, w, h]
            batch_size = images.shape[0]

            # Inference
            with autocast(device_type=self.device.type, enabled=use_amp):
                detections = self.model.predict(
                    images,
                    conf_threshold=self.conf_threshold,
                    nms_threshold=self.nms_threshold,
                )

            # Collect predictions per citra
            for bi in range(batch_size):
                # Predictions
                if bi < len(detections):
                    preds = detections[bi].cpu().numpy()
                else:
                    preds = np.zeros((0, 6))
                all_preds.append(preds)

                # Ground truth
                if len(targets) > 0:
                    bi_mask = targets[:, 0] == bi
                    bi_gt = targets[bi_mask].numpy()

                    if len(bi_gt) > 0:
                        # Convert YOLO normalized → xyxy pixels
                        gt_boxes = np.zeros((len(bi_gt), 5))
                        xc = bi_gt[:, 2] * self.img_size
                        yc = bi_gt[:, 3] * self.img_size
                        w = bi_gt[:, 4] * self.img_size
                        h = bi_gt[:, 5] * self.img_size
                        gt_boxes[:, 0] = xc - w / 2  # x1
                        gt_boxes[:, 1] = yc - h / 2  # y1
                        gt_boxes[:, 2] = xc + w / 2  # x2
                        gt_boxes[:, 3] = yc + h / 2  # y2
                        gt_boxes[:, 4] = bi_gt[:, 1]  # class_id
                        all_gts.append(gt_boxes)
                    else:
                        all_gts.append(np.zeros((0, 5)))
                else:
                    all_gts.append(np.zeros((0, 5)))

        return all_preds, all_gts

    def compute_metrics(
        self, iou_threshold: float = 0.5
    ) -> dict:
        """
        Hitung metrik evaluasi pada IoU threshold tertentu.

        Args:
            iou_threshold: IoU threshold untuk TP/FP.

        Returns:
            Dictionary berisi per-class dan overall metrics.
        """
        all_preds, all_gts = self.collect_predictions()

        # Kumpulkan TP/FP per kelas
        class_preds = defaultdict(list)  # {cls: [(score, is_tp), ...]}
        class_num_gt = defaultdict(int)   # {cls: total_gt}

        # Confusion matrix: (num_classes + 1) x (num_classes + 1)
        # Extra row/col untuk background/miss
        confusion = np.zeros((self.num_classes + 1, self.num_classes + 1), dtype=int)

        for preds, gts in zip(all_preds, all_gts):
            gt_matched = np.zeros(len(gts), dtype=bool)

            # Count GT per class
            for g in gts:
                cls = int(g[4])
                class_num_gt[cls] += 1

            if len(preds) == 0:
                # Semua GT = false negatives
                for g in gts:
                    confusion[int(g[4])][self.num_classes] += 1  # miss
                continue

            if len(gts) == 0:
                # Semua predictions = false positives
                for p in preds:
                    cls = int(p[5])
                    class_preds[cls].append((p[4], False))
                    confusion[self.num_classes][cls] += 1  # background → cls
                continue

            # IoU matrix
            iou_matrix = compute_iou_matrix(preds[:, :4], gts[:, :4])

            # Sort predictions by score descending
            sorted_indices = np.argsort(-preds[:, 4])

            for pi in sorted_indices:
                pred_cls = int(preds[pi, 5])
                pred_score = preds[pi, 4]

                # Find best matching GT
                best_iou = 0.0
                best_gi = -1

                for gi in range(len(gts)):
                    if gt_matched[gi]:
                        continue
                    if int(gts[gi, 4]) != pred_cls:
                        continue
                    if iou_matrix[pi, gi] > best_iou:
                        best_iou = iou_matrix[pi, gi]
                        best_gi = gi

                if best_iou >= iou_threshold and best_gi >= 0:
                    # True positive
                    class_preds[pred_cls].append((pred_score, True))
                    gt_matched[best_gi] = True
                    confusion[pred_cls][pred_cls] += 1
                else:
                    # False positive
                    class_preds[pred_cls].append((pred_score, False))
                    # Check if it's a class confusion or background
                    if best_gi >= 0:
                        gt_cls = int(gts[best_gi, 4])
                        confusion[gt_cls][pred_cls] += 1
                    else:
                        confusion[self.num_classes][pred_cls] += 1

            # Unmatched GT = false negatives
            for gi in range(len(gts)):
                if not gt_matched[gi]:
                    confusion[int(gts[gi, 4])][self.num_classes] += 1

        # Compute per-class AP, Precision, Recall
        results = {}
        all_aps = []

        for cls in range(self.num_classes):
            cls_name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"class_{cls}"
            preds_cls = class_preds.get(cls, [])
            n_gt = class_num_gt.get(cls, 0)

            if n_gt == 0 and len(preds_cls) == 0:
                results[cls_name] = {
                    "ap": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                    "num_gt": 0, "num_pred": 0,
                }
                all_aps.append(0.0)
                continue

            # Sort by score descending
            preds_cls.sort(key=lambda x: -x[0])

            tp = np.zeros(len(preds_cls))
            fp = np.zeros(len(preds_cls))

            for i, (score, is_tp) in enumerate(preds_cls):
                if is_tp:
                    tp[i] = 1
                else:
                    fp[i] = 1

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)

            recalls = tp_cum / max(n_gt, 1)
            precisions = tp_cum / (tp_cum + fp_cum + 1e-7)

            ap = compute_ap(recalls, precisions)
            all_aps.append(ap)

            # Final precision/recall at all predictions
            final_precision = float(precisions[-1]) if len(precisions) > 0 else 0.0
            final_recall = float(recalls[-1]) if len(recalls) > 0 else 0.0
            f1 = (
                2 * final_precision * final_recall /
                (final_precision + final_recall + 1e-7)
            )

            results[cls_name] = {
                "ap": ap,
                "precision": final_precision,
                "recall": final_recall,
                "f1": f1,
                "num_gt": n_gt,
                "num_pred": len(preds_cls),
            }

        # Overall mAP
        mAP = float(np.mean(all_aps)) if all_aps else 0.0

        return {
            "mAP": mAP,
            "iou_threshold": iou_threshold,
            "per_class": results,
            "confusion_matrix": confusion.tolist(),
        }

    def evaluate(self) -> dict:
        """
        Evaluasi lengkap: mAP@0.5, mAP@0.5:0.95.

        Returns:
            Dictionary berisi semua metrik.
        """
        print("=" * 70)
        print("EVALUASI — YOLOv8-ResNet")
        print("=" * 70)

        start_time = time.time()

        # mAP@0.5
        print("\n[1/2] Menghitung mAP@0.5...")
        metrics_50 = self.compute_metrics(iou_threshold=0.5)

        # mAP@0.5:0.95
        print("[2/2] Menghitung mAP@0.5:0.95...")
        iou_thresholds = np.arange(0.5, 1.0, 0.05)
        aps_per_threshold = []

        for iou_t in iou_thresholds:
            m = self.compute_metrics(iou_threshold=float(iou_t))
            aps_per_threshold.append(m["mAP"])

        mAP_50_95 = float(np.mean(aps_per_threshold))

        eval_time = time.time() - start_time

        # Print report
        print(f"\n{'='*70}")
        print(f"HASIL EVALUASI")
        print(f"{'='*70}")
        print(f"\nmAP@0.5     : {metrics_50['mAP']:.4f}")
        print(f"mAP@0.5:0.95: {mAP_50_95:.4f}")

        print(f"\n{'Kelas':<20} {'AP@0.5':>8} {'Precision':>10} {'Recall':>8} {'F1':>8} {'GT':>6} {'Pred':>6}")
        print("-" * 68)
        for cls_name, cls_data in metrics_50["per_class"].items():
            print(
                f"{cls_name:<20} {cls_data['ap']:>8.4f} "
                f"{cls_data['precision']:>10.4f} {cls_data['recall']:>8.4f} "
                f"{cls_data['f1']:>8.4f} {cls_data['num_gt']:>6} "
                f"{cls_data['num_pred']:>6}"
            )
        print("-" * 68)

        print(f"\nWaktu evaluasi: {eval_time:.1f}s")

        # Full results
        full_results = {
            "mAP_50": metrics_50["mAP"],
            "mAP_50_95": mAP_50_95,
            "per_class": metrics_50["per_class"],
            "confusion_matrix": metrics_50["confusion_matrix"],
            "eval_time": eval_time,
            "conf_threshold": self.conf_threshold,
            "nms_threshold": self.nms_threshold,
        }

        return full_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi YOLOv8-ResNet pada test/val set"
    )
    parser.add_argument(
        "--checkpoint", type=str,
        default=str(CHECKPOINTS_DIR / "best.pt"),
        help="Path ke checkpoint model"
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["val", "test"],
        help="Split dataset untuk evaluasi (default: test)"
    )
    parser.add_argument(
        "--backbone", type=str, default="resnet50",
        choices=["resnet18", "resnet34", "resnet50", "resnet101"],
        help="Varian backbone (harus sesuai checkpoint)"
    )
    parser.add_argument(
        "--conf-threshold", type=float, default=CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (default: {CONFIDENCE_THRESHOLD})"
    )
    parser.add_argument(
        "--nms-threshold", type=float, default=NMS_THRESHOLD,
        help=f"NMS threshold (default: {NMS_THRESHOLD})"
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Batch size (default: {BATCH_SIZE})"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device (default: auto)"
    )
    parser.add_argument(
        "--save-results", action="store_true",
        help="Simpan hasil evaluasi ke file JSON"
    )

    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint tidak ditemukan: {checkpoint_path}")
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    backbone_name = config.get("backbone", args.backbone)
    num_classes = config.get("num_classes", NUM_CLASSES)
    img_size = config.get("img_size", IMG_SIZE)
    reg_max = config.get("reg_max", 16)

    # Build model
    model = build_model(
        backbone_name=backbone_name,
        num_classes=num_classes,
        img_size=img_size,
        pretrained=False,  # Kita load dari checkpoint
        reg_max=reg_max,
        conf_threshold=args.conf_threshold,
        nms_threshold=args.nms_threshold,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model loaded: {backbone_name}, epoch {checkpoint.get('epoch', '?')}")

    # DataLoader
    split = args.split
    images_dir = str(SPLITS_DIR / split / "images")
    labels_dir = str(SPLITS_DIR / split / "labels")

    dataloader = create_dataloader(
        images_dir=images_dir,
        labels_dir=labels_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        mode="val",  # No augmentation
        num_workers=NUM_WORKERS,
    )
    print(f"Dataset: {split}, {len(dataloader.dataset)} samples")

    # Evaluate
    evaluator = Evaluator(
        model=model,
        dataloader=dataloader,
        device=device,
        num_classes=num_classes,
        conf_threshold=args.conf_threshold,
        nms_threshold=args.nms_threshold,
        img_size=img_size,
    )

    results = evaluator.evaluate()

    # Save results
    if args.save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        results_path = RESULTS_DIR / f"eval_{split}_{backbone_name}.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nHasil disimpan: {results_path}")


if __name__ == "__main__":
    main()
