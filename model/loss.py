# ============================================================
# model/loss.py
# Loss functions untuk YOLOv8:
#   - CIoU Loss (box regression)
#   - BCE Loss (classification)
#   - DFL Loss (distribution focal loss)
#   - TaskAlignedAssigner (dynamic label assignment)
#   - YOLOv8Loss (combined loss)
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional, Dict


# ============================================================
# IoU / CIoU Computation
# ============================================================

def bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xyxy: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Hitung IoU antara dua set bounding box.

    Args:
        box1: (N, 4) bounding boxes.
        box2: (M, 4) bounding boxes.
        xyxy: Jika True, format xyxy. Jika False, format xywh.
        eps: Epsilon untuk stabilitas numerik.

    Returns:
        IoU: (N, M) IoU matrix.
    """
    if not xyxy:
        # Convert xywh → xyxy
        b1_x1 = box1[:, 0] - box1[:, 2] / 2
        b1_y1 = box1[:, 1] - box1[:, 3] / 2
        b1_x2 = box1[:, 0] + box1[:, 2] / 2
        b1_y2 = box1[:, 1] + box1[:, 3] / 2
        b2_x1 = box2[:, 0] - box2[:, 2] / 2
        b2_y1 = box2[:, 1] - box2[:, 3] / 2
        b2_x2 = box2[:, 0] + box2[:, 2] / 2
        b2_y2 = box2[:, 1] + box2[:, 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.unbind(-1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.unbind(-1)

    # Intersection
    inter_x1 = torch.max(b1_x1.unsqueeze(1), b2_x1.unsqueeze(0))
    inter_y1 = torch.max(b1_y1.unsqueeze(1), b2_y1.unsqueeze(0))
    inter_x2 = torch.min(b1_x2.unsqueeze(1), b2_x2.unsqueeze(0))
    inter_y2 = torch.min(b1_y2.unsqueeze(1), b2_y2.unsqueeze(0))
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Union
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1.unsqueeze(1) + area2.unsqueeze(0) - inter

    return inter / (union + eps)


def bbox_ciou_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Complete IoU (CIoU) loss untuk box regression.

    CIoU = 1 - IoU + distance_penalty + aspect_ratio_penalty

    Menambahkan penalti untuk:
    1. Jarak antara center boxes
    2. Perbedaan aspect ratio

    Args:
        pred: (N, 4) predicted boxes [x1, y1, x2, y2].
        target: (N, 4) target boxes [x1, y1, x2, y2].
        eps: Epsilon untuk stabilitas numerik.

    Returns:
        CIoU loss per box: (N,), range [0, ~3].
    """
    # Intersection
    inter_x1 = torch.max(pred[:, 0], target[:, 0])
    inter_y1 = torch.max(pred[:, 1], target[:, 1])
    inter_x2 = torch.min(pred[:, 2], target[:, 2])
    inter_y2 = torch.min(pred[:, 3], target[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Areas
    area_pred = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_target = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = area_pred + area_target - inter

    iou = inter / (union + eps)

    # Enclosing box
    enclose_x1 = torch.min(pred[:, 0], target[:, 0])
    enclose_y1 = torch.min(pred[:, 1], target[:, 1])
    enclose_x2 = torch.max(pred[:, 2], target[:, 2])
    enclose_y2 = torch.max(pred[:, 3], target[:, 3])

    # Distance penalty (normalized by diagonal of enclosing box)
    pred_cx = (pred[:, 0] + pred[:, 2]) / 2
    pred_cy = (pred[:, 1] + pred[:, 3]) / 2
    target_cx = (target[:, 0] + target[:, 2]) / 2
    target_cy = (target[:, 1] + target[:, 3]) / 2

    center_dist_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
    enclose_diag_sq = (
        (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + eps
    )
    rho2 = center_dist_sq / enclose_diag_sq

    # Aspect ratio penalty
    pred_w = (pred[:, 2] - pred[:, 0]).clamp(min=eps)
    pred_h = (pred[:, 3] - pred[:, 1]).clamp(min=eps)
    target_w = (target[:, 2] - target[:, 0]).clamp(min=eps)
    target_h = (target[:, 3] - target[:, 1]).clamp(min=eps)

    v = (4 / (math.pi ** 2)) * (
        torch.atan(target_w / target_h) - torch.atan(pred_w / pred_h)
    ) ** 2

    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    ciou = iou - rho2 - alpha * v

    return 1 - ciou  # loss = 1 - CIoU


# ============================================================
# Distribution Focal Loss
# ============================================================

def distribution_focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Distribution Focal Loss (DFL).

    Digunakan untuk meningkatkan akurasi regresi bbox.
    Alih-alih memprediksi satu nilai, DFL memprediksi distribusi
    probabilitas dan menghitung loss berdasarkan dua bin terdekat.

    Args:
        pred: (N, reg_max) — distribusi prediksi (logits).
        target: (N,) — target continuous value (dalam unit grid).

    Returns:
        DFL loss: (N,).
    """
    # Target diubah menjadi dua bin terdekat
    target_left = target.long()                  # Bin kiri (floor)
    target_right = target_left + 1               # Bin kanan (ceil)

    # Weight berdasarkan jarak ke bin
    weight_right = target - target_left.float()  # Interpolasi
    weight_left = 1.0 - weight_right

    # Cross entropy terhadap kedua bin
    loss_left = F.cross_entropy(pred, target_left, reduction="none")
    loss_right = F.cross_entropy(pred, target_right, reduction="none")

    return weight_left * loss_left + weight_right * loss_right


# ============================================================
# Task-Aligned Assigner
# ============================================================

class TaskAlignedAssigner:
    """
    Task-Aligned Assigner untuk dynamic label assignment.

    Menentukan grid cell mana yang bertanggung jawab memprediksi
    setiap ground truth object. Menggunakan alignment metric:
        metric = cls_score^alpha * iou^beta

    Grid cell dengan metric tertinggi di-assign ke GT tersebut.

    Args:
        topk: Jumlah kandidat teratas per GT (default 10).
        num_classes: Jumlah kelas.
        alpha: Exponent untuk classification score.
        beta: Exponent untuk IoU.
    """

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 3,
        alpha: float = 0.5,
        beta: float = 6.0,
    ):
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def assign(
        self,
        pred_scores: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assign ground truth ke anchor points.

        Args:
            pred_scores: (B, total_anchors, num_classes) — sigmoid cls scores.
            pred_bboxes: (B, total_anchors, 4) — predicted boxes [x1,y1,x2,y2].
            anchor_points: (total_anchors, 2) — anchor center coordinates.
            gt_labels: (B, max_gt) — GT class ids, padded.
            gt_bboxes: (B, max_gt, 4) — GT boxes [x1,y1,x2,y2], padded.
            mask_gt: (B, max_gt) — mask valid GT (1=valid, 0=padding).

        Returns:
            Tuple:
            - target_labels: (B, total_anchors) — assigned class (-1 = background).
            - target_bboxes: (B, total_anchors, 4) — assigned GT boxes.
            - target_scores: (B, total_anchors, num_classes) — soft labels.
            - fg_mask: (B, total_anchors) — foreground mask (bool).
        """
        batch_size = pred_scores.shape[0]
        num_anchors = pred_scores.shape[1]
        num_gt = gt_labels.shape[1]
        device = pred_scores.device

        if num_gt == 0:
            return (
                torch.zeros(batch_size, num_anchors, dtype=torch.long, device=device),
                torch.zeros(batch_size, num_anchors, 4, device=device),
                torch.zeros(batch_size, num_anchors, self.num_classes, device=device),
                torch.zeros(batch_size, num_anchors, dtype=torch.bool, device=device),
            )

        # Step 1: Filter anchor points yang berada di dalam GT box
        # anchor_points: (num_anchors, 2), gt_bboxes: (B, num_gt, 4)
        # Expand untuk broadcasting
        ap = anchor_points.unsqueeze(0).unsqueeze(2)  # (1, num_anchors, 1, 2)
        gt = gt_bboxes.unsqueeze(1)  # (B, 1, num_gt, 4)

        # Check apakah anchor point inside GT box
        in_gt = (
            (ap[..., 0] > gt[..., 0]) &  # x > x1
            (ap[..., 1] > gt[..., 1]) &  # y > y1
            (ap[..., 0] < gt[..., 2]) &  # x < x2
            (ap[..., 1] < gt[..., 3])    # y < y2
        )  # (B, num_anchors, num_gt)

        # Apply GT mask
        in_gt = in_gt & mask_gt.unsqueeze(1).bool()  # (B, num_anchors, num_gt)

        # Step 2: Hitung alignment metric
        # IoU antara predictions dan GT
        iou = self._batch_iou(pred_bboxes, gt_bboxes)  # (B, num_anchors, num_gt)

        # Classification score untuk GT class
        gt_onehot = F.one_hot(gt_labels.clamp(min=0).long(), self.num_classes).float()
        # (B, num_gt, num_classes)
        cls_score = (pred_scores.unsqueeze(2) * gt_onehot.unsqueeze(1)).sum(-1)
        # (B, num_anchors, num_gt)

        # Alignment metric
        metric = cls_score.pow(self.alpha) * iou.pow(self.beta)  # (B, num_anchors, num_gt)
        metric = metric * in_gt.float()  # Hanya anchor di dalam GT

        # Step 3: Select top-k per GT
        topk_mask = torch.zeros_like(metric, dtype=torch.bool)
        for gi in range(num_gt):
            m = metric[:, :, gi]  # (B, num_anchors)
            _, topk_idx = m.topk(min(self.topk, num_anchors), dim=1)
            topk_mask.scatter_(1, topk_idx.unsqueeze(2).expand(-1, -1, num_gt), True)
            # Hanya set kolom gi
        
        # Re-mask: hanya yang in_gt DAN top-k
        assign_mask = in_gt & topk_mask  # (B, num_anchors, num_gt)

        # Step 4: Resolve conflicts (anchor assigned ke multiple GT)
        # Pilih GT dengan metric tertinggi
        metric_masked = metric * assign_mask.float()
        # Untuk setiap anchor, pilih GT dengan metric max
        best_gt_metric, best_gt_idx = metric_masked.max(dim=2)  # (B, num_anchors)

        # Foreground mask: anchor yang di-assign ke setidaknya satu GT
        fg_mask = assign_mask.any(dim=2)  # (B, num_anchors)

        # Step 5: Buat target labels, bboxes, scores
        target_labels = torch.zeros(batch_size, num_anchors, dtype=torch.long, device=device)
        target_bboxes = torch.zeros(batch_size, num_anchors, 4, device=device)
        target_scores = torch.zeros(batch_size, num_anchors, self.num_classes, device=device)

        for bi in range(batch_size):
            fg = fg_mask[bi]  # (num_anchors,)
            if fg.sum() == 0:
                continue

            assigned_gt = best_gt_idx[bi][fg]  # GT indices untuk fg anchors
            target_labels[bi][fg] = gt_labels[bi][assigned_gt]
            target_bboxes[bi][fg] = gt_bboxes[bi][assigned_gt]

            # Soft label score berdasarkan metric
            metric_norm = best_gt_metric[bi][fg]
            if metric_norm.max() > 0:
                metric_norm = metric_norm / (metric_norm.max() + 1e-8)

            # One-hot dengan metric weighting
            one_hot = F.one_hot(
                gt_labels[bi][assigned_gt].long(), self.num_classes
            ).float()
            target_scores[bi][fg] = one_hot * metric_norm.unsqueeze(1)

        return target_labels, target_bboxes, target_scores, fg_mask

    @staticmethod
    def _batch_iou(
        boxes1: torch.Tensor,
        boxes2: torch.Tensor,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Batch IoU: (B, N, 4) vs (B, M, 4) → (B, N, M).
        """
        b1 = boxes1.unsqueeze(2)  # (B, N, 1, 4)
        b2 = boxes2.unsqueeze(1)  # (B, 1, M, 4)

        inter_x1 = torch.max(b1[..., 0], b2[..., 0])
        inter_y1 = torch.max(b1[..., 1], b2[..., 1])
        inter_x2 = torch.min(b1[..., 2], b2[..., 2])
        inter_y2 = torch.min(b1[..., 3], b2[..., 3])

        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
        area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])

        return inter / (area1 + area2 - inter + eps)


# ============================================================
# YOLOv8 Combined Loss
# ============================================================

class YOLOv8Loss(nn.Module):
    """
    YOLOv8 combined loss function.

    Menggabungkan 3 loss:
    1. CIoU Loss — box regression
    2. BCE Loss — classification (binary cross-entropy)
    3. DFL Loss — distribution focal loss

    Dengan Task-Aligned Assigner untuk dynamic label assignment.

    Args:
        num_classes: Jumlah kelas deteksi.
        reg_max: Jumlah bins DFL.
        strides: List stride per skala [8, 16, 32].
        box_weight: Weight untuk box loss.
        cls_weight: Weight untuk classification loss.
        dfl_weight: Weight untuk DFL loss.
        tal_topk: Top-K untuk Task-Aligned Assigner.
    """

    def __init__(
        self,
        num_classes: int = 3,
        reg_max: int = 16,
        strides: List[int] = None,
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
        tal_topk: int = 10,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.strides = strides or [8, 16, 32]
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            num_classes=num_classes,
        )

    def _make_anchor_points(
        self,
        feature_sizes: List[Tuple[int, int]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Buat anchor points dan stride tensor untuk semua skala.

        Returns:
            anchor_points: (total_anchors, 2) — koordinat piksel.
            stride_tensor: (total_anchors, 1) — stride per anchor.
        """
        anchor_points = []
        stride_tensors = []

        for (h, w), stride in zip(feature_sizes, self.strides):
            yv, xv = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32),
                torch.arange(w, device=device, dtype=torch.float32),
                indexing="ij",
            )
            grid = torch.stack([xv, yv], dim=-1).reshape(-1, 2)
            points = (grid + 0.5) * stride
            anchor_points.append(points)
            stride_tensors.append(
                torch.full((h * w, 1), stride, device=device, dtype=torch.float32)
            )

        return torch.cat(anchor_points, dim=0), torch.cat(stride_tensors, dim=0)

    def _ltrb_to_xyxy(
        self, ltrb: torch.Tensor, anchor_points: torch.Tensor, stride: torch.Tensor
    ) -> torch.Tensor:
        """Konversi ltrb predictions ke xyxy format."""
        ltrb_scaled = ltrb * stride
        x1 = anchor_points[..., 0:1] - ltrb_scaled[..., 0:1]
        y1 = anchor_points[..., 1:2] - ltrb_scaled[..., 1:2]
        x2 = anchor_points[..., 0:1] + ltrb_scaled[..., 2:3]
        y2 = anchor_points[..., 1:2] + ltrb_scaled[..., 3:4]
        return torch.cat([x1, y1, x2, y2], dim=-1)

    def _xyxy_to_ltrb(
        self, xyxy: torch.Tensor, anchor_points: torch.Tensor, stride: torch.Tensor
    ) -> torch.Tensor:
        """Konversi xyxy GT boxes ke ltrb format (untuk DFL target)."""
        l = (anchor_points[..., 0:1] - xyxy[..., 0:1]) / stride
        t = (anchor_points[..., 1:2] - xyxy[..., 1:2]) / stride
        r = (xyxy[..., 2:3] - anchor_points[..., 0:1]) / stride
        b = (xyxy[..., 3:4] - anchor_points[..., 1:2]) / stride
        return torch.cat([l, t, r, b], dim=-1).clamp(min=0, max=self.reg_max - 1.01)

    def forward(
        self,
        cls_scores: List[torch.Tensor],
        bbox_preds: List[torch.Tensor],
        raw_regs: List[torch.Tensor],
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Hitung total loss.

        Args:
            cls_scores: List[(B, num_classes, Hi, Wi)] — classification logits.
            bbox_preds: List[(B, 4, Hi, Wi)] — decoded ltrb offsets.
            raw_regs: List[(B, 4*reg_max, Hi, Wi)] — raw regression distributions.
            targets: (N_total, 6) — [batch_idx, class_id, x_c, y_c, w, h]
                     (YOLO format, normalized 0-1).

        Returns:
            Tuple (total_loss, loss_dict):
            - total_loss: Scalar tensor.
            - loss_dict: {"box": ..., "cls": ..., "dfl": ..., "total": ...}
        """
        device = cls_scores[0].device
        batch_size = cls_scores[0].shape[0]
        img_size = cls_scores[0].shape[2] * self.strides[0]  # Reconstruct dari P3

        # Feature sizes per level
        feature_sizes = [(cls.shape[2], cls.shape[3]) for cls in cls_scores]

        # Anchor points dan strides
        anchor_points, stride_tensor = self._make_anchor_points(feature_sizes, device)
        total_anchors = anchor_points.shape[0]

        # Flatten predictions: (B, total_anchors, ...)
        flat_cls = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes) for c in cls_scores],
            dim=1,
        )  # (B, total_anchors, num_classes)

        flat_bbox = torch.cat(
            [b.permute(0, 2, 3, 1).reshape(batch_size, -1, 4) for b in bbox_preds],
            dim=1,
        )  # (B, total_anchors, 4) — ltrb

        flat_reg = torch.cat(
            [r.permute(0, 2, 3, 1).reshape(batch_size, -1, 4 * self.reg_max) for r in raw_regs],
            dim=1,
        )  # (B, total_anchors, 4*reg_max)

        # Decode pred boxes ke xyxy
        pred_bboxes_xyxy = self._ltrb_to_xyxy(
            flat_bbox, anchor_points.unsqueeze(0).expand(batch_size, -1, -1),
            stride_tensor.unsqueeze(0).expand(batch_size, -1, -1),
        )  # (B, total_anchors, 4)

        # Parse targets → per-batch GT
        gt_labels, gt_bboxes, mask_gt = self._prepare_targets(
            targets, batch_size, img_size, device
        )

        # Task-Aligned Assignment
        target_labels, target_bboxes, target_scores, fg_mask = self.assigner.assign(
            pred_scores=flat_cls.detach().sigmoid(),
            pred_bboxes=pred_bboxes_xyxy.detach(),
            anchor_points=anchor_points,
            gt_labels=gt_labels,
            gt_bboxes=gt_bboxes,
            mask_gt=mask_gt,
        )

        # Jumlah foreground
        num_fg = fg_mask.sum().clamp(min=1).float()

        # ===== Classification Loss (BCE) =====
        loss_cls = self.bce(flat_cls, target_scores).sum() / num_fg

        # ===== Box Loss (CIoU) =====
        if fg_mask.any():
            fg_pred = pred_bboxes_xyxy[fg_mask]   # (num_fg, 4)
            fg_target = target_bboxes[fg_mask]     # (num_fg, 4)
            loss_box = bbox_ciou_loss(fg_pred, fg_target).mean()
        else:
            loss_box = torch.tensor(0.0, device=device)

        # ===== DFL Loss =====
        if fg_mask.any() and self.reg_max > 1:
            # Target ltrb
            fg_anchor = anchor_points.unsqueeze(0).expand(batch_size, -1, -1)[fg_mask]
            fg_stride = stride_tensor.unsqueeze(0).expand(batch_size, -1, -1)[fg_mask]
            target_ltrb = self._xyxy_to_ltrb(fg_target, fg_anchor, fg_stride)
            # (num_fg, 4)

            # Raw reg predictions: (num_fg, 4*reg_max)
            fg_reg = flat_reg[fg_mask]
            fg_reg = fg_reg.view(-1, self.reg_max)  # (num_fg*4, reg_max)
            target_ltrb_flat = target_ltrb.view(-1)  # (num_fg*4,)

            loss_dfl = distribution_focal_loss(fg_reg, target_ltrb_flat).mean()
        else:
            loss_dfl = torch.tensor(0.0, device=device)

        # Total weighted loss
        total_loss = (
            self.box_weight * loss_box +
            self.cls_weight * loss_cls +
            self.dfl_weight * loss_dfl
        )

        loss_dict = {
            "box": loss_box.detach(),
            "cls": loss_cls.detach(),
            "dfl": loss_dfl.detach(),
            "total": total_loss.detach(),
            "num_fg": num_fg.detach(),
        }

        return total_loss, loss_dict

    def _prepare_targets(
        self,
        targets: torch.Tensor,
        batch_size: int,
        img_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parse collated targets ke format per-batch yang diperlukan assigner.

        Args:
            targets: (N_total, 6) — [batch_idx, class_id, x_c, y_c, w, h] normalized.
            batch_size: Ukuran batch.
            img_size: Ukuran citra dalam piksel.
            device: Device tensor.

        Returns:
            gt_labels: (B, max_gt) — padded GT class ids.
            gt_bboxes: (B, max_gt, 4) — padded GT boxes [x1,y1,x2,y2] dalam piksel.
            mask_gt: (B, max_gt) — valid GT mask.
        """
        if len(targets) == 0:
            return (
                torch.zeros(batch_size, 0, dtype=torch.long, device=device),
                torch.zeros(batch_size, 0, 4, device=device),
                torch.zeros(batch_size, 0, device=device),
            )

        # Hitung jumlah GT per batch item
        batch_idx = targets[:, 0].long()
        counts = [(batch_idx == bi).sum().item() for bi in range(batch_size)]
        max_gt = max(counts) if counts else 0

        if max_gt == 0:
            return (
                torch.zeros(batch_size, 0, dtype=torch.long, device=device),
                torch.zeros(batch_size, 0, 4, device=device),
                torch.zeros(batch_size, 0, device=device),
            )

        gt_labels = torch.zeros(batch_size, max_gt, dtype=torch.long, device=device)
        gt_bboxes = torch.zeros(batch_size, max_gt, 4, device=device)
        mask_gt = torch.zeros(batch_size, max_gt, device=device)

        for bi in range(batch_size):
            bi_mask = batch_idx == bi
            bi_targets = targets[bi_mask]
            n = bi_targets.shape[0]

            if n == 0:
                continue

            # Class ids
            gt_labels[bi, :n] = bi_targets[:, 1].long()

            # Convert YOLO (x_c, y_c, w, h) normalized → xyxy pixels
            xc = bi_targets[:, 2] * img_size
            yc = bi_targets[:, 3] * img_size
            w = bi_targets[:, 4] * img_size
            h = bi_targets[:, 5] * img_size

            gt_bboxes[bi, :n, 0] = xc - w / 2  # x1
            gt_bboxes[bi, :n, 1] = yc - h / 2  # y1
            gt_bboxes[bi, :n, 2] = xc + w / 2  # x2
            gt_bboxes[bi, :n, 3] = yc + h / 2  # y2

            mask_gt[bi, :n] = 1.0

        return gt_labels, gt_bboxes, mask_gt


if __name__ == "__main__":
    print("=== Test YOLOv8 Loss ===\n")

    device = "cpu"

    # Dummy predictions (3 skala)
    cls_scores = [
        torch.randn(2, 3, 80, 80, device=device),
        torch.randn(2, 3, 40, 40, device=device),
        torch.randn(2, 3, 20, 20, device=device),
    ]
    bbox_preds = [
        torch.randn(2, 4, 80, 80, device=device),
        torch.randn(2, 4, 40, 40, device=device),
        torch.randn(2, 4, 20, 20, device=device),
    ]
    raw_regs = [
        torch.randn(2, 64, 80, 80, device=device),
        torch.randn(2, 64, 40, 40, device=device),
        torch.randn(2, 64, 20, 20, device=device),
    ]

    # Dummy targets: 3 objects in batch 0, 2 in batch 1
    targets = torch.tensor([
        [0, 0, 0.5, 0.5, 0.2, 0.3],  # batch 0, class 0
        [0, 1, 0.3, 0.7, 0.1, 0.15], # batch 0, class 1
        [0, 2, 0.8, 0.2, 0.15, 0.2], # batch 0, class 2
        [1, 0, 0.4, 0.4, 0.25, 0.3], # batch 1, class 0
        [1, 1, 0.6, 0.6, 0.1, 0.1],  # batch 1, class 1
    ], device=device)

    loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)
    total_loss, loss_dict = loss_fn(cls_scores, bbox_preds, raw_regs, targets)

    print(f"Total Loss: {total_loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"  {k}: {v.item():.4f}")

    # Test backward
    total_loss.backward()
    print("\nBackward pass berhasil!")
    print("Loss computation OK!")
