# gradcam package — Grad-CAM explainability module
from gradcam.gradcam import GradCAM, GradCAMPlusPlus, create_gradcam, get_target_layer
from gradcam.visualize import (
    overlay_heatmap,
    draw_detections,
    create_gradcam_visualization,
    create_comparison_grid,
    save_visualization,
)
from gradcam.inference import DentalDetector, load_detector

__all__ = [
    "GradCAM",
    "GradCAMPlusPlus",
    "create_gradcam",
    "get_target_layer",
    "overlay_heatmap",
    "draw_detections",
    "create_gradcam_visualization",
    "create_comparison_grid",
    "save_visualization",
    "DentalDetector",
    "load_detector",
]
