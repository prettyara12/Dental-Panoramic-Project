# ============================================================
# app/routes/main.py
# Routes utama: Home, About
# ============================================================

from flask import Blueprint, render_template
from app.services.detection_service import get_available_classes

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Halaman utama."""
    classes = get_available_classes()
    return render_template(
        "index.html",
        all_classes=classes,
        total_classes=len(classes),
    )


@main_bp.route("/about")
def about():
    """Halaman tentang sistem."""
    return render_template("about.html")
