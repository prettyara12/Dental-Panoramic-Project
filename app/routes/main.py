# ============================================================
# app/routes/main.py
# Routes utama: Home, About
# ============================================================

from flask import Blueprint, render_template
from app.services.class_catalog import get_full_catalog

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Halaman utama."""
    catalog = get_full_catalog()
    return render_template(
        "index.html",
        catalog=catalog,
        all_classes=[item["name"] for item in catalog],
        total_classes=len(catalog),
    )


@main_bp.route("/about")
def about():
    """Halaman tentang sistem."""
    return render_template("about.html")
