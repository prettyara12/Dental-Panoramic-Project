# ============================================================
# app/routes/main.py
# Routes utama: Home, About
# ============================================================

from flask import Blueprint, render_template

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Halaman utama."""
    return render_template("index.html")


@main_bp.route("/about")
def about():
    """Halaman tentang sistem."""
    return render_template("about.html")
