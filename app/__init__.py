# ============================================================
# app/__init__.py
# Flask application factory.
# ============================================================

import os
import sys
from pathlib import Path
from flask import Flask

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    FLASK_SECRET_KEY, FLASK_DEBUG,
    UPLOAD_FOLDER, MAX_CONTENT_LENGTH,
)


def create_app() -> Flask:
    """
    Flask application factory.

    Returns:
        Configured Flask app instance.
    """
    # Batasi thread PyTorch CPU untuk menghemat memori container
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # Configuration
    app.config["SECRET_KEY"] = FLASK_SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

    # Pastikan folder upload ada
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    # Register blueprints
    from app.routes.main import main_bp
    from app.routes.detection import detection_bp
    from app.routes.chatbot import chatbot_bp
    from app.routes.auth import auth_bp
    from app.routes.admin import admin_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp, url_prefix="/auth")
    app.register_blueprint(detection_bp, url_prefix="/detect")
    app.register_blueprint(chatbot_bp, url_prefix="/chat")
    app.register_blueprint(admin_bp, url_prefix="/admin")

    # Template filters
    @app.template_filter("markdown")
    def render_markdown(text):
        if not text:
            return ""
        try:
            import markdown
            return markdown.markdown(text, extensions=["extra", "nl2br"])
        except Exception:
            return text

    return app
