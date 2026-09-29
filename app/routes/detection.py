# ============================================================
# app/routes/detection.py
# Routes deteksi: Upload, Detect, Results, History
# ============================================================

import os
from pathlib import Path

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, jsonify, send_from_directory, session
)
from werkzeug.utils import secure_filename
from app.routes.auth import login_required
import json

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS

detection_bp = Blueprint("detection", __name__)

# Services (lazy loaded)
_detection_service = None
_supabase_service = None
_gemini_service = None

def _get_gemini_service():
    global _gemini_service
    if _gemini_service is None:
        from app.services.gemini_service import GeminiService
        _gemini_service = GeminiService()
    return _gemini_service


def _get_detection_service():
    global _detection_service
    if _detection_service is None:
        from app.services.detection_service import DetectionService
        _detection_service = DetectionService.get_instance()
    return _detection_service


def _get_supabase_service():
    global _supabase_service
    if _supabase_service is None:
        from app.services.supabase_service import SupabaseService
        _supabase_service = SupabaseService()
    return _supabase_service


def allowed_file(filename: str) -> bool:
    """Cek apakah file memiliki ekstensi yang diizinkan."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@detection_bp.route("/", methods=["GET"])
@login_required
def upload_page():
    """Halaman upload citra."""
    return render_template("detect.html")


@detection_bp.route("/run", methods=["POST"])
@login_required
def run_detection():
    """
    Endpoint untuk menjalankan deteksi.
    Menerima file upload via form atau AJAX.
    """
    # Validasi file
    if "image" not in request.files:
        flash("Tidak ada file yang dipilih", "error")
        return redirect(url_for("detection.upload_page"))

    file = request.files["image"]
    if file.filename == "":
        flash("Tidak ada file yang dipilih", "error")
        return redirect(url_for("detection.upload_page"))

    if not allowed_file(file.filename):
        flash(
            f"Format file tidak didukung. Gunakan: {', '.join(ALLOWED_EXTENSIONS)}",
            "error",
        )
        return redirect(url_for("detection.upload_page"))

    # Simpan file
    filename = secure_filename(file.filename)
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    filepath = UPLOAD_FOLDER / filename
    file.save(str(filepath))

    # Jalankan deteksi
    service = _get_detection_service()
    with_gradcam = request.form.get("gradcam", "true").lower() == "true"

    result = service.run_detection(
        image_path=str(filepath),
        with_gradcam=with_gradcam,
    )

    # Simpan ke database
    if result["success"]:
        # Get Gemini Explanation
        gemini = _get_gemini_service()
        explanation = gemini.explain_detection(result)
        gemini_text = explanation.get("response", "") if explanation.get("success") else ""

        # Prepare bounding boxes and confidences
        boxes = []
        scores = []
        if len(result.get("detections", [])) > 0:
            for det in result["detections"]:
                # format: [x, y, w, h, score, class]
                boxes.append(det[:4])
                scores.append(float(det[4]))
        
        max_score = max(scores) if scores else 0.0

        db = _get_supabase_service()
        db.save_detection({
            "user_id": session.get("user_id"),
            "result_id": result["result_id"],
            "original_image": filename,
            "gradcam_image": f"{result['result_id']}_gradcam.jpg" if with_gradcam else "",
            "disease_class": json.dumps(result["classes_found"]),
            "bounding_box": json.dumps(boxes),
            "confidence_score": max_score,
            "gemini_analysis": gemini_text
        })

    # Response
    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(result)
    else:
        if result["success"]:
            return redirect(
                url_for("detection.result_page", result_id=result["result_id"])
            )
        else:
            flash(f"Deteksi gagal: {result.get('error', 'Unknown error')}", "error")
            return redirect(url_for("detection.upload_page"))


@detection_bp.route("/result/<result_id>")
@login_required
def result_page(result_id: str):
    """Halaman hasil deteksi."""
    db = _get_supabase_service()
    record = db.get_detection_by_id(result_id, user_id=session.get("user_id"))

    if not record:
        flash("Hasil deteksi tidak ditemukan.", "error")
        return redirect(url_for("detection.history_page"))

    return render_template(
        "result.html",
        result_id=result_id,
        record=record,
    )


@detection_bp.route("/history")
@login_required
def history_page():
    """Halaman riwayat deteksi."""
    db = _get_supabase_service()
    history = db.get_history(user_id=session.get("user_id"), limit=50)

    return render_template("history.html", history=history)


@detection_bp.route("/history/delete/<result_id>", methods=["POST"])
@login_required
def delete_detection(result_id: str):
    """Hapus record deteksi."""
    db = _get_supabase_service()
    db.delete_detection(result_id, user_id=session.get("user_id"))
    flash("Record berhasil dihapus", "success")
    return redirect(url_for("detection.history_page"))


@detection_bp.route("/results/<path:filename>")
def serve_result_file(filename: str):
    """Serve file hasil deteksi (gambar visualisasi)."""
    results_dir = UPLOAD_FOLDER / "results"
    return send_from_directory(str(results_dir), filename)
