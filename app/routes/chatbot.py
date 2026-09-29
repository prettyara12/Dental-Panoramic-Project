# ============================================================
# app/routes/chatbot.py
# Routes chatbot: Chat page, API endpoint
# Login required - chatbot hanya bisa diakses user yang sudah login
# ============================================================

from pathlib import Path
from flask import Blueprint, render_template, request, jsonify, session

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.routes.auth import login_required

chatbot_bp = Blueprint("chatbot", __name__)

# Service (lazy loaded)
_gemini_service = None
_supabase_service = None


def _get_gemini_service():
    global _gemini_service
    if _gemini_service is None:
        from app.services.gemini_service import GeminiService
        _gemini_service = GeminiService()
    return _gemini_service


def _get_supabase_service():
    global _supabase_service
    if _supabase_service is None:
        from app.services.supabase_service import SupabaseService
        _supabase_service = SupabaseService()
    return _supabase_service


@chatbot_bp.route("/")
@login_required
def chat_page():
    """Halaman chatbot. Hanya bisa diakses oleh user yang sudah login."""
    # Ambil riwayat deteksi user sebagai konteks awal
    user_id = session.get("user_id")
    db = _get_supabase_service()
    recent_history = db.get_history(user_id=user_id, limit=5)
    return render_template("chatbot.html", recent_history=recent_history)


@chatbot_bp.route("/send", methods=["POST"])
@login_required
def send_message():
    """
    API endpoint untuk mengirim pesan ke chatbot.
    Chatbot dibatasi hanya menjawab pertanyaan terkait hasil deteksi user sendiri.
    (Sesuai Use Case 4.6 Skripsi)

    Request JSON:
        {
            "message": "teks pesan",
            "detection_context": {...},  // opsional
            "history": [...]             // opsional
        }

    Response JSON:
        {
            "response": "teks respons AI",
            "success": true/false
        }
    """
    data = request.get_json()

    if not data or not data.get("message"):
        return jsonify({
            "response": "Pesan tidak boleh kosong.",
            "success": False,
        }), 400

    # Ambil riwayat deteksi user sebagai konteks (batasi chatbot pada konteks user)
    user_id = session.get("user_id")
    user_name = session.get("user_name", "Dokter")
    db = _get_supabase_service()
    user_history = db.get_history(user_id=user_id, limit=10)

    # Bangun user_context dari riwayat deteksi user
    user_detection_context = data.get("detection_context")
    if not user_detection_context and user_history:
        # Gunakan riwayat terbaru sebagai konteks jika tidak ada konteks spesifik
        latest = user_history[0]
        user_detection_context = {
            "disease_class": latest.get("disease_class", []),
            "confidence_score": latest.get("confidence_score", 0),
            "gemini_analysis": latest.get("gemini_analysis", ""),
            "original_image": latest.get("original_image", ""),
            "created_at": latest.get("created_at", ""),
            "user_name": user_name,
            "total_history": len(user_history),
        }

    service = _get_gemini_service()
    result = service.chat(
        message=data["message"],
        detection_context=user_detection_context,
        history=data.get("history"),
    )

    return jsonify(result)


@chatbot_bp.route("/explain", methods=["POST"])
@login_required
def explain_detection():
    """
    API endpoint untuk meminta penjelasan otomatis hasil deteksi.

    Request JSON:
        {
            "detection_result": {...}  // output dari detection service
        }

    Response JSON:
        {
            "response": "penjelasan AI",
            "success": true/false
        }
    """
    data = request.get_json()

    if not data or not data.get("detection_result"):
        return jsonify({
            "response": "Data deteksi diperlukan.",
            "success": False,
        }), 400

    service = _get_gemini_service()
    result = service.explain_detection(data["detection_result"])

    return jsonify(result)
