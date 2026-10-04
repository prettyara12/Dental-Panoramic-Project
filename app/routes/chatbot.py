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
    """Halaman chatbot. Mendukung query parameter ?result_id=... untuk konteks pemeriksaan aktif."""
    user_id = session.get("user_id")
    result_id = request.args.get("result_id")
    db = _get_supabase_service()
    recent_history = db.get_history(user_id=user_id, limit=5)

    active_record = None
    if result_id:
        active_record = db.get_detection_by_id(result_id, user_id=user_id)

    return render_template(
        "chatbot.html",
        recent_history=recent_history,
        active_record=active_record,
        result_id=result_id,
    )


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
            "result_id": "a3a35c7d",     // opsional: kunci konteks pada rekam spesifik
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

    user_detection_context = data.get("detection_context")
    result_id = data.get("result_id")
    record = None
    db_chat_history = []

    if result_id:
        record = db.get_detection_by_id(result_id, user_id=user_id)
        if record:
            db_chat_history = record.get("chat_history") or []
            user_detection_context = {
                "result_id": result_id,
                "disease_class": record.get("disease_class", []),
                "confidence_score": record.get("confidence_score", 0),
                "gemini_analysis": record.get("gemini_analysis", ""),
                "original_image": record.get("original_image", ""),
                "created_at": record.get("created_at", ""),
                "user_name": user_name,
            }

    if not user_detection_context:
        user_history = db.get_history(user_id=user_id, limit=10)
        if user_history:
            latest = user_history[0]
            user_detection_context = {
                "result_id": latest.get("result_id", ""),
                "disease_class": latest.get("disease_class", []),
                "confidence_score": latest.get("confidence_score", 0),
                "gemini_analysis": latest.get("gemini_analysis", ""),
                "original_image": latest.get("original_image", ""),
                "created_at": latest.get("created_at", ""),
                "user_name": user_name,
                "total_history": len(user_history),
            }

    # Gunakan riwayat dari request jika ada, atau gunakan yang tersimpan di DB
    effective_history = data.get("history") or db_chat_history

    service = _get_gemini_service()
    result = service.chat(
        message=data["message"],
        detection_context=user_detection_context,
        history=effective_history,
    )

    # Simpan riwayat chat ke Supabase jika ada result_id dan request berhasil
    if result.get("success") and result_id and record:
        new_history = list(db_chat_history)
        new_history.append({"role": "user", "content": data["message"].strip()})
        new_history.append({"role": "model", "content": result.get("response", "")})
        db.update_chat_history(result_id=result_id, chat_history=new_history, user_id=user_id)
        result["saved_history"] = new_history

    return jsonify(result)


@chatbot_bp.route("/reset", methods=["POST"])
@login_required
def reset_chat():
    """
    API endpoint untuk mereset riwayat percakapan pada rekam pemeriksaan tertentu.
    """
    data = request.get_json() or {}
    result_id = data.get("result_id")
    if not result_id:
        return jsonify({"success": False, "message": "result_id diperlukan."}), 400

    user_id = session.get("user_id")
    db = _get_supabase_service()
    success = db.update_chat_history(result_id=result_id, chat_history=[], user_id=user_id)
    return jsonify({"success": success})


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
