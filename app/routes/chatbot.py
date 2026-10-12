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


import uuid

@chatbot_bp.route("/")
@login_required
def chat_page():
    """Halaman chatbot. Mendukung query parameter ?result_id=... atau ?session_id=..."""
    user_id = session.get("user_id")
    result_id = request.args.get("result_id")
    session_id = request.args.get("session_id")
    db = _get_supabase_service()
    recent_history = db.get_history(user_id=user_id, limit=5)

    active_record = None
    active_session = None
    if result_id:
        active_record = db.get_detection_by_id(result_id, user_id=user_id)
    elif session_id:
        active_session = db.get_chat_session(session_id, user_id=user_id)

    return render_template(
        "chatbot.html",
        recent_history=recent_history,
        active_record=active_record,
        active_session=active_session,
        result_id=result_id,
        session_id=session_id,
    )


@chatbot_bp.route("/sessions", methods=["GET"])
@login_required
def get_sessions():
    """Mengembalikan daftar seluruh sesi konsultasi pengguna (pemeriksaan + konsultasi umum)."""
    user_id = session.get("user_id")
    db = _get_supabase_service()
    sessions = db.get_all_chat_sessions(user_id=user_id)
    return jsonify({"success": True, "sessions": sessions})


@chatbot_bp.route("/session/<session_id>", methods=["GET"])
@login_required
def get_session_detail(session_id: str):
    """Mengambil riwayat percakapan dan metadata lengkap satu sesi tertentu secara seamless."""
    user_id = session.get("user_id")
    db = _get_supabase_service()

    # 1. Cek sesi konsultasi umum
    cs = db.get_chat_session(session_id, user_id=user_id)
    if cs:
        return jsonify({
            "success": True,
            "session": {
                "id": cs["session_id"],
                "session_id": cs["session_id"],
                "type": "general",
                "title": cs.get("title") or "Konsultasi Umum",
                "subtitle": "Konsultasi Klinis Bebas",
                "disease_class": [],
                "created_at": cs.get("updated_at") or cs.get("created_at") or "",
                "chat_history": cs.get("chat_history") or [],
            }
        })

    # 2. Cek rekam pemeriksaan radiografik
    record = db.get_detection_by_id(session_id, user_id=user_id)
    if record:
        subtitle_str = ", ".join(record.get("disease_class") or []) if record.get("disease_class") else "Normal / Tidak ada kelainan"
        return jsonify({
            "success": True,
            "session": {
                "id": record["result_id"],
                "session_id": record["result_id"],
                "type": "examination",
                "title": f"Pemeriksaan #{record['result_id']}",
                "subtitle": subtitle_str,
                "disease_class": record.get("disease_class") or [],
                "created_at": record.get("created_at") or "",
                "chat_history": record.get("chat_history") or [],
                "original_image": record.get("original_image") or "",
                "detection_context": {
                    "result_id": record["result_id"],
                    "disease_class": record.get("disease_class", []),
                    "confidence_score": record.get("confidence_score", 0),
                    "gemini_analysis": record.get("gemini_analysis", ""),
                }
            }
        })

    return jsonify({"success": False, "message": "Sesi percakapan tidak ditemukan."}), 404


@chatbot_bp.route("/session/<session_id>", methods=["DELETE"])
@login_required
def delete_session(session_id: str):
    """Hapus sesi obrolan umum atau reset riwayat obrolan pemeriksaan."""
    user_id = session.get("user_id")
    db = _get_supabase_service()

    # Cek apakah chat_sessions
    cs = db.get_chat_session(session_id, user_id=user_id)
    if cs:
        deleted = db.delete_chat_session(session_id, user_id=user_id)
        return jsonify({"success": deleted})

    # Cek apakah history
    record = db.get_detection_by_id(session_id, user_id=user_id)
    if record:
        updated = db.update_chat_history(session_id, [], user_id=user_id)
        return jsonify({"success": updated})

    return jsonify({"success": False, "message": "Sesi tidak ditemukan."}), 404


@chatbot_bp.route("/send", methods=["POST"])
@login_required
def send_message():
    """
    API endpoint untuk mengirim pesan ke chatbot.
    Mendukung konsultasi terikat rekam medis (result_id) dan konsultasi umum (session_id).
    Jika belum ada sesi, otomatis membuat session_id baru dengan judul otomatis.
    """
    data = request.get_json()

    if not data or not data.get("message"):
        return jsonify({
            "response": "Pesan tidak boleh kosong.",
            "success": False,
        }), 400

    user_id = session.get("user_id")
    user_name = session.get("user_name", "Dokter")
    db = _get_supabase_service()

    user_detection_context = data.get("detection_context")
    result_id = data.get("result_id")
    session_id = data.get("session_id")

    record = None
    chat_sess_record = None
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
    elif session_id:
        chat_sess_record = db.get_chat_session(session_id, user_id=user_id)
        if chat_sess_record:
            db_chat_history = chat_sess_record.get("chat_history") or []
            user_detection_context = {
                "user_name": user_name,
                "is_general_consultation": True,
            }

    if not user_detection_context:
        user_detection_context = {
            "user_name": user_name,
            "is_general_consultation": True,
        }

    # Gunakan riwayat dari request jika ada, atau gunakan yang tersimpan di DB
    effective_history = data.get("history") or db_chat_history

    service = _get_gemini_service()
    result = service.chat(
        message=data["message"],
        detection_context=user_detection_context,
        history=effective_history,
    )

    # Simpan riwayat chat ke Supabase jika request berhasil
    if result.get("success"):
        new_history = list(db_chat_history)
        new_history.append({"role": "user", "content": data["message"].strip()})
        new_history.append({"role": "model", "content": result.get("response", "")})
        result["saved_history"] = new_history

        if result_id and record:
            db.update_chat_history(result_id=result_id, chat_history=new_history, user_id=user_id)
            result["result_id"] = result_id
            result["session_type"] = "examination"
        elif session_id and chat_sess_record:
            db.update_chat_session_history(session_id=session_id, chat_history=new_history, user_id=user_id)
            result["session_id"] = session_id
            result["session_title"] = chat_sess_record.get("title", "")
            result["session_type"] = "general"
        else:
            # Otomatis buat sesi konsultasi umum baru
            new_session_id = f"sess_{uuid.uuid4().hex[:8]}"
            first_msg = data["message"].strip()
            auto_title = first_msg[:42] + ("..." if len(first_msg) > 42 else "")
            db.create_chat_session(
                user_id=user_id,
                session_id=new_session_id,
                title=auto_title,
                chat_history=new_history,
            )
            result["session_id"] = new_session_id
            result["session_title"] = auto_title
            result["session_type"] = "general"

    return jsonify(result)


@chatbot_bp.route("/reset", methods=["POST"])
@login_required
def reset_chat():
    """
    API endpoint untuk mereset riwayat percakapan pada rekam pemeriksaan atau sesi umum.
    """
    data = request.get_json() or {}
    result_id = data.get("result_id")
    session_id = data.get("session_id")
    user_id = session.get("user_id")
    db = _get_supabase_service()

    if result_id:
        success = db.update_chat_history(result_id=result_id, chat_history=[], user_id=user_id)
        return jsonify({"success": success})
    elif session_id:
        success = db.update_chat_session_history(session_id=session_id, chat_history=[], user_id=user_id)
        return jsonify({"success": success})

    return jsonify({"success": False, "message": "ID sesi tidak diberikan."}), 400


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
