# ============================================================
# app/routes/auth.py
# Routes untuk fungsionalitas Autentikasi (Sign Up, Sign In, Sign Out, Profile)
# ============================================================

import os
import time
from functools import wraps
from pathlib import Path
from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
from app.services.supabase_service import SupabaseService

auth_bp = Blueprint("auth", __name__)
_supabase_service = None

AVATARS_FOLDER = Path("app/static/uploads/avatars")
ALLOWED_AVATAR_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

STR_DOCS_FOLDER = Path("app/static/uploads/str_documents")
ALLOWED_STR_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_STR_FILE_SIZE = 5 * 1024 * 1024  # 5 MB


def get_supabase_service():
    global _supabase_service
    if _supabase_service is None:
        _supabase_service = SupabaseService()
    return _supabase_service


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Silakan login terlebih dahulu untuk mengakses halaman ini.", "error")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    """Decorator khusus untuk melindungi endpoint yang hanya boleh diakses Admin."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Silakan login sebagai Administrator terlebih dahulu.", "error")
            return redirect(url_for("auth.login"))
        if session.get("role") != "admin":
            flash("Akses ditolak. Halaman ini khusus untuk Administrator.", "error")
            return redirect(url_for("detection.upload_page"))
        return f(*args, **kwargs)
    return decorated_function


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        if session.get("role") == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("detection.upload_page"))
        
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        
        if not email or not password:
            flash("Email dan Password harus diisi.", "error")
            return render_template("login.html")
            
        db = get_supabase_service()
        result = db.sign_in(email, password)
        
        if result["success"]:
            user = result["user"]
            session["user_id"] = user["id"]
            session["user_name"] = user["fullname"]
            session["user_email"] = user.get("email") or ""
            session["role"] = user.get("role", "doctor")
            session["avatar_url"] = user.get("avatar_url") or ""

            if session["role"] == "admin":
                flash(f"Selamat datang Administrator, {user['fullname']}!", "success")
                return redirect(url_for("admin.dashboard"))

            flash(f"Login berhasil! Selamat datang, drg. {user['fullname']}.", "success")
            return redirect(url_for("detection.upload_page"))
        else:
            flash(result["message"], "error")
            
    return render_template("login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        if session.get("role") == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("detection.upload_page"))
        
    if request.method == "POST":
        fullname = (request.form.get("fullname") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        clinic_institution = (request.form.get("clinic_institution") or "").strip()
        
        if not fullname or not email or not password or not clinic_institution:
            flash("Nama lengkap, email, kata sandi, dan instansi/klinik wajib diisi.", "error")
            return render_template("register.html")

        # Validasi file dokumen STR / SIP
        str_file = request.files.get("str_document")
        if not str_file or not str_file.filename:
            flash("Berkas dokumen STR / SIP wajib diunggah (format PDF, PNG, atau JPG).", "error")
            return render_template("register.html")

        ext = Path(str_file.filename).suffix.lower()
        if ext not in ALLOWED_STR_EXTENSIONS:
            flash("Format file STR/SIP tidak didukung. Harap unggah berkas PDF, PNG, atau JPG.", "error")
            return render_template("register.html")

        # Validasi ukuran berkas (Maks 5 MB)
        str_file.seek(0, os.SEEK_END)
        file_size = str_file.tell()
        str_file.seek(0)
        if file_size > MAX_STR_FILE_SIZE:
            flash("Ukuran file dokumen STR/SIP melebihi batas maksimal 5 MB.", "error")
            return render_template("register.html")

        # Simpan file STR/SIP
        STR_DOCS_FOLDER.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        clean_name = secure_filename(str_file.filename) or f"dokumen{ext}"
        saved_filename = f"str_{timestamp}_{clean_name}"
        target_path = STR_DOCS_FOLDER / saved_filename
        str_file.save(str(target_path))
        str_document_url = f"/static/uploads/str_documents/{saved_filename}"

        db = get_supabase_service()
        result = db.sign_up(
            fullname=fullname,
            email=email,
            password=password,
            str_number=str_document_url,
            clinic_institution=clinic_institution,
        )
        
        if result["success"]:
            flash(
                "Pendaftaran berhasil! Akun Anda sedang menunggu verifikasi & persetujuan (approval) oleh Administrator sebelum dapat digunakan.",
                "success"
            )
            return redirect(url_for("auth.login"))
        else:
            flash(result["message"], "error")
            
    return render_template("register.html")


@auth_bp.route("/logout")
def logout():
    session.pop("user_id", None)
    session.pop("user_name", None)
    session.pop("user_email", None)
    session.pop("role", None)
    session.pop("avatar_url", None)
    flash("Anda berhasil keluar dari sistem.", "success")
    return redirect(url_for("auth.login"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """Halaman manajemen profil pengguna (dokter / admin)."""
    db = get_supabase_service()
    user_id = session.get("user_id")

    if request.method == "POST":
        fullname = (request.form.get("fullname") or "").strip()
        if not fullname:
            flash("Nama lengkap tidak boleh kosong.", "error")
            return redirect(url_for("auth.profile"))

        avatar_url = None
        # Proses unggah foto profil jika ada
        if "avatar" in request.files:
            file = request.files["avatar"]
            if file and file.filename:
                ext = Path(file.filename).suffix.lower()
                if ext not in ALLOWED_AVATAR_EXTENSIONS:
                    flash("Format file foto tidak didukung. Gunakan JPG, PNG, atau WEBP.", "error")
                    return redirect(url_for("auth.profile"))

                AVATARS_FOLDER.mkdir(parents=True, exist_ok=True)
                timestamp = int(time.time())
                safe_name = f"avatar_{user_id[:8]}_{timestamp}{ext}"
                target_path = AVATARS_FOLDER / safe_name
                file.save(str(target_path))
                avatar_url = f"/static/uploads/avatars/{safe_name}"

        res = db.update_profile(user_id, fullname=fullname, avatar_url=avatar_url)
        if res.get("success"):
            session["user_name"] = fullname
            if avatar_url:
                session["avatar_url"] = avatar_url
            flash("Data profil berhasil diperbarui.", "success")
        else:
            flash(f"Gagal memperbarui profil: {res.get('message', 'Terjadi kesalahan')}", "error")

        return redirect(url_for("auth.profile"))

    # GET method
    user = db.get_user_by_id(user_id)
    if not user:
        flash("Data pengguna tidak ditemukan.", "error")
        return redirect(url_for("auth.logout"))

    stats = db.get_user_stats(user_id)
    # Sinkronisasi session avatar_url dengan db
    if user.get("avatar_url"):
        session["avatar_url"] = user.get("avatar_url")

    return render_template(
        "profile.html",
        user=user,
        stats=stats,
    )


@auth_bp.route("/profile/password", methods=["POST"])
@login_required
def change_password():
    """Perbarui kata sandi akun pengguna."""
    db = get_supabase_service()
    user_id = session.get("user_id")

    current_password = request.form.get("current_password") or ""
    new_password = request.form.get("new_password") or ""
    confirm_password = request.form.get("confirm_password") or ""

    if not current_password or not new_password or not confirm_password:
        flash("Semua kolom kata sandi wajib diisi.", "error")
        return redirect(url_for("auth.profile"))

    if new_password != confirm_password:
        flash("Konfirmasi kata sandi baru tidak sesuai.", "error")
        return redirect(url_for("auth.profile"))

    if len(new_password) < 6:
        flash("Kata sandi baru minimal 6 karakter.", "error")
        return redirect(url_for("auth.profile"))

    res = db.update_password(user_id, current_password, new_password)
    if res.get("success"):
        flash("Kata sandi berhasil diperbarui.", "success")
    else:
        flash(res.get("message", "Gagal memperbarui kata sandi."), "error")

    return redirect(url_for("auth.profile"))
