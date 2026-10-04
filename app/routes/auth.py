# ============================================================
# app/routes/auth.py
# Routes untuk fungsionalitas Autentikasi (Sign Up, Sign In, Sign Out)
# ============================================================

from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from functools import wraps
from app.services.supabase_service import SupabaseService

auth_bp = Blueprint("auth", __name__)
_supabase_service = None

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

@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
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
            session["user_id"] = result["user"]["id"]
            session["user_name"] = result["user"]["fullname"]
            flash("Login berhasil!", "success")
            return redirect(url_for("detection.upload_page"))
        else:
            flash(result["message"], "error")
            
    return render_template("login.html")

@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("detection.upload_page"))
        
    if request.method == "POST":
        fullname = (request.form.get("fullname") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        
        if not fullname or not email or not password:
            flash("Semua field harus diisi.", "error")
            return render_template("register.html")
            
        db = get_supabase_service()
        result = db.sign_up(fullname, email, password)
        
        if result["success"]:
            flash("Registrasi berhasil! Silakan login.", "success")
            return redirect(url_for("auth.login"))
        else:
            flash(result["message"], "error")
            
    return render_template("register.html")

@auth_bp.route("/logout")
def logout():
    session.pop("user_id", None)
    session.pop("user_name", None)
    flash("Anda berhasil logout.", "success")
    return redirect(url_for("auth.login"))
