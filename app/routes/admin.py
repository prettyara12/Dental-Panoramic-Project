# ============================================================
# app/routes/admin.py
# Routes untuk fungsionalitas Admin (Kelola akun dokter, approval, reset password)
# ============================================================

from flask import Blueprint, render_template, request, redirect, url_for, flash, session
from app.routes.auth import admin_required
from app.services.supabase_service import get_supabase_service

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/")
@admin_bp.route("/dashboard")
@admin_required
def dashboard():
    """Halaman dashboard administrasi kelola akun dokter."""
    status_filter = request.args.get("status", "all").strip().lower()
    search_query = request.args.get("q", "").strip()

    db = get_supabase_service()
    stats = db.get_doctor_stats()
    doctors = db.get_all_doctors(status_filter=status_filter, search_query=search_query)

    return render_template(
        "admin/dashboard.html",
        doctors=doctors,
        stats=stats,
        current_status=status_filter,
        search_query=search_query,
    )


@admin_bp.route("/users/<user_id>/approve", methods=["POST"])
@admin_required
def approve_user(user_id: str):
    """Setujui akun dokter yang berstatus pending agar dapat login ke sistem."""
    db = get_supabase_service()
    res = db.approve_doctor(user_id)
    if res.get("success"):
        flash("Akun dokter berhasil disetujui (Approved). Dokter sekarang dapat login ke sistem.", "success")
    else:
        flash(f"Gagal menyetujui akun dokter: {res.get('message', 'Terjadi kesalahan')}", "error")

    status_filter = request.args.get("status", "all")
    return redirect(url_for("admin.dashboard", status=status_filter))


@admin_bp.route("/users/<user_id>/reject", methods=["POST"])
@admin_required
def reject_user(user_id: str):
    """Tolak atau nonaktifkan akun dokter."""
    db = get_supabase_service()
    res = db.reject_doctor(user_id)
    if res.get("success"):
        flash("Akun dokter telah ditolak / dinonaktifkan.", "success")
    else:
        flash(f"Gagal menonaktifkan akun: {res.get('message', 'Terjadi kesalahan')}", "error")

    status_filter = request.args.get("status", "all")
    return redirect(url_for("admin.dashboard", status=status_filter))


@admin_bp.route("/users/<user_id>/reset-password", methods=["POST"])
@admin_required
def reset_password(user_id: str):
    """Reset password akun dokter oleh Admin."""
    new_password = (request.form.get("new_password") or "").strip()
    doctor_email = (request.form.get("doctor_email") or "").strip()

    if not new_password or len(new_password) < 6:
        flash("Password baru minimal harus 6 karakter.", "error")
        return redirect(url_for("admin.dashboard"))

    db = get_supabase_service()
    res = db.reset_doctor_password(user_id, new_password)
    if res.get("success"):
        msg = f"Password akun dokter ({doctor_email or user_id}) berhasil direset menjadi: '{new_password}'. Harap bagikan password ini kepada dokter bersangkutan."
        flash(msg, "success")
    else:
        flash(f"Gagal mereset password: {res.get('message', 'Terjadi kesalahan')}", "error")

    status_filter = request.args.get("status", "all")
    return redirect(url_for("admin.dashboard", status=status_filter))


@admin_bp.route("/users/<user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id: str):
    """Hapus akun dokter secara permanen dari sistem."""
    doctor_name = (request.form.get("doctor_name") or "Dokter").strip()
    db = get_supabase_service()
    res = db.delete_doctor(user_id)
    if res.get("success"):
        flash(f"Akun dokter {doctor_name} berhasil dihapus permanen dari basis data.", "success")
    else:
        flash(f"Gagal menghapus akun: {res.get('message', 'Terjadi kesalahan')}", "error")

    status_filter = request.args.get("status", "all")
    return redirect(url_for("admin.dashboard", status=status_filter))

