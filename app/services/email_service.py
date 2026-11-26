# ============================================================
# app/services/email_service.py
# Pengiriman email via SMTP (dipakai untuk tautan reset kata sandi).
# ============================================================

import html
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr
from typing import Dict, Any

from configs.config import (
    SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD,
    SMTP_USE_TLS, MAIL_SENDER,
)


def is_email_configured() -> bool:
    """True jika kredensial SMTP minimum sudah diisi di .env."""
    return bool(SMTP_HOST and MAIL_SENDER)


def send_email(to_address: str, subject: str, text_body: str, html_body: str = "") -> Dict[str, Any]:
    """Kirim satu email. Mengembalikan {"success": bool, "message": str}."""
    if not is_email_configured():
        return {"success": False, "message": "Layanan email (SMTP) belum dikonfigurasi."}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr(("DentAI", MAIL_SENDER))
    msg["To"] = to_address
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    try:
        context = ssl.create_default_context()
        if SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=context, timeout=20) as server:
                if SMTP_USERNAME:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
                if SMTP_USE_TLS:
                    server.starttls(context=context)
                if SMTP_USERNAME:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        return {"success": True, "message": "Email terkirim."}
    except Exception as e:
        print(f"[EmailService] Gagal mengirim email: {e}")
        return {"success": False, "message": str(e)}


def send_password_reset_email(to_address: str, fullname: str, reset_url: str, expires_minutes: int) -> Dict[str, Any]:
    """Kirim email berisi tautan reset kata sandi DentAI."""
    name = (fullname or "").strip() or "Dokter"
    subject = "Atur Ulang Kata Sandi Akun DentAI"
    text_body = (
        f"Halo {name},\n\n"
        "Kami menerima permintaan untuk mengatur ulang kata sandi akun DentAI Anda.\n"
        f"Buka tautan berikut untuk membuat kata sandi baru (berlaku {expires_minutes} menit):\n\n"
        f"{reset_url}\n\n"
        "Jika Anda tidak meminta pengaturan ulang, abaikan email ini. Kata sandi Anda tidak akan berubah.\n\n"
        "Salam,\nTim DentAI"
    )
    safe_name = html.escape(name)
    safe_url = html.escape(reset_url, quote=True)
    html_body = f"""\
<div style="font-family: Inter, Arial, sans-serif; color: #0f172a; max-width: 520px; margin: 0 auto;">
  <h2 style="color: #0f4c81; margin-bottom: 8px;">Atur Ulang Kata Sandi</h2>
  <p>Halo {safe_name},</p>
  <p>Kami menerima permintaan untuk mengatur ulang kata sandi akun <strong>DentAI</strong> Anda.
     Klik tombol di bawah untuk membuat kata sandi baru. Tautan berlaku <strong>{expires_minutes} menit</strong>.</p>
  <p style="margin: 24px 0;">
    <a href="{safe_url}" style="background: #0f4c81; color: #ffffff; padding: 12px 22px; border-radius: 8px; text-decoration: none; font-weight: 600;">Atur Ulang Kata Sandi</a>
  </p>
  <p style="font-size: 13px; color: #64748b;">Jika tombol tidak berfungsi, salin tautan ini ke browser:<br>
     <span style="word-break: break-all;">{safe_url}</span></p>
  <p style="font-size: 13px; color: #64748b;">Jika Anda tidak meminta pengaturan ulang, abaikan email ini. Kata sandi Anda tidak akan berubah.</p>
</div>"""
    return send_email(to_address, subject, text_body, html_body)
