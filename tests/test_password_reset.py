# ============================================================
# tests/test_password_reset.py
# Test fitur Lupa Kata Sandi: permintaan tautan email & reset via token.
# ============================================================

import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from werkzeug.security import generate_password_hash
from app import create_app
import app.routes.auth as auth


USER = {
    "id": "user-123",
    "fullname": "Tiara",
    "email": "dokter@dentai.id",
    "password": generate_password_hash("LamaSekali1"),
    "role": "doctor",
    "status": "approved",
}


class TestPasswordReset(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["SERVER_NAME"] = "localhost"
        self.client = self.app.test_client()

    def _make_token(self, user=USER):
        with self.app.test_request_context():
            return auth._reset_serializer().dumps({
                "uid": user["id"],
                "fp": auth._password_fingerprint(user["password"]),
            })

    def test_login_page_has_forgot_password_link(self):
        html = self.client.get("/auth/login").get_data(as_text=True)
        self.assertIn("/auth/forgot-password", html)
        self.assertIn("Lupa kata sandi?", html)

    @patch("app.routes.auth.send_password_reset_email", return_value={"success": True})
    @patch("app.routes.auth.is_email_configured", return_value=True)
    @patch("app.routes.auth.get_supabase_service")
    def test_forgot_password_sends_email_for_registered_user(self, mock_db_get, _cfg, mock_send):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = USER
        mock_db_get.return_value = db

        resp = self.client.post("/auth/forgot-password", data={"email": "dokter@dentai.id"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Periksa kotak masuk email Anda", resp.get_data(as_text=True))
        mock_send.assert_called_once()
        self.assertIn("/auth/reset-password/", mock_send.call_args.kwargs["reset_url"])

    @patch("app.routes.auth.send_password_reset_email")
    @patch("app.routes.auth.is_email_configured", return_value=True)
    @patch("app.routes.auth.get_supabase_service")
    def test_forgot_password_unknown_email_shows_not_registered(self, mock_db_get, _cfg, mock_send):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = None
        mock_db_get.return_value = db

        html = self.client.post("/auth/forgot-password", data={"email": "tidakada@dentai.id"}).get_data(as_text=True)
        self.assertIn("Email belum terdaftar", html)
        self.assertNotIn("Periksa kotak masuk email Anda", html)
        mock_send.assert_not_called()

    @patch("app.routes.auth.send_password_reset_email")
    @patch("app.routes.auth.is_email_configured", return_value=True)
    @patch("app.routes.auth.get_supabase_service")
    def test_forgot_password_rejected_account_not_sent(self, mock_db_get, _cfg, mock_send):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = dict(USER, status="rejected")
        mock_db_get.return_value = db

        html = self.client.post("/auth/forgot-password", data={"email": "dokter@dentai.id"}).get_data(as_text=True)
        self.assertIn("dinonaktifkan atau ditolak", html)
        mock_send.assert_not_called()

    @patch("app.routes.auth.send_password_reset_email", return_value={"success": False, "message": "smtp down"})
    @patch("app.routes.auth.is_email_configured", return_value=True)
    @patch("app.routes.auth.get_supabase_service")
    def test_forgot_password_send_failure_shows_error(self, mock_db_get, _cfg, _send):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = USER
        mock_db_get.return_value = db

        html = self.client.post("/auth/forgot-password", data={"email": "dokter@dentai.id"}).get_data(as_text=True)
        self.assertIn("Gagal mengirim email", html)
        self.assertNotIn("Periksa kotak masuk email Anda", html)

    @patch("app.routes.auth.is_email_configured", return_value=False)
    def test_forgot_password_without_smtp_shows_error(self, _cfg):
        resp = self.client.post("/auth/forgot-password", data={"email": "dokter@dentai.id"})
        self.assertIn("belum dikonfigurasi", resp.get_data(as_text=True))

    @patch("app.routes.auth.get_supabase_service")
    def test_reset_password_with_valid_token_updates_password(self, mock_db_get):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = USER
        db.reset_doctor_password.return_value = {"success": True}
        mock_db_get.return_value = db
        token = self._make_token()

        self.assertEqual(self.client.get(f"/auth/reset-password/{token}").status_code, 200)
        resp = self.client.post(f"/auth/reset-password/{token}",
                                data={"new_password": "BaruSekali1", "confirm_password": "BaruSekali1"})
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/auth/login", resp.headers["Location"])
        db.reset_doctor_password.assert_called_once_with("user-123", "BaruSekali1")

    @patch("app.routes.auth.get_supabase_service")
    def test_reset_password_mismatch_rejected(self, mock_db_get):
        db = MagicMock()
        db.get_user_for_password_reset.return_value = USER
        mock_db_get.return_value = db
        token = self._make_token()

        resp = self.client.post(f"/auth/reset-password/{token}",
                                data={"new_password": "BaruSekali1", "confirm_password": "Berbeda123"})
        self.assertIn("Konfirmasi kata sandi tidak sesuai", resp.get_data(as_text=True))
        db.reset_doctor_password.assert_not_called()

    @patch("app.routes.auth.get_supabase_service")
    def test_token_invalid_after_password_changed(self, mock_db_get):
        token = self._make_token()
        changed = dict(USER, password=generate_password_hash("SudahDiganti9"))
        db = MagicMock()
        db.get_user_for_password_reset.return_value = changed
        mock_db_get.return_value = db

        resp = self.client.get(f"/auth/reset-password/{token}")
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/auth/forgot-password", resp.headers["Location"])

    @patch("app.routes.auth.ADMIN_CONTACT_EMAIL", "admin@dentai.id")
    def test_forgot_password_has_contact_admin_button(self):
        html = self.client.get("/auth/forgot-password").get_data(as_text=True)
        self.assertIn("Hubungi Admin", html)
        self.assertIn("mailto:admin@dentai.id?subject=", html)

    @patch("app.routes.auth.ADMIN_CONTACT_EMAIL", "")
    def test_contact_admin_hidden_without_email(self):
        html = self.client.get("/auth/forgot-password").get_data(as_text=True)
        self.assertNotIn("Hubungi Admin", html)

    def test_tampered_token_rejected(self):
        resp = self.client.get("/auth/reset-password/token-palsu")
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/auth/forgot-password", resp.headers["Location"])


if __name__ == "__main__":
    unittest.main()
