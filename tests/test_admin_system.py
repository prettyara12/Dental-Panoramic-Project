# ============================================================
# tests/test_admin_system.py
# Verification test suite for Admin role, access control, and doctor management.
# ============================================================

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app


class TestAdminSystem(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["SECRET_KEY"] = "test-secret-key"
        self.client = self.app.test_client()

    def test_admin_blueprint_registered(self):
        """Verifikasi bahwa admin blueprint terdaftar di Flask application."""
        self.assertIn("admin", self.app.blueprints)

    def test_admin_routes_exist(self):
        """Verifikasi URL rules untuk seluruh endpoint admin."""
        rules = [rule.rule for rule in self.app.url_map.iter_rules()]
        self.assertIn("/admin/", rules)
        self.assertIn("/admin/dashboard", rules)
        self.assertIn("/admin/users/<user_id>/approve", rules)
        self.assertIn("/admin/users/<user_id>/reject", rules)
        self.assertIn("/admin/users/<user_id>/reset-password", rules)
        self.assertIn("/admin/users/<user_id>/delete", rules)

    def test_unauthenticated_access_to_admin_redirects_to_login(self):
        """Akses anonim ke /admin harus diarahkan ke /auth/login."""
        response = self.client.get("/admin/", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/auth/login", response.headers["Location"])

    def test_doctor_access_to_admin_denied(self):
        """Pengguna dengan role 'doctor' tidak boleh mengakses /admin dan diarahkan ke /detect/."""
        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-doc-123"
            sess["user_name"] = "Dokter Gigi"
            sess["role"] = "doctor"

        response = self.client.get("/admin/", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/detect/", response.headers["Location"])

    @patch("app.routes.admin.get_supabase_service")
    def test_admin_access_allowed(self, mock_get_supabase):
        """Pengguna dengan role 'admin' diizinkan mengakses /admin/dashboard."""
        mock_db = MagicMock()
        mock_db.get_doctor_stats.return_value = {
            "total": 3, "pending": 1, "approved": 2, "rejected": 0
        }
        mock_db.get_all_doctors.return_value = [
            {
                "id": "doc-1",
                "fullname": "Tiara Pretty",
                "email": "tiara@dentai.id",
                "role": "doctor",
                "status": "approved",
                "str_number": "/static/uploads/str_documents/str_doc1.pdf",
                "clinic_institution": "RSGM Unhas",
                "created_at": "2026-05-01T10:00:00",
                "avatar_url": None,
            },
            {
                "id": "doc-2",
                "fullname": "Calon Dokter",
                "email": "calon@dentai.id",
                "role": "doctor",
                "status": "pending",
                "str_number": "/static/uploads/str_documents/str_doc2.jpg",
                "clinic_institution": "Klinik Gigi Sehat",
                "created_at": "2026-05-02T10:00:00",
                "avatar_url": None,
            }
        ]
        mock_get_supabase.return_value = mock_db

        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-admin-999"
            sess["user_name"] = "Administrator DentAI"
            sess["role"] = "admin"

        response = self.client.get("/admin/", follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Panel Kontrol Administrator", content)
        self.assertIn("Menunggu Approval", content)
        self.assertIn("Tiara Pretty", content)
        self.assertIn("Calon Dokter", content)
        self.assertIn("Cek Berkas STR", content)

    @patch("app.routes.admin.get_supabase_service")
    def test_admin_approve_doctor(self, mock_get_supabase):
        """Admin dapat menyetujui dokter yang pending."""
        mock_db = MagicMock()
        mock_db.approve_doctor.return_value = {"success": True, "message": "Akun disetujui."}
        mock_get_supabase.return_value = mock_db

        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-admin-999"
            sess["role"] = "admin"

        response = self.client.post("/admin/users/doc-2/approve", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        mock_db.approve_doctor.assert_called_once_with("doc-2")

    @patch("app.routes.admin.get_supabase_service")
    def test_admin_reject_doctor(self, mock_get_supabase):
        """Admin dapat menolak atau menonaktifkan akun dokter."""
        mock_db = MagicMock()
        mock_db.reject_doctor.return_value = {"success": True, "message": "Akun ditolak."}
        mock_get_supabase.return_value = mock_db

        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-admin-999"
            sess["role"] = "admin"

        response = self.client.post("/admin/users/doc-2/reject", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        mock_db.reject_doctor.assert_called_once_with("doc-2")

    @patch("app.routes.admin.get_supabase_service")
    def test_admin_reset_password(self, mock_get_supabase):
        """Admin dapat mereset password dokter."""
        mock_db = MagicMock()
        mock_db.reset_doctor_password.return_value = {"success": True, "message": "Password direset."}
        mock_get_supabase.return_value = mock_db

        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-admin-999"
            sess["role"] = "admin"

        response = self.client.post(
            "/admin/users/doc-2/reset-password",
            data={"new_password": "NewSecretPass#123", "doctor_email": "calon@dentai.id"},
            follow_redirects=False
        )
        self.assertEqual(response.status_code, 302)
        mock_db.reset_doctor_password.assert_called_once_with("doc-2", "NewSecretPass#123")

    @patch("app.routes.admin.get_supabase_service")
    def test_admin_delete_doctor(self, mock_get_supabase):
        """Admin dapat menghapus akun dokter permanen."""
        mock_db = MagicMock()
        mock_db.delete_doctor.return_value = {"success": True, "message": "Akun dihapus."}
        mock_get_supabase.return_value = mock_db

        with self.client.session_transaction() as sess:
            sess["user_id"] = "mock-admin-999"
            sess["role"] = "admin"

        response = self.client.post(
            "/admin/users/doc-2/delete",
            data={"doctor_name": "Calon Dokter"},
            follow_redirects=False
        )
        self.assertEqual(response.status_code, 302)
        mock_db.delete_doctor.assert_called_once_with("doc-2")

    def test_register_page_has_file_upload_and_clinic(self):
        """Halaman registrasi memiliki input file str_document dan clinic_institution serta info verifikasi."""
        response = self.client.get("/auth/register")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn('name="str_document"', content)
        self.assertIn('name="clinic_institution"', content)
        self.assertIn('enctype="multipart/form-data"', content)
        self.assertIn("Verifikasi Keanggotaan Medis", content)

    @patch("app.routes.auth.get_supabase_service")
    def test_register_requires_file_and_clinic(self, mock_get_supabase):
        """Pendaftaran tanpa file STR atau klinik harus ditolak."""
        response = self.client.post(
            "/auth/register",
            data={
                "fullname": "drg. Baru",
                "email": "baru@dentai.id",
                "password": "Password123#",
                "clinic_institution": "",
            },
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("wajib diisi", content)

    @patch("app.routes.auth.get_supabase_service")
    def test_register_with_str_file_succeeds(self, mock_get_supabase):
        """Pendaftaran dengan file STR valid dan klinik berhasil."""
        mock_db = MagicMock()
        mock_db.sign_up.return_value = {
            "success": True,
            "user": {"id": "new-user-123", "status": "pending"}
        }
        mock_get_supabase.return_value = mock_db

        dummy_file = (io.BytesIO(b"%PDF-1.4 mock pdf content"), "str_dokter.pdf")
        response = self.client.post(
            "/auth/register",
            data={
                "fullname": "drg. Tiara Pretty",
                "email": "tiara.pretty@dentai.id",
                "password": "Password123#",
                "confirm_password": "Password123#",
                "clinic_institution": "RSGM Unhas",
                "str_document": dummy_file,
            },
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/auth/login", response.headers["Location"])
        mock_db.sign_up.assert_called_once()

    @patch("app.routes.auth.get_supabase_service")
    def test_register_rejects_mismatched_password_confirmation(self, mock_get_supabase):
        """Pendaftaran dengan konfirmasi kata sandi berbeda harus ditolak."""
        mock_db = MagicMock()
        mock_get_supabase.return_value = mock_db

        dummy_file = (io.BytesIO(b"%PDF-1.4 mock pdf content"), "str_dokter.pdf")
        response = self.client.post(
            "/auth/register",
            data={
                "fullname": "drg. Tiara Pretty",
                "email": "tiara.pretty@dentai.id",
                "password": "Password123#",
                "confirm_password": "Berbeda123#",
                "clinic_institution": "RSGM Unhas",
                "str_document": dummy_file,
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Konfirmasi kata sandi tidak sesuai", response.data.decode("utf-8"))
        mock_db.sign_up.assert_not_called()

    @patch("app.routes.auth.get_supabase_service")
    def test_admin_login_redirects_to_admin_dashboard(self, mock_get_supabase):
        """Login akun dengan role 'admin' harus diarahkan ke /admin."""
        mock_db = MagicMock()
        mock_db.sign_in.return_value = {
            "success": True,
            "user": {
                "id": "admin-123",
                "fullname": "Administrator DentAI",
                "email": "admin@dentai.id",
                "role": "admin",
                "status": "approved",
                "avatar_url": None,
            }
        }
        mock_get_supabase.return_value = mock_db

        response = self.client.post(
            "/auth/login",
            data={"email": "admin@dentai.id", "password": "AdminDentAI#2026"},
            follow_redirects=False
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/admin", response.headers["Location"])


if __name__ == "__main__":
    unittest.main()
