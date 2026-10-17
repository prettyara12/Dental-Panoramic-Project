"""
Test End-to-End Single Upload Flow & Doctor Ground Truth Upload Endpoint
"""
import io
import json
import shutil
import unittest
from pathlib import Path

import sys
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app import create_app
from configs.config import UPLOAD_FOLDER, PROJECT_ROOT, DEFAULT_BACKBONE


class TestSingleUploadFlow(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config['TESTING'] = True
        self.app.config['WTF_CSRF_ENABLED'] = False
        self.client = self.app.test_client()

    def test_single_upload_auto_gt_resolving(self):
        """Uji alur: upload citra dataset 00_Caries_1.png tanpa berkas label, label harus otomatis terpasang."""
        # Ambil citra uji
        img_source = PROJECT_ROOT / "assets" / "images" / "00_Caries" / "00_Caries_1.png"
        self.assertTrue(img_source.exists(), "Berkas citra uji 00_Caries_1.png harus ada")

        with open(img_source, "rb") as f:
            img_bytes = f.read()

        # Login session
        with self.client.session_transaction() as sess:
            sess['user_id'] = '00000000-0000-0000-0000-000000000001'
            sess['user_email'] = 'doctor@dental.ai'
            sess['user_name'] = 'Dr. Test'

        response = self.client.post(
            "/detect/run",
            data={
                "image": (io.BytesIO(img_bytes), "00_Caries_1.png"),
                "backbone": DEFAULT_BACKBONE,
                "gradcam": "true",
            },
            content_type="multipart/form-data",
            follow_redirects=False
        )

        # Redirect to result page
        self.assertEqual(response.status_code, 302, f"Harus redirect ke /detect/result/<id>, got {response.status_code}")
        redirect_url = response.headers.get("Location", "")
        self.assertIn("/detect/result/", redirect_url)

        result_id = redirect_url.split("/detect/result/")[-1]
        result_dir = UPLOAD_FOLDER / "results" / result_id
        info_json = result_dir / "info.json"
        self.assertTrue(info_json.exists(), "info.json harus terbuat")

        with open(info_json, "r", encoding="utf-8") as f:
            info = json.load(f)

        self.assertTrue(info.get("has_ground_truth"), "Ground truth harus otomatis terdeteksi (True)")
        self.assertGreater(info.get("ground_truth_count", 0), 0, "Ground truth count harus > 0")
        self.assertTrue((result_dir / "result_ground_truth.jpg").exists(), "result_ground_truth.jpg harus ada")

        # GET result page
        res_page = self.client.get(redirect_url)
        self.assertEqual(res_page.status_code, 200)
        self.assertIn(b"Ground Truth", res_page.data)

    def test_doctor_upload_ground_truth_endpoint(self):
        """Uji endpoint dokter mengunggah label .txt baru secara dinamis."""
        img_source = PROJECT_ROOT / "assets" / "images" / "00_Caries" / "00_Caries_1.png"
        with open(img_source, "rb") as f:
            img_bytes = f.read()

        with self.client.session_transaction() as sess:
            sess['user_id'] = '00000000-0000-0000-0000-000000000001'
            sess['user_email'] = 'doctor@dental.ai'
            sess['user_name'] = 'Dr. Test'

        # Upload dengan nama dummy yang belum punya label
        dummy_name = "test_custom_patient_xray.png"
        response = self.client.post(
            "/detect/run",
            data={
                "image": (io.BytesIO(img_bytes), dummy_name),
                "backbone": DEFAULT_BACKBONE,
            },
            content_type="multipart/form-data",
            follow_redirects=False
        )
        self.assertEqual(response.status_code, 302)
        result_id = response.headers.get("Location", "").split("/detect/result/")[-1]

        # Buat label YOLO dummy
        dummy_label_content = "0 0.5 0.5 0.2 0.3\n1 0.3 0.4 0.15 0.25\n"
        upload_resp = self.client.post(
            f"/detect/upload-ground-truth/{result_id}",
            data={
                "ground_truth_label": (io.BytesIO(dummy_label_content.encode("utf-8")), "test_custom_patient_xray.txt")
            },
            content_type="multipart/form-data"
        )
        self.assertEqual(upload_resp.status_code, 200)
        resp_json = upload_resp.get_json()
        self.assertTrue(resp_json.get("success"), f"Upload GT gagal: {resp_json}")
        self.assertEqual(resp_json.get("ground_truth_count"), 2)

        # Cek file tersimpan di assets/labels/
        saved_label = PROJECT_ROOT / "assets" / "labels" / "test_custom_patient_xray.txt"
        self.assertTrue(saved_label.exists(), "Label harus tersimpan di assets/labels/")

        # Cek result_ground_truth.jpg terbentuk
        result_dir = UPLOAD_FOLDER / "results" / result_id
        self.assertTrue((result_dir / "result_ground_truth.jpg").exists())

        # Cleanup dummy saved label
        if saved_label.exists():
            saved_label.unlink()


if __name__ == "__main__":
    unittest.main()
