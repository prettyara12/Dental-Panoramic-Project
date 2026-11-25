# Pengujian (Testing)

Seluruh pengujian berada di folder [`tests/`](../tests). Sebagian memakai `pytest`, sebagian `unittest` (juga dapat dijalankan oleh pytest).

---

## 1. Ringkasan Suite

| Berkas | Framework | Jumlah test | Cakupan |
|---|---|:--:|---|
| `test_phase1.py` | pytest | 37 | Preprocessing (load, letterbox, normalisasi, tensor), konversi koordinat, augmentasi, `DentalDataset`, collate |
| `test_phase2.py` | pytest | 58 | Blok `ConvBnAct`, `Bottleneck`, `C2f`, `SPPF`, `Concat`, `ResNetBackbone`, `PANFPN`, `DFL`, `DetectionHead`, `YOLOv8ResNet`, loss CIoU/DFL/YOLOv8, end-to-end |
| `test_phase3.py` | pytest | 32 | `GradCAM`, `GradCAMPlusPlus`, pencarian layer target, colormap, overlay heatmap, gambar deteksi |
| `test_ground_truth.py` | pytest (fungsi) | 8 | Parser label YOLO (kotak & poligon), render ground truth, grid komparasi |
| `test_admin_system.py` | unittest | 13 | Peran Admin, kontrol akses, persetujuan/penolakan dokter, reset sandi |
| `test_e2e_single_upload.py` | unittest | 2 | Unggah tunggal dengan resolusi ground truth otomatis melalui Flask test client |
| `verify_project.py` | skrip | | Verifikasi struktur proyek |

Total: **150** fungsi test.

## 2. Menjalankan

`pytest` belum termasuk `requirements.txt`; pasang sekali di virtual environment:

```powershell
venv\Scripts\pip install pytest
```

Seluruh suite:

```powershell
venv\Scripts\python -m pytest tests -v
```

Per berkas:

```powershell
venv\Scripts\python -m pytest tests/test_phase3.py -v
```

Suite `unittest` tanpa pytest:

```powershell
venv\Scripts\python -m unittest tests.test_admin_system
```

Verifikasi struktur proyek:

```powershell
venv\Scripts\python tests\verify_project.py
```

## 3. Hasil Terakhir

| Tanggal | Suite | Hasil |
|---|---|---|
| 26 Nov 2026 | `tests.test_admin_system` (unittest) | 13 test, **OK** (3,1 s) |

Suite lain memerlukan `pytest`; catat hasilnya di tabel ini setiap kali dijalankan.

## 4. Pengujian Manual (UAT)

| ID | Skenario | Langkah | Hasil yang diharapkan |
|---|---|---|---|
| UAT-01 | Registrasi | Daftar dengan STR/SIP PDF ≤ 5 MB | Flash sukses, akun `pending` |
| UAT-02 | Registrasi berkas salah | Unggah `.docx` atau > 5 MB | Flash galat, akun tidak dibuat |
| UAT-03 | Login pending | Login akun baru | Pesan menunggu persetujuan |
| UAT-04 | Approval | Admin klik Setujui, dokter login | Dokter masuk ke `/detect/` |
| UAT-05 | Deteksi OPG | Unggah radiograf panoramik + Grad-CAM | Garis scan tampil di citra; halaman hasil dengan 4 tab |
| UAT-06 | Tolak foto biasa | Unggah foto berwarna | Pesan "Sistem Menolak Citra", tidak ada rekam |
| UAT-07 | Interpretasi AI | Buka halaman hasil | Skeleton lalu interpretasi; muat ulang menampilkan versi cache |
| UAT-08 | Chat pemeriksaan | Kirim pertanyaan di halaman hasil | Jawaban berbahasa Indonesia, sapaan sesuai jam WITA |
| UAT-09 | Chat di luar topik | Tanyakan resep masakan | AI menolak dengan santun |
| UAT-10 | Ground truth | Unggah `.txt` YOLO di tab Ground Truth | Visualisasi GT dan komparasi 3 panel |
| UAT-11 | Riwayat | Hapus satu rekam | Rekam hilang dari tabel |
| UAT-12 | Isolasi data | Dokter B membuka `/detect/result/<id milik A>` | Dialihkan, "Hasil deteksi tidak ditemukan" |
| UAT-13 | Akses Admin | Dokter membuka `/admin/dashboard` | Akses ditolak, dialihkan |
| UAT-14 | Profil | Ganti foto & sandi | Avatar navbar berubah; login dengan sandi baru berhasil |
| UAT-15 | Responsif | Buka setiap halaman di lebar 375 px | Tanpa scroll horizontal, menu menjadi toggle |

## 5. Pedoman Menambah Test

- Letakkan test baru di `tests/test_<fitur>.py`.
- Mock `SupabaseService` dan `GeminiService` agar test tidak bergantung pada jaringan atau kuota.
- Gunakan Flask test client (`create_app().test_client()`) dan isi sesi dengan `session_transaction()` untuk rute ber-login.
- Hindari memuat checkpoint 85 MB di test unit; gunakan model kecil sintetis seperti di `test_phase2.py`.
