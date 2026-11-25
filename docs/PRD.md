# Product Requirements Document (PRD): DentAI

| Atribut | Keterangan |
|---|---|
| Nama produk | DentAI: Sistem Klasifikasi & Lokalisasi Penyakit Gigi pada Citra Panoramik |
| Jenis dokumen | Product Requirements Document (as-built, disusun dari sistem yang sudah berjalan) |
| Konteks | Tugas Akhir / Skripsi |
| Versi dokumen | 1.0 |
| Tanggal | 26 November 2026 |
| Status produk | Berjalan (lokal + Cloudflare Tunnel `dentai.tiarapretty.my.id`) |

Dokumen terkait: [Arsitektur Sistem](arsitektur-sistem.md) · [Design System](design-system.md) · [Diagram](diagram/README.md) · [API Reference](api-reference.md) · [Database](database.md) · [Model ML](model-ml.md)

---

## 1. Ringkasan Produk

DentAI adalah aplikasi web pendukung keputusan klinis (*clinical decision support*) bagi dokter gigi. Dokter mengunggah citra radiograf panoramik (OPG), lalu sistem:

1. Memvalidasi bahwa citra benar-benar radiograf gigi.
2. Mendeteksi dan melokalisasi **31 kelas** kondisi, patologi, restorasi, dan struktur anatomis gigi menggunakan **YOLOv8 dengan backbone ResNet-50**.
3. Menampilkan **Grad-CAM heatmap** sebagai penjelasan visual (*explainable AI*) area yang diperhatikan model.
4. Menyusun interpretasi klinis otomatis dan menyediakan **asisten konsultasi berbasis Google Gemini**.
5. Menyimpan riwayat pemeriksaan dan percakapan per dokter di Supabase (PostgreSQL).

Akses dibatasi untuk dokter gigi terverifikasi: pendaftaran wajib melampirkan dokumen STR/SIP dan disetujui oleh Administrator.

## 2. Latar Belakang & Masalah

- Interpretasi radiograf panoramik memerlukan waktu dan sangat bergantung pada pengalaman pemeriksa; temuan kecil (karies awal, lesi periapikal, resorpsi akar) mudah terlewat.
- Model *deep learning* umumnya bersifat "kotak hitam", sehingga sulit dipercaya klinisi tanpa penjelasan visual.
- Hasil deteksi mentah (kotak dan label) belum cukup; dokter membutuhkan konteks klinis seperti diagnosis banding dan pertimbangan rencana perawatan.

## 3. Tujuan & Non-Tujuan

### 3.1 Tujuan

| ID | Tujuan |
|---|---|
| G-1 | Menyediakan deteksi otomatis multi-kelas (31 kelas) pada radiograf panoramik dalam satu kali unggah. |
| G-2 | Memberikan transparansi keputusan model melalui Grad-CAM per kelas. |
| G-3 | Menyediakan interpretasi klinis dan diskusi lanjutan melalui asisten AI berbahasa Indonesia medis. |
| G-4 | Menyimpan rekam pemeriksaan agar dapat ditinjau ulang dan dibandingkan dengan *ground truth*. |
| G-5 | Menjaga akses hanya untuk tenaga medis terverifikasi melalui alur persetujuan Admin. |

### 3.2 Non-Tujuan

- Bukan perangkat diagnosis definitif dan bukan perangkat medis bersertifikat.
- Tidak menyediakan pelatihan ulang (*retraining*) model dari antarmuka web; pelatihan dilakukan terpisah di Kaggle.
- Tidak mengelola data identitas pasien (nama, NIK, rekam medis rumah sakit).
- Tidak mendukung format DICOM; hanya JPG, JPEG, dan PNG.

## 4. Pengguna & Persona

| Persona | Deskripsi | Kebutuhan utama |
|---|---|---|
| **Dokter Gigi (drg.)** | Klinisi umum atau spesialis yang mengevaluasi OPG pasien. | Deteksi cepat, penjelasan visual, *second opinion*, riwayat pemeriksaan. |
| **Administrator** | Pengelola sistem (peneliti/pengembang). | Memverifikasi dokumen STR/SIP, menyetujui/menolak akun, reset kata sandi, menghapus akun. |
| **Pengunjung publik** | Calon pengguna, penguji, atau pembimbing skripsi. | Memahami kemampuan sistem, katalog 31 kelas, dan latar riset. |

## 5. Ruang Lingkup Fitur

### 5.1 Daftar Fitur

| ID | Fitur | Aktor | Prioritas | Status |
|---|---|---|---|---|
| F-01 | Beranda + katalog 31 kelas dengan citra referensi & lightbox | Publik | Must | Selesai |
| F-02 | Halaman Tentang Riset | Publik | Should | Selesai |
| F-03 | Registrasi dokter (nama, email, sandi, instansi, unggah STR/SIP) | Publik | Must | Selesai |
| F-04 | Login / logout berbasis sesi, pengalihan sesuai peran | Dokter, Admin | Must | Selesai |
| F-05 | Unggah citra OPG (klik atau seret), pratinjau, animasi *scan* saat proses | Dokter | Must | Selesai |
| F-06 | Validasi citra radiograf gigi (heuristik saturasi OpenCV + Gemini Vision) | Sistem | Must | Selesai |
| F-07 | Deteksi 31 kelas YOLOv8-ResNet50 + bounding box + confidence | Sistem | Must | Selesai |
| F-08 | Grad-CAM heatmap dan overlay per kelas (opsional via checkbox) | Sistem | Must | Selesai |
| F-09 | Halaman hasil: tab Deteksi, Ground Truth, Grad-CAM, Komparasi | Dokter | Must | Selesai |
| F-10 | Ground truth otomatis (pencarian label YOLO) dan unggah manual `.txt` | Dokter | Should | Selesai |
| F-11 | Interpretasi klinis Gemini otomatis (prefetch di latar belakang + cache) | Sistem | Must | Selesai |
| F-12 | Chat konsultasi terikat hasil pemeriksaan (inline di halaman hasil) | Dokter | Must | Selesai |
| F-13 | Konsultasi Klinis umum, laci riwayat sesi, hapus/reset sesi | Dokter | Should | Selesai |
| F-14 | Sapaan AI sesuai waktu nyata (zona WITA) | Sistem | Could | Selesai |
| F-15 | Riwayat pemeriksaan (maks. 50 terbaru) + hapus rekam | Dokter | Must | Selesai |
| F-16 | Profil: ubah nama, foto profil, ganti kata sandi, statistik pemeriksaan | Dokter, Admin | Should | Selesai |
| F-17 | Dashboard Admin: statistik, filter status, pencarian, pratinjau STR/SIP | Admin | Must | Selesai |
| F-18 | Admin: setujui, tolak/nonaktifkan, reset sandi, hapus akun dokter | Admin | Must | Selesai |
| F-19 | Endpoint info backbone & daftar kelas (`/detect/available-backbones`) | Sistem | Could | Selesai |

### 5.2 User Stories & Kriteria Penerimaan

**US-01 Registrasi (F-03)**
Sebagai dokter gigi, saya ingin mendaftar dengan melampirkan STR/SIP agar dapat diverifikasi.
- Semua kolom (nama, email, sandi, instansi) dan berkas STR/SIP wajib.
- Berkas hanya `.pdf`, `.png`, `.jpg`, `.jpeg`, maksimal 5 MB.
- Email unik (tidak peka huruf besar/kecil); sandi disimpan sebagai hash Werkzeug.
- Akun baru berstatus `pending` dan belum bisa login sampai disetujui.

**US-02 Login (F-04)**
- Dokter `pending` mendapat pesan menunggu persetujuan; `rejected`/`suspended` mendapat pesan akun dinonaktifkan.
- Admin diarahkan ke `/admin/dashboard`; dokter ke `/detect/`.
- Halaman yang memerlukan login mengalihkan ke `/auth/login` dengan pesan.

**US-03 Deteksi (F-05 s.d. F-09)**
Sebagai dokter, saya ingin mengunggah OPG dan melihat temuan beserta penjelasannya.
- Hanya JPG/JPEG/PNG, maksimal 16 MB.
- Citra berwarna (foto biasa) atau bukan radiograf gigi ditolak dengan alasan berbahasa Indonesia dan berkasnya dihapus.
- Selama proses, garis *scan* bergerak di atas pratinjau citra dan tombol kirim dinonaktifkan.
- Berhasil: dialihkan ke `/detect/result/<result_id>` (ID 8 karakter) dengan tab Deteksi, Grad-CAM, Komparasi, dan Ground Truth.
- Ambang confidence 0,25 dan IoU NMS 0,45.

**US-04 Interpretasi & Konsultasi (F-11 s.d. F-14)**
- Interpretasi disiapkan di *background thread* setelah deteksi; halaman hasil mengambilnya via AJAX dan menampilkan *skeleton* selama menunggu.
- Interpretasi tersimpan (cache) sehingga tidak meminta ulang ke Gemini.
- AI menyapa pengguna sebagai dokter, tidak menyuruh "konsultasi ke dokter gigi", dan menolak topik di luar kedokteran gigi.
- Bila kuota model utama habis, sistem mencoba model cadangan; bila API tidak tersedia, sistem memberi respons cadangan.

**US-05 Ground Truth (F-10)**
- Sistem mencari label YOLO berdasarkan nama berkas di `assets/labels` dan folder dataset.
- Dokter dapat mengunggah `.txt` YOLO (format kotak atau poligon); panel komparasi menjadi 3 kolom: Original, Ground Truth, Deteksi & Grad-CAM.

**US-06 Administrasi (F-17, F-18)**
- Hanya peran `admin` yang dapat mengakses `/admin/*`.
- Filter status: semua, pending, approved, rejected; pencarian nama, email, instansi, atau dokumen.
- Penghapusan akun turut menghapus riwayat pemeriksaan dokter tersebut.

## 6. Kebutuhan Non-Fungsional

| ID | Kategori | Kebutuhan |
|---|---|---|
| NFR-01 | Kinerja | Inferensi CPU satu citra 640 px dalam hitungan detik; model dimuat sekali dan di-cache (singleton). Thread PyTorch dibatasi 2 untuk kontainer RAM kecil (512 MB). |
| NFR-02 | Ketersediaan | Gemini dan Supabase memiliki jalur *fallback*; kegagalan AI tidak membatalkan hasil deteksi. |
| NFR-03 | Keamanan | Sandi di-hash; rute dilindungi `login_required`/`admin_required`; nama berkas dibersihkan dengan `secure_filename`; data riwayat difilter per `user_id`. |
| NFR-04 | Aksesibilitas | Kontras WCAG AA, fokus keyboard terlihat, target sentuh minimal 44 px, atribut ARIA pada tab/dialog. |
| NFR-05 | Responsif | Tata letak menyesuaikan breakpoint 960, 860, 640, 580, dan 480 px. |
| NFR-06 | Bahasa | Seluruh antarmuka dan respons AI dalam Bahasa Indonesia. |
| NFR-07 | Portabilitas | Berjalan lokal (Windows), Docker, Render/Railway/Hugging Face (Gunicorn), dan Vercel (eksperimental). |
| NFR-08 | Keterjelasan | Setiap deteksi dapat ditelusuri ke heatmap Grad-CAM kelas terkait. |

## 7. Metrik Keberhasilan

| Metrik | Target / Nilai |
|---|---|
| Akurasi model (validasi, checkpoint ResNet-50) | Precision 0,539 · Recall 0,386 · mAP@0.5 0,329 · mAP@0.5:0.95 0,170 (lihat [Model ML](model-ml.md)) |
| Penolakan citra non-radiograf | Foto berwarna ditolak sebelum inferensi |
| Ketersediaan interpretasi AI | Tersedia di halaman hasil tanpa memblokir tampilan citra |
| Kelulusan pengujian | Seluruh suite `tests/` lulus (lihat [Testing](testing.md)) |

## 8. Asumsi & Ketergantungan

- Checkpoint `model/checkpoints/best_resnet50.pt` tersedia (dilatih dengan Ultralytics 8.4 di Kaggle).
- Kredensial `SUPABASE_URL`/`SUPABASE_KEY` dan `GEMINI_API_KEY` dikonfigurasi di `.env`.
- Tabel Supabase memiliki kolom tambahan `role`, `status`, `str_number`, `clinic_institution` (lihat [Database](database.md)).
- Akun Admin pertama dibuat manual melalui SQL.

## 9. Batasan & Risiko yang Diketahui

| Risiko | Dampak | Mitigasi saat ini / catatan |
|---|---|---|
| mAP model masih moderat pada 31 kelas, terutama kelas minoritas | Temuan dapat terlewat atau salah kelas | Diposisikan sebagai *second opinion*; disclaimer di UI dan prompt AI. |
| Kebijakan RLS Supabase `allow all` (mode pengembangan) | Kunci API bocor = akses penuh data | Gunakan *service key* hanya di server; perketat RLS sebelum produksi. |
| `schema.sql` belum memuat kolom peran/status | Instalasi baru gagal login/registrasi | Jalankan migrasi tambahan di [Database](database.md#migrasi-kolom-peran--verifikasi). |
| Berkas hasil di `/detect/results/<file>` tidak memerlukan login | Gambar hasil bisa diakses bila URL diketahui | ID acak 8 karakter; disarankan menambah otorisasi. |
| Reset sandi Admin menampilkan sandi baru di pesan flash | Sandi terlihat di layar Admin | Disengaja agar Admin dapat menyerahkan sandi; ganti dengan tautan reset bila diperlukan. |
| `FLASK_SECRET_KEY` bawaan | Sesi dapat dipalsukan | Wajib diganti di `.env` produksi. |
| Ketergantungan internet (Gemini, Supabase, DNS) | Error `getaddrinfo failed`, 502 dari tunnel | Lihat [Deployment](deployment.md#7-troubleshooting). |

## 10. Rilis & Riwayat

| Tahap | Cakupan |
|---|---|
| Fase 1 | Preprocessing, augmentasi, dataset (3 kelas awal, kini *legacy*). |
| Fase 2 | Arsitektur YOLOv8-ResNet kustom PyTorch (*legacy*, dipertahankan untuk riset). |
| Fase 3 | Grad-CAM / Grad-CAM++ dan pipeline inferensi. |
| Migrasi | Pindah ke checkpoint resmi Ultralytics 31 kelas (lihat `laporan_investigasi_migrasi_ultralytics.md`). |
| Web | Flask, Supabase, Gemini, riwayat sesi chat, ground truth, role Admin, verifikasi STR/SIP, animasi scan, sapaan WITA. |
