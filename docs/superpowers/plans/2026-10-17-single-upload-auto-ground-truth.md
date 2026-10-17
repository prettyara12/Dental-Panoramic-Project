# Single Image Upload & Auto Ground Truth Resolution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Menyatukan proses upload menjadi satu kali unggah citra rontgen pada halaman deteksi, dengan pencarian otomatis label Ground Truth dari direktori `assets/labels/`, serta menyediakan form unggah anotasi acuan dokter langsung pada tab Empty State di halaman hasil jika label belum tersedia.

**Architecture:** 
1. Halaman `detect.html` disederhanakan menjadi form single-file upload (hanya citra rontgen gigi).
2. Service `resolve_ground_truth_label` di `app/services/detection_service.py` diperluas untuk mencari file `{stem}.txt` secara rekursif di seluruh 31 subdirektori `assets/labels/`.
3. Route `/detect/upload-ground-truth/<result_id>` di `app/routes/detection.py` ditambahkan untuk menangani penambahan label manual oleh dokter dari tab Empty State, yang otomatis me-render visualisasi Ground Truth dan menyimpannya ke `assets/labels/` secara permanen.
4. UI `result.html` diperbarui dengan form unggah label di Empty State Ground Truth dengan update dinamis AJAX.

**Tech Stack:** Python 3.10+, Flask, OpenCV, PIL/Pillow, Ultralytics YOLOv8, Vanilla HTML/CSS/JS.

**Spec:** Diskusi terstruktur `/grill-me` pada 2026-10-17.

---

### Task 1: Perluas Pencarian Rekursif & Helper Penyimpanan Label di `detection_service.py`

**Files:**
- Modify: `app/services/detection_service.py:31-64`
- Modify: `configs/config.py:30-40`
- Test: `tests/test_ground_truth.py`

- [ ] Step 1: Perbarui `GROUND_TRUTH_SEARCH_DIRS` di `configs/config.py` agar menyertakan `PROJECT_ROOT / "assets" / "labels"`.
- [ ] Step 2: Perbarui fungsi `resolve_ground_truth_label` di `app/services/detection_service.py` agar memeriksa direct match, subdirektori 1-level (misal `assets/labels/{folder}/{stem}.txt`), serta `rglob` fallback.
- [ ] Step 3: Tambahkan fungsi helper `save_new_ground_truth_label(image_name: str, label_content: str | bytes) -> Path` untuk menyimpan label baru ke subdirektori kelas yang cocok (berdasarkan prefix nama file) atau ke root `assets/labels/`.
- [ ] Step 4: Tambahkan unit test di `tests/test_ground_truth.py` untuk menguji pencarian otomatis dari subdirektori `assets/labels` dan penyimpanan label baru.
- [ ] Step 5: Jalankan `pytest tests/test_ground_truth.py` dan pastikan semua lulus.

---

### Task 2: Sederhanakan Form Upload pada `detect.html` Menjadi Single-File Upload

**Files:**
- Modify: `app/templates/detect.html:50-95`
- Test: `tests/verify_project.py`

- [ ] Step 1: Hapus elemen input berkas `ground_truth_label` (.txt YOLO) dan instruksi opsionalnya dari `app/templates/detect.html`.
- [ ] Step 2: Pastikan form hanya memiliki satu dropzone utama citra X-Ray panoramik yang bersih, modern, dan responsif.
- [ ] Step 3: Di `app/routes/detection.py`, sesuaikan handler `/detect/predict` agar tetap kompatibel jika ada parameter opsional namun tidak mewajibkannya.
- [ ] Step 4: Verifikasi sintaks dan kelengkapan template dengan `tests/verify_project.py`.

---

### Task 3: Tambahkan Endpoint & Form Tambah Anotasi Dokter pada Empty State di `result.html`

**Files:**
- Modify: `app/routes/detection.py`
- Modify: `app/templates/result.html:190-250`
- Modify: `app/static/js/main.js` (atau script inline di `result.html`)
- Test: `tests/test_ground_truth.py`

- [ ] Step 1: Implementasikan route POST `/detect/upload-ground-truth/<result_id>` di `app/routes/detection.py`:
  - Menerima file `.txt` label YOLO dari request.
  - Memanggil `save_new_ground_truth_label` untuk menyimpannya ke `assets/labels/`.
  - Me-render visualisasi Ground Truth (`result_ground_truth.jpg` dan per-kelas).
  - Mengupdate dictionary metadata dan database Supabase (jika ada).
  - Mengembalikan respon JSON berisi path visualisasi dan daftar bounding box.
- [ ] Step 2: Perbarui tampilan Empty State pada tab Ground Truth di `app/templates/result.html`:
  - Menambahkan kartu dokter: *"Tambah Anotasi Acuan (Ground Truth)"*.
  - Input berkas `.txt` dengan tombol *"Terapkan & Simpan Anotasi"*.
  - Status loading dan pesan feedback.
- [ ] Step 3: Tambahkan handler JavaScript (AJAX) untuk submit form upload label tanpa reload halaman:
  - Menggantikan Empty State dengan kontainer gambar Ground Truth dan dropdown filter kelas secara dinamis.
  - Memperbarui badge counter tab Ground Truth.

---

### Task 4: Verifikasi End-to-End & Uji Regresi

**Files:**
- Test: `tests/test_ground_truth.py`
- Test: `tests/verify_project.py`

- [ ] Step 1: Jalankan `tests/test_ground_truth.py` untuk memverifikasi pencarian otomatis dan endpoint upload label baru.
- [ ] Step 2: Jalankan `tests/verify_project.py` untuk memastikan seluruh proyek bersih dari syntax error.
- [ ] Step 3: Jalankan simulasi inferensi upload single-image (misal `00_Caries_1.png`) dan pastikan Ground Truth langsung muncul otomatis dari `assets/labels/00_Caries/00_Caries_1.txt`.
- [ ] Step 4: Uji upload citra tanpa label awal, lalu uji penambahan label melalui form Empty State.
