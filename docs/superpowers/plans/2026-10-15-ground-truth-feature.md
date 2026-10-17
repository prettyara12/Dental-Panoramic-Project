# Ground Truth Feature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Menambahkan fitur visualisasi Ground Truth pada hasil analisis rontgen gigi DentAI dengan tombol di sebelah kanan tombol "Deteksi Bounding Box", mendukung pencocokan otomatis dari folder dataset atau upload file .txt YOLO opsional, filter penyakit interaktif, serta fallback empty state yang informatif.

**Architecture:** Modul parser anotasi YOLO (`parse_yolo_labels`), generator visualisasi `draw_ground_truth` di `gradcam/visualize.py`, integrasi pemrosesan pada `DetectionService` & `detection.py`, serta penambahan kontrol tab dan viewport responsif di `detect.html` dan `result.html`.

**Tech Stack:** Python (OpenCV, NumPy), Flask, Jinja2, Vanilla CSS/JS (WCAG AA).

**Spec:** Berdasarkan kesepakatan `/grill-me` dan gambar referensi pengguna.

## Global Constraints
- Tidak merusak sistem yang sudah ada (zero regression pada deteksi YOLOv8, Grad-CAM, dan Gemini AI).
- Desain antarmuka mematuhi `DESIGN.md` (Clinical Medical Pro, WCAG AA, darkroom viewport `#090d16`).
- Tombol "Ground Truth" diletakkan tepat di sebelah kanan "Deteksi Bounding Box".

## Review Focus
1. Berkas rontgen tanpa ground truth: harus menampilkan clinical empty state informatif tanpa error 404/500.
2. Berkas label YOLO dengan format normalisasi (0.0-1.0): koordinat bounding box terkonversi presisi ke ukuran piksel citra asli.
3. Respons filter dropdown: gambar ground truth terfilter sesuai kelas patologi yang dipilih.
4. Input form opsional: pengunggahan tanpa file label harus tetap memproses deteksi secara normal.
5. Jalur pencarian otomatis: mencari file `<image_stem>.txt` di direktori dataset standar jika file tidak diunggah secara manual.

---

### Task 1: Module Parser Label YOLO & Visualizer Ground Truth
**Files:**
- Create: `tests/test_ground_truth.py`
- Modify: `gradcam/visualize.py`
- Modify: `gradcam/inference.py`

- [ ] Step 1: Tulis unit test untuk parser anotasi YOLO (`parse_yolo_labels`) dan fungsi `draw_ground_truth` di `tests/test_ground_truth.py`.
- [ ] Step 2: Implementasikan `draw_ground_truth` di `gradcam/visualize.py` yang menggambar header "Ground truth (N)" dan bounding box dengan pill label seperti Gambar 1.
- [ ] Step 3: Implementasikan `parse_yolo_labels` di `gradcam/inference.py` dan integrasikan ke pipeline penyimpanan visualisasi `save_results`.
- [ ] Step 4: Jalankan `pytest tests/test_ground_truth.py` dan pastikan semua pengujian lolos.

---

### Task 2: Service Layer & Resolver Dataset Ground Truth
**Files:**
- Modify: `configs/config.py`
- Modify: `app/services/detection_service.py`

- [ ] Step 1: Daftarkan path default pencarian label dataset di `configs/config.py` (termasuk folder dataset lokal).
- [ ] Step 2: Tambahkan logika pencocokan file label otomatis berdasarkan nama file atau path label eksplisit di `app/services/detection_service.py`.
- [ ] Step 3: Generate visualisasi ground truth (`result_ground_truth.jpg` dan per-kelas `result_ground_truth_{cls_id}.jpg`) bila label tersedia.
- [ ] Step 4: Perbarui pengujian unit untuk memverifikasi `run_detection` dengan dan tanpa file label.

---

### Task 3: Route & Form Upload Opsional di `detect.html`
**Files:**
- Modify: `app/routes/detection.py`
- Modify: `app/templates/detect.html`

- [ ] Step 1: Tambahkan input file opsional `ground_truth_file` pada form unggah di `app/templates/detect.html` dengan instruksi klinis yang jelas.
- [ ] Step 2: Tangani berkas label opsional pada endpoint `POST /detect/run` di `app/routes/detection.py`.
- [ ] Step 3: Teruskan data `has_ground_truth`, jumlah anotasi, dan path file ke template hasil `result.html` dan database Supabase.

---

### Task 4: UI Button, Viewport, Filter, & Empty State di `result.html`
**Files:**
- Modify: `app/templates/result.html`
- Modify: `app/static/js/main.js` (atau script inline di `result.html`)

- [ ] Step 1: Letakkan tombol tab `<button id="tabGroundTruth" ...>Ground Truth</button>` tepat di sebelah kanan tombol "Deteksi Bounding Box".
- [ ] Step 2: Tambahkan viewport dan logic peralihan mode `switchViewer('ground_truth')`.
- [ ] Step 3: Implementasikan Empty State klinis yang rapi saat data Ground Truth tidak tersedia.
- [ ] Step 4: Hubungkan event perubahan filter penyakit `onDiseaseFilterChange` agar memperbarui gambar Ground Truth sesuai kelas yang dipilih.

---

### Task 5: Verifikasi Menyeluruh & Testing Regresi
- [ ] Step 1: Jalankan `python tests/verify_project.py` untuk memastikan seluruh berkas Python bebas error sintaks & impor.
- [ ] Step 2: Uji alur deteksi citra dengan file label YOLO via script pengujian.
- [ ] Step 3: Uji alur deteksi citra tanpa file label untuk memastikan fallback empty state bekerja sempurna.
- [ ] Step 4: Konfirmasi bahwa server Flask tetap berjalan lancar tanpa regresi.
