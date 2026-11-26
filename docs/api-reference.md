# API & Route Reference

Basis URL lokal: `http://127.0.0.1:5000` · publik: `https://dentai.tiarapretty.my.id`

Autentikasi memakai **cookie sesi Flask**. Kolom "Akses": `Publik`, `Login` (dekorator `login_required`, semua peran), `Admin` (dekorator `admin_required`). Rute HTML mengalihkan ke `/auth/login` bila belum login; rute JSON di bawah `login_required` juga mengalihkan (302), bukan 401.

---

## 1. Ringkasan Rute

| Metode | Path | Akses | Respons | Fungsi |
|---|---|---|---|---|
| GET | `/` | Publik | HTML | Beranda + katalog 31 kelas |
| GET | `/about` | Publik | HTML | Tentang riset |
| GET, POST | `/auth/login` | Publik | HTML / 302 | Login |
| GET, POST | `/auth/register` | Publik | HTML / 302 | Registrasi dokter + STR/SIP |
| GET | `/auth/logout` | Publik | 302 | Hapus sesi |
| GET, POST | `/auth/forgot-password` | Publik | HTML | Minta tautan atur ulang kata sandi via email |
| GET, POST | `/auth/reset-password/<token>` | Publik (token) | HTML / 302 | Buat kata sandi baru dari tautan email |
| GET, POST | `/auth/profile` | Login | HTML / 302 | Lihat / ubah profil & avatar |
| POST | `/auth/profile/password` | Login | 302 | Ganti kata sandi |
| GET | `/detect/` | Login | HTML | Halaman unggah |
| POST | `/detect/run` | Login | 302 atau JSON | Jalankan deteksi |
| GET, POST | `/detect/api/explain/<result_id>` | Login | JSON | Interpretasi klinis Gemini |
| GET | `/detect/result/<result_id>` | Login | HTML | Halaman hasil |
| POST | `/detect/upload-ground-truth/<result_id>` | Login | JSON | Unggah label ground truth |
| GET | `/detect/history` | Login | HTML | Riwayat (50 terbaru) |
| POST | `/detect/history/delete/<result_id>` | Login | 302 | Hapus rekam |
| GET | `/detect/results/<path:filename>` | Publik | Berkas gambar | Sajikan artefak hasil |
| GET | `/detect/available-backbones` | Publik | JSON | Status checkpoint & kelas |
| GET | `/chat/` | Login | HTML | Konsultasi klinis (`?result_id=` / `?session_id=`) |
| GET | `/chat/sessions` | Login | JSON | Semua sesi (pemeriksaan + umum) |
| GET | `/chat/session/<session_id>` | Login | JSON | Detail satu sesi |
| DELETE | `/chat/session/<session_id>` | Login | JSON | Hapus sesi umum / kosongkan chat pemeriksaan |
| POST | `/chat/send` | Login | JSON | Kirim pesan ke AI |
| POST | `/chat/reset` | Login | JSON | Kosongkan riwayat chat |
| POST | `/chat/explain` | Login | JSON | Interpretasi dari objek hasil deteksi |
| GET | `/admin/`, `/admin/dashboard` | Admin | HTML | Dashboard (`?status=`, `?q=`) |
| POST | `/admin/users/<user_id>/approve` | Admin | 302 | Setujui dokter |
| POST | `/admin/users/<user_id>/reject` | Admin | 302 | Tolak / nonaktifkan |
| POST | `/admin/users/<user_id>/reset-password` | Admin | 302 | Reset sandi |
| POST | `/admin/users/<user_id>/delete` | Admin | 302 | Hapus akun + riwayat |
| GET | `/static/<path>` | Publik | Berkas | Aset statis Flask |

---

## 2. Autentikasi (`app/routes/auth.py`)

### `POST /auth/register`
`multipart/form-data`

| Field | Wajib | Aturan |
|---|---|---|
| `fullname` | Ya | Teks |
| `email` | Ya | Unik, disimpan lowercase |
| `password` | Ya | Di-hash Werkzeug |
| `clinic_institution` | Ya | Teks |
| `str_document` | Ya | `.pdf/.png/.jpg/.jpeg`, ≤ 5 MB, disimpan ke `/static/uploads/str_documents/` |

Hasil: akun `role=doctor`, `status=pending`; redirect ke `/auth/login` dengan flash.

### `POST /auth/login`
Form: `email`, `password`. Sukses mengisi sesi `user_id`, `user_name`, `user_email`, `role`, `avatar_url` lalu redirect `admin` → `/admin/dashboard`, `doctor` → `/detect/`. Gagal: flash pesan (salah sandi, `pending`, `rejected`/`suspended`).

### `POST /auth/forgot-password`
Form: `email`. Bila akun ada dan tidak `rejected`/`suspended`, sistem mengirim email berisi tautan `/auth/reset-password/<token>` dan menampilkan konfirmasi terkirim. Galat ditampilkan bila email belum terdaftar, akun dinonaktifkan/ditolak, pengiriman email gagal, atau SMTP belum dikonfigurasi.

### `POST /auth/reset-password/<token>`
Form: `new_password` (≥ 6), `confirm_password` (harus sama). Token ditandatangani `SECRET_KEY` (itsdangerous), berlaku `PASSWORD_RESET_TOKEN_MAX_AGE` detik (default 3600), dan otomatis tidak berlaku setelah kata sandi berubah (memuat sidik hash sandi). Token tidak valid/kedaluwarsa → `302 /auth/forgot-password`. Sukses → `302 /auth/login`.

### `POST /auth/profile`
Form: `fullname` (wajib), `avatar` (opsional, `.jpg/.jpeg/.png/.webp`).

### `POST /auth/profile/password`
Form: `current_password`, `new_password` (≥ 6 karakter), `confirm_password` (harus sama).

---

## 3. Deteksi (`app/routes/detection.py`)

### `POST /detect/run`
`multipart/form-data`

| Field | Wajib | Default | Keterangan |
|---|---|---|---|
| `image` | Ya | | `.jpg/.jpeg/.png`, ≤ 16 MB |
| `gradcam` | Tidak | `"true"` | `"true"` untuk membuat heatmap |
| `backbone` | Tidak | `resnet50` | Harus ada di `AVAILABLE_BACKBONES` |
| `ground_truth_label` / `label` | Tidak | | Berkas `.txt` YOLO |

Mode respons:
- Form biasa: sukses → `302 /detect/result/<result_id>`; gagal → `302 /detect/` + flash.
- AJAX (header `X-Requested-With: XMLHttpRequest` atau JSON) → JSON.

Contoh JSON sukses:

```json
{
  "success": true,
  "result_id": "a1b2c3d4",
  "num_detections": 3,
  "detections": [
    {
      "class_id": 0,
      "class_name": "Caries",
      "confidence": 0.81,
      "bbox": {"x1": 412.0, "y1": 230.5, "x2": 455.2, "y2": 280.1}
    }
  ],
  "classes_found": ["Caries", "Filling"],
  "inference_time": 2.314,
  "saved_files": {"detections": ".../result_detections.jpg"},
  "image_shape": [1024, 2048],
  "backbone": "resnet50",
  "has_ground_truth": false,
  "ground_truth_count": 0,
  "ground_truth_classes": []
}
```

Contoh JSON citra ditolak (`400`):

```json
{
  "success": false,
  "is_dental_xray": false,
  "error": "Sistem Menolak Citra: Berkas yang diunggah bukan citra radiograf/rontgen gigi panoramik. (...)",
  "reason": "Citra terdeteksi memiliki profil warna alami fotografi ...",
  "detections": []
}
```

Galat lain (`400`): backbone tidak valid, checkpoint tidak ditemukan.

### `GET|POST /detect/api/explain/<result_id>`

```json
{ "success": true, "gemini_analysis": "## Resume ...", "html": "<h2>Resume ...</h2>", "cached": true }
```

`404` bila rekam tidak ditemukan; `500` bila Gemini gagal (`{"success": false, "error": "..."}`).

### `POST /detect/upload-ground-truth/<result_id>`
`multipart/form-data`, field `ground_truth_label` / `label` / `file` (`.txt`). Format baris YOLO: `class_id x_center y_center width height` (ternormalisasi 0 sampai 1) atau poligon `class_id x1 y1 x2 y2 ...`.

```json
{
  "success": true,
  "message": "Anotasi Ground Truth berhasil disimpan ke repositori dan diterapkan!",
  "ground_truth_count": 4,
  "ground_truth_classes": [{"id": 0, "name": "Caries", "count": 2}],
  "ground_truth_url": "/detect/results/a1b2c3d4/result_ground_truth.jpg?t=1764100000"
}
```

Galat: `400` (bukan `.txt`, isi tidak valid, citra asli tidak tercatat), `404` (rekam/citra tidak ada), `500` (gagal membaca citra).

### `GET /detect/results/<path:filename>`
Menyajikan berkas dari `uploads/results/`. Contoh: `a1b2c3d4/result_gradcam_overlay_class_0.jpg`. Memiliki alias cadangan antara nama lama dan baru (`result_detection.jpg` ↔ `result_detections.jpg`, `result_gradcam.jpg` ↔ `result_gradcam_overlay.jpg`, berkas per kelas → berkas gabungan).

### `GET /detect/available-backbones`

```json
{
  "success": true,
  "default_backbone": "resnet50",
  "backbones": [
    {"name": "resnet50", "available": true, "filename": "best_resnet50.pt",
     "num_classes": 31, "classes": {"0": "Caries", "1": "Crown"}}
  ]
}
```

---

## 4. Chatbot (`app/routes/chatbot.py`)

### `POST /chat/send`
`application/json`

| Field | Wajib | Keterangan |
|---|---|---|
| `message` | Ya | Teks pertanyaan |
| `result_id` | Tidak | Mengikat ke rekam pemeriksaan |
| `session_id` | Tidak | Melanjutkan sesi umum |
| `history` | Tidak | Riwayat dari klien; bila kosong dipakai riwayat di DB |
| `detection_context` | Tidak | Konteks manual bila tanpa `result_id` |

```json
{
  "response": "Selamat malam, drg. ... ",
  "success": true,
  "saved_history": [{"role": "user", "content": "..."}, {"role": "model", "content": "..."}],
  "session_id": "sess_1a2b3c4d",
  "session_title": "Evaluasi kedalaman karies & pulpa?",
  "session_type": "general"
}
```

Untuk pemeriksaan, respons memuat `result_id` dan `session_type: "examination"`. `400` bila `message` kosong.

### `GET /chat/sessions`
`{"success": true, "sessions": [ ... ]}` berisi gabungan rekam pemeriksaan dan sesi umum milik pengguna, terurut terbaru.

### `GET /chat/session/<session_id>`
Mengembalikan `session` dengan `type` `general` atau `examination`, `title`, `subtitle`, `chat_history`, dan untuk pemeriksaan `original_image` + `detection_context`. `404` bila tidak ada.

### `DELETE /chat/session/<session_id>`
Sesi umum dihapus; sesi pemeriksaan hanya dikosongkan riwayat chat-nya. `{"success": true}`.

### `POST /chat/reset`
JSON `{"result_id": "..."}` atau `{"session_id": "..."}` → `{"success": true}`; `400` bila keduanya kosong.

### `POST /chat/explain`
JSON `{"detection_result": {...}}` (format output `run_detection`) → `{"response": "...", "success": true}`.

---

## 5. Admin (`app/routes/admin.py`)

| Endpoint | Form | Efek |
|---|---|---|
| `GET /admin/dashboard?status=all\|pending\|approved\|rejected&q=` | | Statistik + daftar dokter (non-admin) |
| `POST /admin/users/<id>/approve` | | `status = approved` |
| `POST /admin/users/<id>/reject` | | `status = rejected` |
| `POST /admin/users/<id>/reset-password` | `new_password` (≥ 6), `doctor_email` | Hash sandi baru; sandi ditampilkan di flash untuk diserahkan ke dokter |
| `POST /admin/users/<id>/delete` | `doctor_name` | Hapus riwayat lalu akun |

Semua aksi mengalihkan kembali ke dashboard dengan mempertahankan filter `status`.

---

## 6. Kode Status

| Kode | Makna di DentAI |
|---|---|
| 200 | Berhasil (HTML/JSON) |
| 302 | Redirect setelah form, login wajib, atau akses ditolak |
| 400 | Input tidak valid, citra ditolak, checkpoint tidak ada |
| 404 | Rekam / sesi / berkas tidak ditemukan |
| 413 | Berkas melebihi `MAX_CONTENT_LENGTH` 16 MB (bawaan Flask) |
| 500 | Kegagalan Gemini atau pemrosesan citra |
