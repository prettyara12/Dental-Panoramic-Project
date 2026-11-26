# Panduan Instalasi & Deployment

Topologi lengkap: [diagram/deployment.md](diagram/deployment.md).

---

## 1. Prasyarat

| Komponen | Versi teruji |
|---|---|
| Python | 3.12.10 |
| PyTorch / TorchVision | 2.7.1 (CPU) / 0.22 |
| Ultralytics | 8.4.171 |
| Flask | 3.1.3 |
| OS | Windows 11 (lokal), Debian slim (Docker) |
| Akun eksternal | Supabase (project + tabel), Google AI Studio (API key Gemini) |
| Opsional | Cloudflare (domain + tunnel), Docker |

RAM minimal ± 1,5 GB untuk memuat model + Grad-CAM di CPU.

---

## 2. Instalasi Lokal

```powershell
cd "D:\Mata Kuliah\SKRIPSI 2\Dental-Panoramic-Project"
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env
```

### 2.1 Variabel Lingkungan (`.env`)

| Variabel | Wajib | Default | Keterangan |
|---|---|---|---|
| `FLASK_SECRET_KEY` | Ya (produksi) | `dev-secret-key-change-me` | Kunci tanda tangan sesi; isi string acak panjang |
| `FLASK_DEBUG` | Tidak | `true` | Set `false` di produksi |
| `FLASK_HOST` | Tidak | `127.0.0.1` | `0.0.0.0` untuk diakses jaringan |
| `FLASK_PORT` | Tidak | `5000` | |
| `SUPABASE_URL` | Ya | | URL project Supabase |
| `SUPABASE_KEY` | Ya | | Kunci API (simpan rahasia) |
| `GEMINI_API_KEY` | Disarankan | | Tanpa ini, chatbot memakai respons cadangan dan validasi citra hanya heuristik |
| `GEMINI_MODEL_NAME` | Tidak | `gemini-2.5-flash` | Model utama Gemini (cadangan otomatis: `gemini-3.5-flash-lite`) |
| `SMTP_HOST`, `SMTP_PORT` | Untuk lupa sandi | `""`, `587` | Server SMTP (mis. `smtp.gmail.com`; port 465 = SSL) |
| `SMTP_USERNAME`, `SMTP_PASSWORD` | Untuk lupa sandi | | Kredensial SMTP; untuk Gmail gunakan App Password |
| `SMTP_USE_TLS` | Tidak | `true` | STARTTLS untuk port 587 |
| `MAIL_SENDER` | Tidak | `SMTP_USERNAME` | Alamat pengirim |
| `PUBLIC_BASE_URL` | Disarankan | | URL publik untuk tautan email, mis. `https://dentai.tiarapretty.my.id` |
| `ADMIN_CONTACT_EMAIL` | Tidak | `MAIL_SENDER` | Tujuan tombol "Hubungi Admin" di halaman Lupa Kata Sandi |
| `PASSWORD_RESET_TOKEN_MAX_AGE` | Tidak | `3600` | Masa berlaku tautan reset (detik) |
| `DATASET_ROOT` | Tidak | `./dataset` | Folder dataset untuk pencarian ground truth |
| `VERCEL` / `SERVERLESS` | Tidak | | Bila diisi, unggahan memakai `/tmp/uploads` |

### 2.2 Basis Data

Ikuti [database.md §5](database.md#5-instalasi-skema-baru): jalankan `schema.sql`, migrasi kolom peran, lalu buat Admin.

### 2.3 Checkpoint

Letakkan `best_resnet50.pt` di `model/checkpoints/`. Tanpa berkas ini halaman publik tetap berjalan, tetapi deteksi mengembalikan galat "Checkpoint ... belum tersedia".

### 2.4 Menjalankan

```powershell
python run.py
```

Opsi: `python run.py --host 0.0.0.0 --port 8080 --debug`. Buka `http://127.0.0.1:5000`.

---

## 3. Publikasi via Cloudflare Tunnel (konfigurasi aktif)

Domain `dentai.tiarapretty.my.id` diarahkan ke laptop melalui Cloudflare Tunnel bernama `dentai`.

`cloudflared_config.yml`:

```yaml
tunnel: <tunnel-uuid>
credentials-file: C:\Users\<user>\.cloudflared\<tunnel-uuid>.json
ingress:
  - hostname: dentai.tiarapretty.my.id
    service: http://localhost:5000
  - service: http_status:404
```

Menjalankan sekaligus: klik ganda `start_dentai.bat`. Skrip ini:
1. Menghentikan `cloudflared.exe` lama.
2. Menjalankan Flask (`venv\Scripts\python.exe run.py`) di jendela "DentAI Backend".
3. Menjalankan `cloudflared.exe tunnel run dentai` di jendela "DentAI Tunnel".
4. Membuka situs publik; menekan Enter di jendela utama mematikan tunnel dan proses yang memakai port 5000.

Manual:

```powershell
venv\Scripts\python.exe run.py
```

```powershell
.\cloudflared.exe tunnel run dentai
```

> Jalankan **satu** server Flask saja. Windows mengizinkan beberapa proses mendengarkan port 5000 sekaligus, sehingga permintaan terbagi acak dan menimbulkan 502 yang hilang-timbul.

Cache Cloudflare: aset statis di-cache ± 4 jam. Setelah mengubah `style.css`, naikkan parameter versi di `base.html` (`url_for('static', filename='css/style.css', v='...')`) atau lakukan *Purge Cache* di dashboard Cloudflare.

---

## 4. Docker

```powershell
docker build -t dentai .
docker run -p 7860:7860 --env-file .env dentai
```

`Dockerfile` memakai `python:3.12-slim`, memasang PyTorch CPU, menyalin seluruh proyek (termasuk checkpoint), lalu menjalankan:

```
gunicorn "app:create_app()" --bind 0.0.0.0:${PORT:-7860} --timeout 180 --workers 1 --threads 2
```

Cocok untuk Hugging Face Spaces (port 7860), Render, dan Railway (memakai `$PORT`).

## 5. Render / Railway (Procfile)

```
web: gunicorn "app:create_app()" --timeout 120 --workers 1 --threads 4
```

- Isi variabel lingkungan di dashboard platform.
- Filesystem efemeral: berkas di `uploads/` (hasil, avatar, STR/SIP) hilang saat redeploy. Metadata tetap aman di Supabase.
- Gunakan satu worker agar model tidak dimuat berulang dan RAM tetap kecil.

## 6. Vercel (eksperimental)

`vercel.json` merutekan semua path ke `api/index.py`. Unggahan disimpan di `/tmp/uploads`. Ukuran PyTorch + checkpoint biasanya melampaui batas fungsi serverless, sehingga mode ini praktis hanya untuk halaman statis/demo.

---

## 7. Troubleshooting

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| Cloudflare **502 Bad Gateway** | Flask mati/restart, atau ada lebih dari satu proses di port 5000 | Cek `netstat -ano \| findstr :5000`; hentikan semua proses `run.py`, jalankan ulang satu kali |
| `[Errno 11001] getaddrinfo failed` saat login | DNS/internet gagal menjangkau Supabase | Periksa koneksi; restart Flask; ganti DNS ke 1.1.1.1 / 8.8.8.8 |
| "Database tidak terhubung" | `SUPABASE_URL`/`KEY` kosong atau salah | Lengkapi `.env` |
| Login dokter ditolak "menunggu persetujuan" | Status `pending` | Admin menyetujui di `/admin/dashboard` |
| Gagal registrasi kolom tidak ada | Migrasi `role`/`status` belum dijalankan | Jalankan SQL migrasi di [database.md](database.md) |
| "Checkpoint ... belum tersedia" | `best_resnet50.pt` tidak ada | Salin checkpoint ke `model/checkpoints/` |
| Chat menjawab "batas kuota" | Kuota Gemini habis | Tunggu reset kuota atau ganti `GEMINI_MODEL_NAME` |
| Citra rontgen valid ditolak | Citra berwarna/ber-tint kuat | Konversi ke grayscale sebelum unggah |
| Tampilan CSS lama setelah update | Cache browser/Cloudflare | Ctrl+Shift+R, naikkan parameter versi CSS |
| Unggahan > 16 MB gagal (413) | Batas `MAX_CONTENT_LENGTH` | Kompres citra |

## 8. Checklist Produksi

- [ ] `FLASK_SECRET_KEY` acak dan `FLASK_DEBUG=false`
- [ ] Jalankan dengan Gunicorn/WSGI, bukan server dev Flask
- [ ] Kebijakan RLS Supabase diperketat
- [ ] Penyimpanan berkas persisten (volume atau object storage) untuk `uploads/`
- [ ] Otorisasi pada `/detect/results/<file>` bila data sensitif
- [ ] Backup basis data terjadwal
