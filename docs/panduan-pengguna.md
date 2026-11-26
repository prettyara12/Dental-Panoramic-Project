# Panduan Pengguna DentAI

Panduan ini ditujukan untuk **Dokter Gigi** dan **Administrator**. Alamat aplikasi: `https://dentai.tiarapretty.my.id` (atau `http://127.0.0.1:5000` saat lokal).

> DentAI adalah alat bantu *second opinion*. Keputusan diagnosis dan tindakan klinis tetap menjadi wewenang dokter pemeriksa.

---

## A. Untuk Dokter Gigi

### 1. Mendaftar Akun

1. Klik **Daftar** di kanan atas.
2. Isi **Nama Lengkap**, **Email**, **Kata Sandi**, dan **Instansi / Klinik**.
3. Unggah dokumen **STR / SIP** (PDF, PNG, atau JPG, maksimal 5 MB).
4. Klik daftar. Akun berstatus **menunggu persetujuan** sampai Administrator memverifikasi dokumen Anda.

### 2. Masuk

1. Klik **Masuk**, isi email dan kata sandi.
2. Bila muncul pesan "menunggu persetujuan", tunggu verifikasi Admin. Bila "dinonaktifkan atau ditolak", hubungi Admin.
3. Setelah berhasil, Anda langsung diarahkan ke halaman **Deteksi**.

### Lupa Kata Sandi

1. Di halaman **Masuk**, klik **Lupa kata sandi?**.
2. Masukkan email akun, klik **Kirim Tautan Atur Ulang**.
3. Buka email dari DentAI (periksa juga folder Spam) dan klik **Atur Ulang Kata Sandi**. Tautan berlaku 1 jam dan hanya bisa dipakai sekali.
4. Isi kata sandi baru dan konfirmasinya, lalu masuk kembali.

### 3. Menjalankan Deteksi

1. Buka menu **Deteksi**.
2. Klik area unggah atau seret berkas citra panoramik ke area tersebut (JPG, JPEG, atau PNG, maksimal 16 MB; resolusi disarankan minimal 640 × 640 piksel).
3. Pastikan pratinjau citra benar dan muncul label **Siap Dianalisis**.
4. Biarkan **Aktifkan Grad-CAM Heatmap** tercentang bila ingin melihat peta atensi model (proses sedikit lebih lama).
5. Klik **Jalankan Deteksi**. Garis pemindaian akan bergerak di atas citra selama proses.
6. Bila citra bukan radiograf gigi (misalnya foto berwarna), sistem menolak dan menampilkan alasannya.

### 4. Membaca Halaman Hasil

| Bagian | Isi |
|---|---|
| Tab **Deteksi** | Citra dengan kotak dan label kelas beserta tingkat keyakinan |
| Tab **Ground Truth** | Anotasi rujukan (bila tersedia) untuk dibandingkan dengan prediksi |
| Tab **Grad-CAM** | Peta panas: merah = area yang paling diperhatikan model, biru = rendah |
| Tab **Komparasi** | Panel berdampingan Original, (Ground Truth), dan Deteksi & Grad-CAM |
| Daftar temuan | Kelas terdeteksi dengan jumlah dan confidence; dapat dipilih per kelas |
| Interpretasi Klinis AI | Resume radiografik, diagnosis banding, pertimbangan perawatan (muncul beberapa detik setelah halaman terbuka) |
| Diskusi | Kolom chat untuk bertanya langsung tentang pemeriksaan ini |

### 5. Menambahkan Ground Truth

Bila tab Ground Truth kosong, klik **Unggah Berkas Anotasi Dokter (.txt YOLO)** lalu pilih berkas `.txt` berformat YOLO (`class_id x_center y_center width height`, nilai 0 sampai 1, atau format poligon). Sistem menyimpan label dan memperbarui visualisasi serta panel komparasi.

### 6. Konsultasi Klinis

- Dari halaman hasil: ketik pertanyaan di kolom diskusi.
- Dari menu **Konsultasi Klinis**: ajukan pertanyaan umum atau pilih chip topik (misalnya "Evaluasi kedalaman karies & pulpa?").
- Klik ikon riwayat untuk membuka **laci sesi**: filter Semua, Pemeriksaan, atau Umum; pilih sesi untuk melanjutkan atau hapus sesi.
- AI hanya membahas radiologi dan kedokteran gigi; pertanyaan di luar topik akan ditolak dengan santun.

### 7. Riwayat Pemeriksaan

Buka menu pengguna (foto/nama di kanan atas) → **Riwayat Pemeriksaan**. Tersedia 50 pemeriksaan terbaru beserta thumbnail, kelas terdeteksi, dan tanggal. Klik untuk membuka hasil, atau hapus rekam melalui tombol hapus dan konfirmasi.

### 8. Profil Akun

Menu pengguna → **Profil Akun**:
- Ubah nama lengkap dan foto profil (JPG, PNG, WEBP).
- Ganti kata sandi (minimal 6 karakter, konfirmasi harus sama).
- Lihat statistik jumlah pemeriksaan.

### 9. Keluar

Menu pengguna → **Keluar** → **Ya, Keluar**.

---

## B. Untuk Administrator

### 1. Masuk

Login dengan akun peran `admin`; Anda diarahkan ke **Kelola Dokter** (`/admin/dashboard`).

### 2. Meninjau Pendaftaran

1. Lihat kartu statistik: total, menunggu, disetujui, ditolak.
2. Gunakan filter status atau kolom pencarian (nama, email, instansi, dokumen).
3. Buka pratinjau dokumen **STR/SIP** setiap pendaftar.

### 3. Aksi Akun Dokter

| Aksi | Efek |
|---|---|
| **Setujui** | Dokter dapat login |
| **Tolak** | Dokter tidak dapat login; dapat disetujui kembali kemudian |
| **Reset Sandi** | Masukkan sandi baru (≥ 6 karakter); sandi tampil di notifikasi untuk diserahkan ke dokter |
| **Hapus Akun Permanen** | Menghapus akun dan seluruh riwayat pemeriksaannya; tidak dapat dibatalkan |

---

## C. Tips & Pertanyaan Umum

| Pertanyaan | Jawaban |
|---|---|
| Mengapa citra saya ditolak? | Citra berwarna atau bukan radiograf gigi. Gunakan ekspor grayscale dari perangkat rontgen. |
| Interpretasi AI tidak muncul? | Layanan Gemini mungkin sibuk atau kuota habis. Muat ulang halaman beberapa saat lagi; hasil deteksi tetap tersimpan. |
| Halaman menampilkan "502 Bad Gateway"? | Server sedang tidak aktif atau restart. Coba lagi beberapa menit kemudian atau hubungi pengelola. |
| Tampilan tidak berubah setelah pembaruan? | Tekan Ctrl+Shift+R untuk memuat ulang tanpa cache. |
| Apakah data pasien aman? | Riwayat hanya dapat dilihat oleh akun yang membuatnya. Hindari mengunggah citra yang memuat identitas pasien. |
