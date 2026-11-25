# Design System: DentAI "Clinical Medical Pro"

> Spesifikasi visual dan komponen antarmuka DentAI. Sumber kebenaran implementasi adalah token CSS di [`app/static/css/style.css`](../app/static/css/style.css) (blok `:root`). Ringkasan arah gaya tersedia di [`DESIGN.md`](../DESIGN.md) pada root proyek.

---

## 1. Prinsip Desain

| Prinsip | Penerapan |
|---|---|
| **Klinis & tenang** | Latar terang netral (slate), satu warna merek biru klinis, tanpa dekorasi yang tidak membawa informasi. |
| **Citra adalah pusat** | Radiograf ditampilkan di *darkroom viewport* gelap (`#090d16`) agar kontras tulang dan gigi maksimal. |
| **Transparan** | Setiap hasil AI disertai sumbernya: confidence, Grad-CAM, dan disclaimer *second opinion*. |
| **Fungsional, bukan atraktif** | Gerak hanya untuk umpan balik (hover, fokus, loading scan), durasi 150 sampai 320 ms. |
| **Aksesibel** | Kontras WCAG AA, fokus keyboard jelas, target sentuh minimal 44 px. |

### Dial karakter (Anti-Slop)

| Dial | Nilai | Arti |
|---|---|---|
| ENERGY | 2 (Balanced) | Profesional dan meyakinkan, tidak mencolok. |
| RHYTHM | 2 (Structured) | Panel citra, matriks komparasi, tabel log, dan chat dengan proporsi teratur. |
| MOTION | 2 (Functional) | Transisi mikro saja; tanpa *bounce*, *float*, atau *pulse* dekoratif. |

---

## 2. Design Tokens

### 2.1 Warna

#### Latar & permukaan

| Token | Nilai | Penggunaan |
|---|---|---|
| `--bg-app` | `#f8fafc` | Latar halaman |
| `--bg-surface` | `#ffffff` | Kartu, navbar, input |
| `--bg-subtle` | `#f1f5f9` | Area sekunder, hover baris |
| `--bg-darkroom` | `#090d16` | Viewport radiograf |

#### Teks

| Token | Nilai | Penggunaan |
|---|---|---|
| `--text-primary` | `#0f172a` | Judul, teks utama |
| `--text-secondary` | `#334155` | Paragraf |
| `--text-muted` | `#64748b` | Keterangan, hint |
| `--text-inverse` | `#ffffff` | Teks di atas warna merek |

#### Merek

| Token | Nilai | Penggunaan |
|---|---|---|
| `--brand-primary` | `#0f4c81` | Tombol primer, logo, judul penting |
| `--brand-primary-hover` | `#0a355c` | Hover tombol primer |
| `--brand-accent` | `#0284c7` | Tautan, fokus, tab aktif, garis scan |
| `--brand-accent-hover` | `#0369a1` | Hover aksen, teks badge klinis |
| `--brand-accent-subtle` | `#e0f2fe` | Latar badge klinis, highlight, zona unggah aktif |

#### Garis tepi

| Token | Nilai |
|---|---|
| `--border-subtle` | `#e2e8f0` |
| `--border-default` | `#cbd5e1` |
| `--border-strong` | `#94a3b8` |

#### Status

| Token | Teks | Latar |
|---|---|---|
| Success | `--status-success` `#059669` | `--status-success-bg` `#ecfdf5` |
| Warning | `--status-warning` `#d97706` | `--status-warning-bg` `#fffbeb` |
| Danger | `--status-danger` `#dc2626` | `--status-danger-bg` `#fef2f2` |
| Info | `--status-info` `#0284c7` | `--status-info-bg` `#f0f9ff` |

#### Tag patologi

| Kategori | Teks | Latar | Border | Kelas CSS |
|---|---|---|---|---|
| Karies | `#b45309` | `#fef3c7` | `#fcd34d` | `.badge-caries` |
| Lesi periapikal | `#b91c1c` | `#fee2e2` | `#fca5a5` | `.badge-periapical` |
| Gigi impaksi | `#4338ca` | `#e0e7ff` | `#a5b4fc` | `.badge-impacted` |
| Normal | `#047857` | `#ecfdf5` | `#a7f3d0` | `.badge-normal` |

#### Warna anotasi pada citra (OpenCV, `gradcam/visualize.py`)

- Kelas 0 Caries: merah, kelas 1 Crown: oranye, kelas 2 Filling: kuning.
- Kelas lain: warna HSV deterministik `hue = (class_id × 137,5) mod 180`, sehingga satu kelas selalu berwarna sama di semua hasil.
- Grad-CAM memakai colormap **JET** (merah = atensi tinggi, biru = rendah), alpha overlay 0,5.

### 2.2 Tipografi

| Token | Nilai | Penggunaan |
|---|---|---|
| `--font-sans` | `Inter` (300 sampai 800), fallback sistem | Seluruh teks antarmuka |
| `--font-mono` | `JetBrains Mono` (400 sampai 600) | ID pemeriksaan, confidence, nama berkas, dimensi citra (`.text-mono`) |

| Elemen | Ukuran | Bobot | Catatan |
|---|---|---|---|
| `h1` | 2,25 rem | 700 | `letter-spacing: -0.02em`, `line-height: 1.25` |
| `h2` | 1,75 rem | 700 | |
| `h3` | 1,35 rem | 700 | |
| `h4` | 1,15 rem | 700 | |
| Body | 1 rem | 400 | `line-height: 1.6`, warna `--text-secondary` |
| Tombol | 0,92 rem | 600 | |
| Badge | 0,75 rem | 600 | `letter-spacing: 0.02em` |

Font dimuat dari Google Fonts di `base.html` dengan `display=swap`.

### 2.3 Spasi (kelipatan 4 px)

| Token | Nilai |
|---|---|
| `--space-2xs` | 4 px |
| `--space-xs` | 8 px |
| `--space-sm` | 12 px |
| `--space-md` | 16 px |
| `--space-lg` | 24 px |
| `--space-xl` | 32 px |
| `--space-2xl` | 48 px |
| `--space-3xl` | 64 px |

### 2.4 Radius

| Token | Nilai | Contoh |
|---|---|---|
| `--radius-xs` | 4 px | Elemen kecil |
| `--radius-sm` | 6 px | Badge, tab viewer |
| `--radius-md` | 8 px | Tombol, input, metric card, viewport |
| `--radius-lg` | 12 px | Kartu, zona unggah, bubble chat |
| `--radius-xl` | 16 px | Modal |
| `--radius-pill` | 9999 px | Avatar, chip |

### 2.5 Elevasi

| Token | Nilai |
|---|---|
| `--shadow-xs` | `0 1px 2px rgba(15,23,42,.05)` |
| `--shadow-sm` | `0 1px 3px rgba(15,23,42,.08), 0 1px 2px rgba(15,23,42,.04)` |
| `--shadow-md` | `0 4px 6px -1px rgba(15,23,42,.07), 0 2px 4px -2px rgba(15,23,42,.04)` |
| `--shadow-lg` | `0 10px 15px -3px rgba(15,23,42,.08), 0 4px 6px -4px rgba(15,23,42,.03)` |

### 2.6 Gerak

| Token | Nilai | Penggunaan |
|---|---|---|
| `--transition-fast` | 150 ms ease | Warna tautan, border input, tab |
| `--transition-normal` | 220 ms ease | Tombol, kartu, zona unggah |
| `--transition-smooth` | 320 ms cubic-bezier(0.16, 1, 0.3, 1) | Drawer, panel |

Animasi khusus:
- `scan-sweep`: garis scan cyan bergerak kiri-kanan di atas pratinjau citra selama deteksi (1,8 s, `ease-in-out`, `alternate`, berbasis `transform`).
- `typing-dot`: indikator AI sedang mengetik.
- `skeleton-header-pulse`: *skeleton* saat interpretasi Gemini dimuat.

### 2.7 Breakpoint

| Lebar maks. | Perubahan utama |
|---|---|
| 960 px | Grid hasil dan katalog menyempit |
| 860 px | Navigasi berubah menjadi menu *toggle* (`.nav-toggle`) |
| 640 px | Kartu dan grid satu kolom |
| 580 px | Penyesuaian panel chat & profil |
| 480 px | Padding kontainer dan ukuran judul diperkecil |

---

## 3. Komponen

| Komponen | Kelas utama | Spesifikasi |
|---|---|---|
| **Tombol** | `.btn` + `.btn-primary` / `.btn-secondary` / `.btn-accent` / `.btn-danger`, ukuran `.btn-sm` (36 px), default (44 px), `.btn-lg` (48 px), `.btn-icon` | Padding 10×20 px, radius 8 px, bobot 600 |
| **Badge** | `.badge` + `.badge-clinical`, `.badge-clinical-dark`, `.badge-success`, `.badge-normal`, tag patologi | Padding 3×10 px, radius 6 px |
| **Kartu** | `.card`, `.card-header`, `.card-title`, `.card-subtitle` | Latar putih, border subtil, radius 12 px, padding 32 px |
| **Metric card** | `.metric-card`, `.metric-label`, `.metric-value` | Kartu ringkas untuk angka/statistik |
| **Form** | `.form-group`, `.form-label`, `.form-input`, `.form-hint` | Input tinggi minimal 44 px, fokus outline aksen |
| **Navbar** | `.navbar`, `.nav-container`, `.nav-brand`, `.nav-links`, `.nav-link`, `.nav-user-menu`, `.nav-user-dropdown` | Sticky, latar putih, menu pengguna dengan avatar |
| **Flash** | `.flash-container`, `.flash-message` + `.flash-success` / `.flash-error` / `.flash-warning`, `.flash-close` | Muncul dengan fade 250 ms, dapat ditutup |
| **Zona unggah** | `.upload-zone`, `.upload-icon-wrapper`, `.upload-preview`, `.upload-file-meta` | Border putus-putus 2 px, state `.dragover` dan `.is-scanning` |
| **Scan loader** | `.scan-frame`, `.scan-line`, state `.scanning` | Loading hanya di atas citra, bukan overlay layar penuh |
| **Darkroom viewport** | `.darkroom-viewport`, `.viewer-container`, `.viewer-header`, `.viewer-tabs`, `.viewer-tab-btn`, `.viewport-toolbar` | Latar `#090d16`, tinggi minimal 380 px, tab `role="tab"` |
| **Grad-CAM** | `.gradcam-dual-container`, `.gradcam-subcard`, `.gradcam-intensity-card`, `.gradcam-gradient-bar`, `.gradcam-scale-labels` | Heatmap murni + overlay, skala intensitas JET |
| **Temuan** | `.diagnosis-grid`, `.finding-item`, `.finding-info`, `.finding-meta` | Daftar kelas terdeteksi dengan confidence |
| **Katalog kelas** | `.class-card-item`, `.class-card-thumb-*`, `.class-card-body`, `.class-lightbox-*` | Thumbnail WebP 540 px, lightbox citra penuh |
| **Pipeline** | `.pipeline-grid`, `.pipeline-step-card`, `.pipeline-step-num` | Alur kerja sistem di beranda/tentang |
| **Chat** | `.chat-container`, `.chat-message`, `.chat-avatar`, `.chat-bubble`, `.chat-input-area`, `.typing-indicator`, `.suggestion-chip` | Bubble radius 12 px, chip topik klinis |
| **Chat inline (hasil)** | `.result-chat-section`, `.inline-chat-*`, `.inline-msg-*` | Diskusi terikat satu pemeriksaan |
| **Laci riwayat chat** | `.chat-drawer`, `.chat-drawer-backdrop`, `.chat-drawer-tabs`, `.chat-session-card` | Filter semua/pemeriksaan/umum, ditutup lewat tombol atau klik backdrop |
| **Tabel** | `.table-responsive`, `.table`, `.table-thumbnail` | Riwayat pemeriksaan & daftar dokter |
| **Modal** | `.modal-overlay`, `.modal-content`, `.modal-icon-wrapper`, `.modal-actions` | Konfirmasi hapus/reset, radius 16 px |
| **Empty state** | `.empty-state`, `.empty-icon-wrapper`, `.empty-title`, `.empty-desc` | Wajib di setiap daftar data |
| **Skeleton** | `.clinical-skeleton-wrapper`, `.clinical-skeleton-line` | Placeholder interpretasi AI |
| **Profil** | `.profile-hero-card`, `.profile-avatar-container`, `.profile-stats-grid`, `.profile-stat-box` | Avatar foto atau inisial |
| **Disclaimer** | `.disclaimer-callout` | Penegasan bahwa AI bukan diagnosis definitif |

### 3.1 State wajib

Setiap tampilan data menyediakan:

| State | Contoh implementasi |
|---|---|
| Kosong | Riwayat belum ada, laci chat kosong, ground truth belum diunggah |
| Memuat | Garis scan di citra, skeleton interpretasi, indikator mengetik |
| Galat | Flash error, pesan validasi citra ditolak, respons cadangan AI |
| Berhasil | Flash success, badge "Siap Dianalisis" |

---

## 4. Pola Halaman

| Halaman | Template | Pola tata letak |
|---|---|---|
| Beranda | `index.html` | Hero, pipeline 4 langkah, katalog 31 kelas + lightbox |
| Tentang Riset | `about.html` | Narasi riset dan teknologi |
| Masuk / Daftar | `login.html`, `register.html` | Kartu terpusat lebar sempit |
| Deteksi | `detect.html` | Zona unggah besar, opsi Grad-CAM, badge arsitektur, panduan input |
| Hasil | `result.html` | Viewer darkroom bertab, daftar temuan, Grad-CAM, interpretasi AI, chat inline |
| Riwayat | `history.html` | Tabel dengan thumbnail dan aksi |
| Konsultasi Klinis | `chatbot.html` | Panel chat, banner konteks aktif, chip topik, laci riwayat |
| Profil | `profile.html` | Hero profil, statistik, form data & kata sandi |
| Admin | `admin/dashboard.html` | Statistik status, filter + pencarian, tabel dokter, pratinjau dokumen, modal aksi |

---

## 5. Aksesibilitas

- Fokus: `:focus-visible` memakai outline 2 px `--brand-accent` dengan offset 2 px.
- Target sentuh: tombol dan input minimal 44 px.
- Zona unggah dapat diaktifkan dengan Enter/Spasi (`role` dan `tabindex`).
- Tab viewer memakai `role="tab"` dan `aria-selected`.
- Modal, lightbox, dan menu pengguna dapat ditutup dengan tombol Escape.
- Gambar memiliki `alt` deskriptif; elemen dekoratif `aria-hidden="true"`.

## 6. Pedoman Konten

- Bahasa Indonesia medis baku; sapa pengguna sebagai "Dokter" atau "drg.".
- Hindari em dash, jargon pemasaran AI generik, dan klaim diagnosis definitif.
- Angka teknis (confidence, ID, ukuran berkas) ditulis dengan `.text-mono`.
- Pesan galat menjelaskan penyebab dan langkah berikutnya.

## 7. Cara Menambah Komponen Baru

1. Gunakan token yang ada; jangan menulis warna heksadesimal baru kecuali menambah token di `:root`.
2. Pastikan tinggi kontrol interaktif minimal 44 px dan ada state fokus.
3. Sediakan state kosong, memuat, dan galat.
4. Uji pada lebar 375 px dan 1440 px.
5. Tambahkan kelas baru ke tabel komponen di dokumen ini.
