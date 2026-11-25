# DESIGN.md — DentAI Design System & Style Direction

> Identitas visual dan spesifikasi antarmuka untuk instrumen radiografi dental berbantuan komputer.
>
> Spesifikasi lengkap token, komponen, dan pola halaman: [docs/design-system.md](docs/design-system.md).

---

## 1. Identitas & Karakter Produk (Identity & Character)
- **Nama Produk**: DentAI (Dental Radiography Assistant & Clinical Copilot)
- **Ranah Aplikasi**: Radiologi Kedokteran Gigi (Sistem Analisis Citra Panoramik X-Ray)
- **Target Pengguna**: Dokter gigi, radiolog maksilofasial, peneliti akademis, dan mahasiswa kedokteran gigi.
- **Mood & Atmosfer**: *Clinical, Rigorous, Trustworthy, Modern, Transparent*.
- **Prinsip Utama**: Antarmuka berfokus pada kejelasan data diagnostik medis tanpa distraksi visual dekoratif yang berlebihan. Setiap elemen memiliki tujuan hierarki klinis yang jelas.

---

## 2. Dial Liveliness (Antislop Dials)
- **ENERGY: 2 (Balanced)**
  - Menampilkan otoritas profesional klinis yang tenang dan meyakinkan.
  - Menghindari kesan agresif atau mencolok ala agensi kreatif, namun tetap dinamis dan responsif pada interaksi dokter.
- **RHYTHM: 2 (Structured with Purposeful Variation)**
  - Menggabungkan panel inspeksi citra *darkroom* beresolusi tinggi, matriks komparasi visual, tabel rekam log terstruktur, dan dialog asistif chat yang proporsional.
- **MOTION: 2 (Functional Micro-Transitions)**
  - Menggunakan transisi halus 150ms–250ms untuk tombol, dropdown, dan drawer.
  - Tidak ada animasi berlebihan (*floating*, *bounce*, atau *continuous pulse* tanpa fungsi).

---

## 3. Palet Warna (Color Palette)
Dirancang sesuai standar aksesibilitas WCAG AA (kontras minimum 4.5:1 untuk teks normal):

### Warna Primer & Aksentuasi
- **Brand Primary**: `#0f4c81` (Deep Clinical Blue) — Digunakan untuk elemen utama, tombol primer, dan judul penting.
- **Brand Primary Hover**: `#0a355c`
- **Brand Accent**: `#0284c7` (Sky Radiograph Blue) — Digunakan untuk fokus, indikator seleksi aktif.
- **Brand Accent Subtle**: `#e0f2fe` — Background badge klinis dan highlight.
- **Brand Accent Text**: `#0369a1` — Teks aksen pada background terang (kontras 4.79:1).

### Warna Latar & Permukaan
- **Background Aplikasi**: `#f8fafc` (Slate Light Tint)
- **Permukaan Kartu/Kontainer**: `#ffffff` (Pure White Surface)
- **Permukaan Subtil**: `#f1f5f9`
- **Viewport Radiograf (Darkroom)**: `#090d16` (Deep Darkroom Viewport untuk visualisasi kontras tinggi citra rontgen).

### Warna Status & Patologi
- **Karies Gigi (Caries)**: Teks `#b45309`, Latar `#fef3c7`, Border `#fcd34d`
- **Lesi Periapikal (Periapical)**: Teks `#b91c1c`, Latar `#fee2e2`, Border `#fca5a5`
- **Gigi Impaksi (Impacted)**: Teks `#4338ca`, Latar `#e0e7ff`, Border `#a5b4fc`
- **Status Normal**: Teks `#047857`, Latar `#ecfdf5`, Border `#a7f3d0` (kontras 4.88:1)
- **Peringatan / Alert**: `#d97706` / `#dc2626`

---

## 4. Tipografi (Typography)
- **Font Utama (Sans-Serif)**: `Inter`, `-apple-system`, `BlinkMacSystemFont`, `'Segoe UI'`, sans-serif.
  - Memberikan keterbacaan tinggi pada teks diagnosa klinis dan metrik numerik.
- **Font Data Teknis (Monospace)**: `JetBrains Mono`, monospace.
  - Digunakan untuk ID rekam medis, persentase nilai keyakinan, dan dimensi resolusi citra.

---

## 5. Komponen & Aksesibilitas
- **Target Ketukan Mobile**: Minimal 44px tinggi/lebar untuk semua kontrol interaktif di perangkat bergerak (R-03).
- **Aksesibilitas Keyboard**: Semua elemen interaktif dapat dijangkau via Tab/Shift+Tab, dialog/modal/drawer dapat ditutup dengan tombol Escape (R-32).
- **Status State**: Setiap tampilan data memiliki Empty State, Loading State, dan Error State yang informatif (R-27).
- **Anti-Slop Cleanliness**: Bebas dari em dash (`—`), buzzword AI generik, card copy-paste tanpa alur, dan dekorasi tanpa tujuan klinis.
