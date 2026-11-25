# Dokumentasi DentAI

Indeks seluruh dokumentasi proyek **DentAI: Sistem Klasifikasi & Lokalisasi Penyakit Gigi pada Citra Radiograf Panoramik** (Tugas Akhir / Skripsi).

## Mulai dari sini

| Dokumen | Untuk siapa | Isi |
|---|---|---|
| [PRD.md](PRD.md) | Semua | Tujuan produk, persona, fitur, user story, kebutuhan non-fungsional, risiko |
| [panduan-pengguna.md](panduan-pengguna.md) | Dokter, Admin | Cara memakai aplikasi langkah demi langkah |
| [deployment.md](deployment.md) | Pengembang | Instalasi lokal, `.env`, Cloudflare Tunnel, Docker, Render, troubleshooting |

## Teknis

| Dokumen | Isi |
|---|---|
| [arsitektur-sistem.md](arsitektur-sistem.md) | Lapisan aplikasi, komponen, alur data, keamanan, keputusan arsitektur |
| [api-reference.md](api-reference.md) | Seluruh rute HTTP, parameter, contoh respons JSON, kode status |
| [database.md](database.md) | Skema Supabase, migrasi, pembuatan Admin, keamanan data |
| [model-ml.md](model-ml.md) | Arsitektur YOLOv8m-ResNet50, 31 kelas, hyperparameter, metrik, Grad-CAM |
| [design-system.md](design-system.md) | Token warna, tipografi, spasi, komponen, aksesibilitas |
| [testing.md](testing.md) | Suite test, cara menjalankan, skenario UAT |

## Diagram

| Diagram | Berkas |
|---|---|
| Indeks diagram | [diagram/README.md](diagram/README.md) |
| Use Case | [diagram/use-case.md](diagram/use-case.md) |
| Activity & State | [diagram/activity.md](diagram/activity.md) |
| Sequence | [diagram/sequence.md](diagram/sequence.md) |
| Class | [diagram/class.md](diagram/class.md) |
| ERD | [diagram/erd.md](diagram/erd.md) |
| DFD | [diagram/dfd.md](diagram/dfd.md) |
| Deployment | [diagram/deployment.md](diagram/deployment.md) |

## Laporan & Catatan Pengembangan (arsip)

| Dokumen | Isi |
|---|---|
| [laporan_review_arsitektur_model.md](laporan_review_arsitektur_model.md) | Review arsitektur model dan pipeline inferensi |
| [laporan_investigasi_migrasi_ultralytics.md](laporan_investigasi_migrasi_ultralytics.md) | Investigasi migrasi ke Ultralytics 31 kelas |
| [superpowers/plans/](superpowers/plans/) | Rencana implementasi fitur (riwayat chat, ground truth, unggah tunggal) |

## Konvensi

- Bahasa: Indonesia; istilah teknis/kode tetap dalam bahasa aslinya.
- Diagram memakai Mermaid (render di GitHub/VS Code, ekspor PNG/SVG via [mermaid.live](https://mermaid.live)).
- Dokumen ini bersifat *as-built*: ditulis dari kode yang berjalan. Bila kode berubah, perbarui dokumen terkait di commit yang sama.
