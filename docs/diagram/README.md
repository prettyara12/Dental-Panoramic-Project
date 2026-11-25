# Diagram Sistem DentAI

Seluruh diagram ditulis dalam **Mermaid** sehingga dapat dirender langsung oleh GitHub, VS Code (ekstensi *Markdown Preview Mermaid Support*), atau [mermaid.live](https://mermaid.live) untuk diekspor ke PNG/SVG (misalnya untuk naskah skripsi).

| Diagram | Berkas | Isi |
|---|---|---|
| Use Case | [use-case.md](use-case.md) | Aktor Publik, Dokter, Admin, dan sistem eksternal beserta kasus penggunaannya |
| Activity & State | [activity.md](activity.md) | Alur registrasi-verifikasi, deteksi, konsultasi, ground truth, dan status akun |
| Sequence | [sequence.md](sequence.md) | Interaksi antarobjek: login, deteksi, interpretasi async, chat, ground truth, approval |
| Class | [class.md](class.md) | Kelas service, ML, dan arsitektur model kustom |
| ERD | [erd.md](erd.md) | Relasi tabel `users`, `history`, `chat_sessions` |
| DFD | [dfd.md](dfd.md) | Diagram konteks (level 0) dan level 1 |
| Deployment | [deployment.md](deployment.md) | Topologi lokal + Cloudflare Tunnel serta opsi Docker/Render/Vercel |
| Arsitektur model | [../model-ml.md](../model-ml.md#2-arsitektur) | Diagram YOLOv8m-ResNet50 |
| Komponen | [../arsitektur-sistem.md](../arsitektur-sistem.md#1-gaya-arsitektur) | Diagram komponen lapisan aplikasi |

Notasi: nama rute ditulis apa adanya (`/detect/run`), nama kelas dan metode mengikuti kode sumber.
