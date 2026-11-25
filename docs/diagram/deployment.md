# Deployment Diagram

## 1. Topologi Aktif: Laptop Lokal + Cloudflare Tunnel

```mermaid
flowchart LR
    subgraph User["Perangkat Pengguna"]
        BR["Browser"]
    end

    subgraph CF["Cloudflare Edge"]
        DNS["DNS dentai.tiarapretty.my.id"]
        EDGE["Proxy + Cache statis<br/>(max-age 4 jam)"]
    end

    subgraph Laptop["Laptop Windows (host)"]
        CFD["cloudflared.exe<br/>tunnel run dentai"]
        subgraph Py["venv Python 3.12"]
            FL["Flask dev server<br/>run.py · 127.0.0.1:5000"]
            TORCH["PyTorch CPU + Ultralytics<br/>best_resnet50.pt"]
        end
        DISK[("app/static/uploads<br/>assets/labels")]
    end

    SB[("Supabase<br/>PostgreSQL")]
    GM["Google Gemini API"]

    BR -- HTTPS --> DNS --> EDGE
    EDGE <-- "tunnel keluar (QUIC/HTTP2)" --> CFD
    CFD -- "http://localhost:5000" --> FL
    FL --> TORCH
    FL --> DISK
    FL -- HTTPS --> SB
    FL -- HTTPS --> GM
```

Peluncur: `start_dentai.bat` (menjalankan Flask lalu tunnel). Konfigurasi ingress: `cloudflared_config.yml`.

## 2. Opsi Kontainer (Docker / Render / Railway / Hugging Face Spaces)

```mermaid
flowchart LR
    BR["Browser"] -- HTTPS --> PAAS["Platform PaaS<br/>(router + TLS)"]
    subgraph C["Container python:3.12-slim"]
        GU["Gunicorn app:create_app()<br/>1 worker · 2-4 thread · timeout 120-180 s"]
        APP["Flask + PyTorch CPU"]
        CK["model/checkpoints/*.pt<br/>(disalin saat build)"]
        EPH[("Filesystem efemeral<br/>uploads/")]
    end
    PAAS -- "$PORT (default 7860)" --> GU --> APP
    APP --> CK
    APP --> EPH
    APP --> SB[("Supabase")]
    APP --> GM["Gemini API"]
```

## 3. Opsi Serverless (Vercel, eksperimental)

```mermaid
flowchart LR
    BR["Browser"] --> V["Vercel Edge"]
    V --> FN["Python Function<br/>api/index.py → create_app()"]
    FN --> TMP[("/tmp/uploads<br/>(read-only FS kecuali /tmp)")]
    FN --> SB[("Supabase")]
    FN --> GM["Gemini API"]
```

> Catatan: ukuran PyTorch + checkpoint (± 85 MB) melampaui batas umum fungsi serverless, sehingga Vercel lebih cocok untuk demo antarmuka daripada inferensi.

## Spesifikasi Node

| Node | Perangkat lunak | Port | Catatan |
|---|---|---|---|
| Browser | Chrome/Edge/Firefox modern | 443 | JavaScript wajib aktif |
| Cloudflare | Tunnel + proxy | 443 | Cache aset statis; `style.css` memakai parameter versi |
| Host Flask | Python 3.12, Flask 3.1, PyTorch 2.7 CPU, Ultralytics ≥ 8.2 | 5000 (lokal) / `$PORT` | Satu proses server saja (hindari instans ganda di port yang sama) |
| Supabase | PostgreSQL terkelola | 443 | Tabel `users`, `history`, `chat_sessions` |
| Gemini | Google Generative AI | 443 | Model diatur `GEMINI_MODEL_NAME` |
