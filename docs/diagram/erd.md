# Entity Relationship Diagram

Basis data: **Supabase (PostgreSQL)**. Detail kolom, indeks, dan SQL migrasi ada di [../database.md](../database.md).

```mermaid
erDiagram
    users ||--o{ history : "memiliki pemeriksaan"
    users ||--o{ chat_sessions : "memiliki sesi konsultasi"

    users {
        uuid id PK "gen_random_uuid()"
        varchar fullname "NOT NULL"
        varchar email UK "NOT NULL, disimpan lowercase"
        varchar password "hash Werkzeug"
        text avatar_url "nullable"
        text role "doctor | admin"
        text status "pending | approved | rejected | suspended"
        text str_number "URL dokumen STR/SIP"
        text clinic_institution "instansi / klinik"
        timestamptz created_at
        timestamptz updated_at
    }

    history {
        uuid id PK
        uuid user_id FK "ON DELETE CASCADE"
        text result_id UK "8 karakter UUID"
        text original_image "nama berkas di uploads/"
        text gradcam_image "result_id_gradcam.jpg"
        text disease_class "JSON array nama kelas"
        text bounding_box "JSON array [x1,y1,x2,y2]"
        numeric confidence_score "confidence tertinggi"
        text gemini_analysis "markdown interpretasi"
        text chat_history "JSON array {role, content}"
        timestamptz created_at
    }

    chat_sessions {
        uuid id PK
        text session_id UK "sess_xxxxxxxx"
        uuid user_id FK "ON DELETE CASCADE"
        text title "42 karakter pertama pesan"
        text chat_history "JSON array {role, content}"
        timestamptz created_at
        timestamptz updated_at
    }
```

## Kardinalitas

| Relasi | Kardinalitas | Keterangan |
|---|---|---|
| `users` → `history` | 1 : 0..N | Satu dokter memiliki banyak pemeriksaan; dihapus berantai saat akun dihapus. |
| `users` → `chat_sessions` | 1 : 0..N | Konsultasi umum tanpa citra. |
| `history` → percakapan | 1 : 1 (tertanam) | Chat terkait pemeriksaan disimpan di kolom `history.chat_history`, bukan tabel terpisah. |

## Penyimpanan di luar basis data

| Data | Lokasi |
|---|---|
| Citra asli | `app/static/uploads/<nama_berkas>` |
| Artefak hasil | `app/static/uploads/results/<result_id>/` (jpg + `info.json`) |
| Dokumen STR/SIP | `app/static/uploads/str_documents/str_<timestamp>_<nama>` |
| Foto profil | `app/static/uploads/avatars/avatar_<8 char user_id>_<timestamp>.<ext>` |
| Label ground truth | `assets/labels/[<subfolder kelas>/]<stem>.txt` |
