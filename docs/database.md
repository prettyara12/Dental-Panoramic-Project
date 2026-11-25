# Dokumentasi Basis Data

DentAI memakai **Supabase (PostgreSQL)** melalui klien `supabase-py` di `app/services/supabase_service.py`. Diagram relasi: [diagram/erd.md](diagram/erd.md).

> Autentikasi tidak memakai Supabase Auth; pengguna disimpan di tabel `users` milik aplikasi dengan sandi ter-hash Werkzeug.

---

## 1. Tabel `users`

| Kolom | Tipe | Constraint | Keterangan |
|---|---|---|---|
| `id` | UUID | PK, `gen_random_uuid()` | |
| `fullname` | VARCHAR(255) | NOT NULL | Nama tanpa gelar (UI menambahkan "drg.") |
| `email` | VARCHAR(255) | UNIQUE, NOT NULL | Disimpan lowercase; pencarian `ilike` |
| `password` | VARCHAR(255) | NOT NULL | Hash `generate_password_hash` |
| `avatar_url` | TEXT | | `/static/uploads/avatars/...` |
| `role` | TEXT | default `doctor` | `doctor` atau `admin` |
| `status` | TEXT | default `pending` | `pending`, `approved`, `rejected`, `suspended` |
| `str_number` | TEXT | | URL dokumen STR/SIP yang diunggah |
| `clinic_institution` | TEXT | | Instansi / klinik |
| `created_at` | TIMESTAMPTZ | default `NOW()` | |
| `updated_at` | TIMESTAMPTZ | default `NOW()` | Diperbarui oleh aplikasi |

Aturan bisnis:
- `role` kosong dibaca sebagai `doctor`; `status` kosong dibaca sebagai `approved` (kompatibilitas akun lama).
- Hanya `doctor` yang diperiksa statusnya saat login; `admin` selalu boleh masuk.

## 2. Tabel `history`

| Kolom | Tipe | Constraint | Keterangan |
|---|---|---|---|
| `id` | UUID | PK | |
| `user_id` | UUID | FK → `users.id` ON DELETE CASCADE | Pemilik rekam |
| `result_id` | TEXT | UNIQUE, NOT NULL | 8 karakter pertama UUID4 |
| `original_image` | TEXT | NOT NULL | Nama berkas di `uploads/` |
| `gradcam_image` | TEXT | | `<result_id>_gradcam.jpg` atau kosong |
| `disease_class` | TEXT | | JSON array nama kelas, mis. `["Caries","Filling"]` |
| `bounding_box` | TEXT | | JSON array `[[x1,y1,x2,y2], ...]` |
| `confidence_score` | NUMERIC | | Confidence tertinggi pada citra |
| `gemini_analysis` | TEXT | | Markdown interpretasi (diisi asinkron) |
| `chat_history` | TEXT | | JSON array `{"role": "user"\|"model", "content": "..."}` |
| `created_at` | TIMESTAMPTZ | default `NOW()` | |

## 3. Tabel `chat_sessions`

| Kolom | Tipe | Constraint | Keterangan |
|---|---|---|---|
| `id` | UUID | PK | |
| `session_id` | TEXT | UNIQUE, NOT NULL | Format `sess_<8 hex>` |
| `user_id` | UUID | FK → `users.id` ON DELETE CASCADE | |
| `title` | TEXT | NOT NULL | 42 karakter pertama pesan pertama |
| `chat_history` | TEXT | | JSON array pesan |
| `created_at`, `updated_at` | TIMESTAMPTZ | default `NOW()` | |

## 4. Indeks

| Indeks | Tabel (kolom) |
|---|---|
| `idx_users_email` | `users (email)` |
| `idx_history_user_id` | `history (user_id)` |
| `idx_history_created_at` | `history (created_at DESC)` |
| `idx_history_result_id` | `history (result_id)` |
| `idx_chat_sessions_user_id` | `chat_sessions (user_id)` |
| `idx_chat_sessions_updated_at` | `chat_sessions (updated_at DESC)` |
| `idx_chat_sessions_session_id` | `chat_sessions (session_id)` |

---

## 5. Instalasi Skema Baru

1. Buka Supabase Dashboard → **SQL Editor** → New query.
2. Jalankan [`database/schema.sql`](../database/schema.sql).

   > Perhatian: skrip ini diawali `DROP TABLE IF EXISTS` sehingga **menghapus data lama**. Jangan dijalankan pada basis data produksi yang sudah berisi data.

3. Jalankan migrasi kolom peran & verifikasi di bawah (belum tercantum di `schema.sql`).
4. Buat akun Admin pertama.

### Migrasi kolom peran & verifikasi

Kolom ini dipakai oleh fitur Admin dan registrasi STR/SIP:

```sql
ALTER TABLE users ADD COLUMN IF NOT EXISTS role TEXT DEFAULT 'doctor';
ALTER TABLE users ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'pending';
ALTER TABLE users ADD COLUMN IF NOT EXISTS str_number TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS clinic_institution TEXT;

-- Akun yang sudah ada sebelum fitur approval dianggap telah disetujui
UPDATE users SET status = 'approved' WHERE status IS NULL;
```

### Membuat akun Admin pertama

Tidak ada halaman pembuatan Admin. Daftarkan akun biasa melalui `/auth/register`, lalu:

```sql
UPDATE users
SET role = 'admin', status = 'approved'
WHERE email = '<email-admin>';
```

---

## 6. Keamanan Data

- RLS diaktifkan tetapi kebijakannya `USING (true) WITH CHECK (true)` (mode pengembangan). Simpan `SUPABASE_KEY` hanya di server (`.env`), jangan pernah di JavaScript klien.
- Untuk produksi, ganti kebijakan dengan aturan berbasis peran, atau gunakan *service role key* di server dan tolak akses `anon`.
- Isolasi per pengguna saat ini dijamin di lapisan aplikasi (`.eq("user_id", user_id)` di setiap query riwayat dan sesi).
- Hash sandi tidak pernah dikembalikan ke template (`user.pop("password")`).

## 7. Cadangan & Pemeliharaan

| Aktivitas | Cara |
|---|---|
| Backup | Supabase Dashboard → Database → Backups, atau `pg_dump` dari connection string |
| Membersihkan berkas yatim | Hapus folder `uploads/results/<id>` yang `result_id`-nya tidak ada di `history` |
| Audit akun | Dashboard Admin dengan filter `pending` |
