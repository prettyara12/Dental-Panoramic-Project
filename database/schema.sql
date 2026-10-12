-- ============================================================
-- Supabase Table Schema
-- Tabel untuk menyimpan data user dan riwayat deteksi penyakit gigi
--
-- Jalankan SQL ini di Supabase SQL Editor:
-- https://supabase.com/dashboard → SQL Editor → New Query
-- ============================================================

-- Hapus tabel lama jika ada
DROP TABLE IF EXISTS detection_history;
DROP TABLE IF EXISTS history;
DROP TABLE IF EXISTS users;

-- Tabel users
CREATE TABLE users (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    fullname VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    avatar_url TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Tabel history
CREATE TABLE history (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    result_id TEXT UNIQUE NOT NULL,
    original_image TEXT NOT NULL,
    gradcam_image TEXT,
    disease_class TEXT,
    bounding_box TEXT,
    confidence_score NUMERIC,
    gemini_analysis TEXT,
    chat_history TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index untuk query yang sering digunakan
CREATE INDEX idx_users_email ON users (email);
CREATE INDEX idx_history_user_id ON history (user_id);
CREATE INDEX idx_history_created_at ON history (created_at DESC);
CREATE INDEX idx_history_result_id ON history (result_id);

-- Enable Row Level Security (RLS)
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE history ENABLE ROW LEVEL SECURITY;

-- Policy: allow all operations (untuk development)
-- Ganti dengan policy yang lebih ketat untuk production
CREATE POLICY "Allow all operations on users" ON users
    FOR ALL USING (true) WITH CHECK (true);

CREATE POLICY "Allow all operations on history" ON history
    FOR ALL USING (true) WITH CHECK (true);

-- Tabel chat_sessions (Sesi konsultasi bebas/umum tanpa hasil deteksi)
CREATE TABLE IF NOT EXISTS chat_sessions (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id TEXT UNIQUE NOT NULL,
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    chat_history TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id ON chat_sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at ON chat_sessions (updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_session_id ON chat_sessions (session_id);

ALTER TABLE chat_sessions ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Allow all operations on chat_sessions" ON chat_sessions
    FOR ALL USING (true) WITH CHECK (true);

