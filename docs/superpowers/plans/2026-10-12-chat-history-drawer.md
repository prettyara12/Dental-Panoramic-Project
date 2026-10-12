# Implementasi Riwayat Chatbot & Drawer Histori Konsultasi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Rencana ini mengimplementasikan fitur penggantian label "Mode Interaktif" dengan ikon riwayat pada header chatbot, panel drawer geser (*sliding drawer*) untuk menampilkan daftar riwayat percakapan, integrasi dengan Histori Pemeriksaan radiograf, dan pembuatan histori otomatis untuk sesi tanya-jawab umum (tanpa pemeriksaan rontgen).

---

## File yang Terlibat
- `database/schema.sql`: Dokumentasi skema tabel `chat_sessions`.
- `app/services/supabase_service.py`: Service database untuk tabel `chat_sessions` dan penggabungan riwayat percakapan.
- `app/routes/chatbot.py`: API endpoint untuk mengambil riwayat sesi, memuat detail sesi, dan menyimpan sesi chat umum.
- `app/templates/chatbot.html`: Penggantian badge "Mode Interaktif" dengan tombol ikon riwayat, penambahan markup Drawer riwayat dan filter tab.
- `app/static/css/style.css`: Styling responsif untuk Sliding Drawer, overlay backdrop, badge filter, dan tombol ikon.
- `app/static/js/chatbot.js`: Logika buka/tutup drawer, pemuatan percakapan secara *seamless* tanpa reload, fungsi obrolan baru, dan manajemen state sesi.

---

### Task 1: Skema Database & Service Layer Supabase
- [x] Buat tabel `chat_sessions` di Supabase melalui query SQL langsung.
- [x] Tambahkan method penanganan sesi chat di `app/services/supabase_service.py`:
  - `create_chat_session(user_id, session_id, title, chat_history)`
  - `get_chat_session(session_id, user_id)`
  - `update_chat_session_history(session_id, chat_history, user_id)`
  - `get_all_chat_sessions(user_id)`: Mengambil dan menyatukan riwayat pemeriksaan (dari tabel `history`) dan riwayat chat umum (dari tabel `chat_sessions`), diurutkan kronologis terbaru.
  - `delete_chat_session(session_id, user_id)`
- [x] Buat scratch script verifikasi dan jalankan pengujian integrasi database.

### Task 2: API Endpoints Backend untuk Riwayat Chat
- [x] Perbarui `app/routes/chatbot.py`:
  - Tambahkan route `GET /chat/sessions` untuk mengembalikan daftar seluruh sesi chat milik user dalam format JSON.
  - Tambahkan route `GET /chat/session/<session_or_result_id>` untuk mengambil pesan lengkap dan metadata suatu sesi.
  - Modifikasi route `POST /chat/send`:
    - Mendukung `session_id` untuk chat umum.
    - Jika tidak ada `result_id` dan tidak ada `session_id`, otomatis membuat `session_id` baru (`sess_xxxx`), menetapkan judul otomatis dari pertanyaan pertama user (maks 45 karakter), dan menyimpannya ke `chat_sessions`.
    - Mengembalikan `session_id` dan `title` dalam respons JSON.
- [x] Uji endpoint dengan request lokal dan pastikan response JSON valid.

### Task 3: Pembaruan Antarmuka (UI) Header Chat & Komponen Drawer Riwayat
- [x] Modifikasi `app/templates/chatbot.html`:
  - Hapus `<span class="badge badge-clinical">Mode Interaktif</span>`.
  - Ganti dengan tombol ikon riwayat (counter-clockwise clock arrow icon sesuai Gambar 2):
    `<button type="button" class="chat-header-btn" id="btnToggleHistory" onclick="toggleChatHistoryDrawer()" title="Riwayat Percakapan Klinis">...</button>`.
  - Tambahkan elemen Drawer Riwayat (`#chatHistoryDrawer`) dan Backdrop (`#chatHistoryBackdrop`):
    - Header drawer: Judul "Riwayat Percakapan", tombol "+ Obrolan Baru" (`#btnNewChat`), dan tombol tutup "X".
    - Filter tab: `[Semua] [Pemeriksaan] [Konsultasi Umum]`.
    - Daftar sesi interaktif (`#historySessionList`) dengan penanda visual tanggal, badge tipe, dan preview ringkasan.
- [x] Tambahkan stylesheet di `app/static/css/style.css` untuk drawer samping, efek transisi meluncur, overlay gelap, serta item riwayat yang nyaman dibaca dan responsif di mobile.

### Task 4: Interaktivitas Client-Side (JavaScript) Pemuatan Sesi Tanpa Reload
- [x] Modifikasi `app/static/js/chatbot.js`:
  - Implementasi fungsi drawer: `toggleChatHistoryDrawer()`, `closeChatHistoryDrawer()`.
  - Fungsi fetch daftar riwayat: `loadChatHistorySessions(filter)`.
  - Fungsi pemuatan sesi mulus (*seamless without reload*): `selectChatSession(type, id)`.
    - Mengosongkan tampilan pesan lama.
    - Merender balon percakapan sesi terpilih.
    - Menyesuaikan banner konteks pemeriksaan (aktif jika sesi pemeriksaan, disembunyikan jika konsultasi umum).
    - Memperbarui URL di browser tanpa reload (`window.history.pushState`).
    - Menutup drawer otomatis setelah sesi dipilih.
  - Fungsi obrolan baru: `startNewChat()`.
    - Mereset state `resultId` dan `sessionId` menjadi null.
    - Mengembalikan tampilan chat ke pesan selamat datang bawaan.
    - Menghapus banner konteks medis dan mengembalikan URL ke `/chat/`.

### Task 5: Pengujian Menyeluruh & Verifikasi Proyek
- [x] Jalankan skrip pengujian alur percakapan:
  - Kirim pertanyaan umum tanpa deteksi -> verifikasi sesi tercipta di `chat_sessions` dengan judul otomatis.
  - Buka drawer -> verifikasi sesi umum dan sesi pemeriksaan muncul dengan filter yang tepat.
  - Pilih sesi pemeriksaan -> verifikasi pesan dan banner terpasang rapi tanpa reload.
  - Klik "+ Obrolan Baru" -> verifikasi state tereset bersih.
- [x] Jalankan `python tests/verify_project.py` untuk memastikan seluruh sintaks dan integritas proyek lolos tanpa error.
