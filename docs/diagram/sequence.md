# Sequence Diagram

## 1. Login

```mermaid
sequenceDiagram
    actor U as Pengguna
    participant B as Browser
    participant R as auth.login
    participant S as SupabaseService
    participant DB as Supabase (users)

    U->>B: Isi email & sandi
    B->>R: POST /auth/login
    R->>S: sign_in(email, password)
    S->>DB: select * from users where email ilike ?
    DB-->>S: baris user
    S->>S: check_password_hash()
    alt sandi salah / email tidak ada
        S-->>R: success=false
        R-->>B: login.html + flash error
    else role=doctor & status pending/rejected
        S-->>R: success=false, status
        R-->>B: login.html + flash status akun
    else valid
        S-->>R: success=true, user (tanpa hash)
        R->>R: simpan user_id, user_name, role, avatar_url ke session
        alt role = admin
            R-->>B: 302 /admin/dashboard
        else role = doctor
            R-->>B: 302 /detect/
        end
    end
```

## 2. Deteksi Citra

```mermaid
sequenceDiagram
    actor D as Dokter
    participant B as Browser (detect.html)
    participant R as detection.run_detection
    participant G as GeminiService
    participant DS as DetectionService
    participant DD as DentalDetector
    participant Y as Ultralytics YOLO
    participant GC as UltralyticsGradCAM
    participant FS as Filesystem
    participant S as SupabaseService
    participant T as Thread latar

    D->>B: Pilih citra, klik Jalankan Deteksi
    B->>B: setScanning(true) garis scan
    B->>R: POST /detect/run (image, gradcam, backbone)
    R->>FS: simpan uploads/<nama>
    R->>G: validate_dental_xray(path)
    G->>G: cek saturasi HSV
    G->>G: Gemini Vision → JSON
    G-->>R: is_dental_xray
    alt bukan radiograf
        R->>FS: hapus berkas
        R-->>B: 302 /detect/ + flash penolakan
    else radiograf
        R->>DS: get_detector("resnet50")
        R->>DS: run_detection(path, gradcam)
        DS->>DD: detect_with_gradcam(path)
        DD->>Y: predict(conf=0.25, iou=0.45)
        Y-->>DD: boxes, scores, class_id
        DD->>GC: generate per kelas
        GC-->>DD: heatmap
        DS->>DS: resolve_ground_truth_label()
        DS->>FS: save_results → results/<id>/*.jpg + info.json
        DS-->>R: {result_id, detections, classes_found, ...}
        R->>S: save_detection(record)
        R->>T: start(_bg_prefetch)
        R-->>B: 302 /detect/result/<id>
        T->>G: explain_detection(ctx)
        G-->>T: teks interpretasi
        T->>S: update_gemini_analysis(id, teks)
    end
```

## 3. Memuat Interpretasi Klinis (AJAX)

```mermaid
sequenceDiagram
    participant B as Browser (result.html)
    participant R as detection.api_explain
    participant S as SupabaseService
    participant FS as info.json
    participant G as GeminiService

    B->>R: GET /detect/api/explain/<id>
    R->>S: get_detection_by_id(id, user_id)
    alt rekam belum ada di DB
        R->>FS: baca info.json (fallback)
    end
    alt gemini_analysis sudah ada
        R-->>B: {success, html, cached: true}
    else belum ada
        R->>G: explain_detection(context)
        G-->>R: teks
        R->>S: update_gemini_analysis()
        R->>FS: tulis gemini_analysis ke info.json
        R-->>B: {success, html, cached: false}
    end
    B->>B: ganti skeleton dengan HTML interpretasi
```

## 4. Chat Konsultasi

```mermaid
sequenceDiagram
    actor D as Dokter
    participant J as chatbot.js
    participant R as chatbot.send_message
    participant S as SupabaseService
    participant G as GeminiService
    participant API as Gemini API

    D->>J: ketik pesan, Kirim
    J->>R: POST /chat/send {message, result_id | session_id, history}
    alt result_id
        R->>S: get_detection_by_id()
    else session_id
        R->>S: get_chat_session()
    end
    R->>G: chat(message, context, history)
    G->>G: _build_prompt() + build_time_context() WITA
    loop model utama lalu cadangan
        G->>API: send_message
        alt 429 / quota
            API-->>G: error, coba model berikutnya
        else ok
            API-->>G: response.text
        end
    end
    G-->>R: {response, success}
    alt pemeriksaan
        R->>S: update_chat_history()
    else sesi umum
        R->>S: update_chat_session_history()
    else baru
        R->>S: create_chat_session(sess_xxxx, judul)
    end
    R-->>J: {response, session_id/result_id, saved_history}
    J->>D: tampilkan bubble jawaban
```

## 5. Approval Dokter oleh Admin

```mermaid
sequenceDiagram
    actor A as Admin
    participant B as Browser (admin/dashboard.html)
    participant R as admin.approve_user
    participant S as SupabaseService
    participant DB as Supabase

    A->>B: buka /admin/dashboard?status=pending
    B->>R: GET dashboard
    R->>S: get_doctor_stats(), get_all_doctors(filter, q)
    S->>DB: select users where role != admin
    R-->>B: tabel dokter + tautan STR/SIP
    A->>B: klik Setujui
    B->>R: POST /admin/users/<id>/approve
    R->>S: approve_doctor(id)
    S->>DB: update users set status='approved'
    R-->>B: 302 dashboard + flash sukses
```

## 6. Unggah Ground Truth

```mermaid
sequenceDiagram
    participant B as Browser (result.html)
    participant R as detection.upload_ground_truth
    participant DSv as detection_service
    participant V as visualize.py
    participant FS as Filesystem

    B->>R: POST /detect/upload-ground-truth/<id> (file .txt)
    R->>DSv: save_new_ground_truth_label(nama, isi)
    DSv->>FS: assets/labels/<kelas>/<stem>.txt
    R->>R: parse_yolo_labels(isi, ukuran citra)
    R->>V: draw_ground_truth() keseluruhan & per kelas
    V->>FS: result_ground_truth*.jpg
    R->>V: rangkai ulang result_comparison_*.jpg 3 panel
    R->>FS: update info.json
    R-->>B: {success, ground_truth_count, ground_truth_url}
```
