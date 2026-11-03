# ============================================================
# app/routes/detection.py
# Routes deteksi: Upload, Detect, Results, History
# ============================================================

import os
import time
from pathlib import Path

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, jsonify, send_from_directory, session
)
from werkzeug.utils import secure_filename
from app.routes.auth import login_required
import json

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import (
    UPLOAD_FOLDER, ALLOWED_EXTENSIONS,
    AVAILABLE_BACKBONES, DEFAULT_BACKBONE, CHECKPOINTS_DIR,
    PROJECT_ROOT,
)

detection_bp = Blueprint("detection", __name__)

# Services (lazy loaded)
_detection_service = None
_supabase_service = None
_gemini_service = None

def _get_gemini_service():
    global _gemini_service
    if _gemini_service is None:
        from app.services.gemini_service import GeminiService
        _gemini_service = GeminiService()
    return _gemini_service


def _get_detection_service():
    global _detection_service
    if _detection_service is None:
        from app.services.detection_service import DetectionService
        _detection_service = DetectionService.get_instance()
    return _detection_service


def _get_supabase_service():
    global _supabase_service
    if _supabase_service is None:
        from app.services.supabase_service import SupabaseService
        _supabase_service = SupabaseService()
    return _supabase_service


def allowed_file(filename: str) -> bool:
    """Cek apakah file memiliki ekstensi yang diizinkan."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@detection_bp.route("/available-backbones", methods=["GET"])
def get_available_backbones():
    """
    Endpoint untuk mendapatkan daftar varian backbone yang tersedia.
    Mengembalikan status ketersediaan file checkpoint best_<nama>.pt,
    serta jumlah dan daftar kelas jika file ditemukan.
    """
    service = _get_detection_service()
    backbones_info = []

    for name in AVAILABLE_BACKBONES:
        ckpt_path = CHECKPOINTS_DIR / f"best_{name}.pt"
        exists = ckpt_path.exists()

        info = {
            "name": name,
            "available": exists,
            "filename": ckpt_path.name if exists else f"best_{name}.pt",
            "num_classes": 0,
            "classes": {},
        }

        if exists:
            if name in service.detectors:
                detector = service.detectors[name]
                model_names = detector.class_names
                info["num_classes"] = len(model_names)
                if isinstance(model_names, dict):
                    info["classes"] = {str(k): v for k, v in model_names.items()}
                else:
                    info["classes"] = {str(i): v for i, v in enumerate(model_names)}
            else:
                from app.services.class_catalog import CLASS_CATALOG_DATA
                info["num_classes"] = len(CLASS_CATALOG_DATA)
                info["classes"] = {str(i): k for i, k in enumerate(CLASS_CATALOG_DATA.keys())}
        backbones_info.append(info)

    return jsonify({
        "success": True,
        "default_backbone": DEFAULT_BACKBONE,
        "backbones": backbones_info,
    })


@detection_bp.route("/", methods=["GET"])
@login_required
def upload_page():
    """Halaman upload citra."""
    from app.services.detection_service import get_available_classes
    classes = get_available_classes()
    return render_template(
        "detect.html",
        all_classes=classes,
        total_classes=len(classes),
    )


@detection_bp.route("/run", methods=["POST"])
@login_required
def run_detection():
    """
    Endpoint untuk menjalankan deteksi.
    Menerima file upload via form atau AJAX beserta pilihan backbone.
    """
    # Validasi parameter backbone
    backbone = request.form.get("backbone", DEFAULT_BACKBONE).lower().strip()
    if backbone not in AVAILABLE_BACKBONES:
        error_msg = f"Varian backbone '{backbone}' tidak valid. Pilihan: {', '.join(AVAILABLE_BACKBONES)}"
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": error_msg, "detections": []}), 400
        flash(error_msg, "error")
        return redirect(url_for("detection.upload_page")), 400

    # Validasi file
    if "image" not in request.files:
        flash("Tidak ada file yang dipilih", "error")
        return redirect(url_for("detection.upload_page"))

    file = request.files["image"]
    if file.filename == "":
        flash("Tidak ada file yang dipilih", "error")
        return redirect(url_for("detection.upload_page"))

    if not allowed_file(file.filename):
        flash(
            f"Format file tidak didukung. Gunakan: {', '.join(ALLOWED_EXTENSIONS)}",
            "error",
        )
        return redirect(url_for("detection.upload_page"))

    # Simpan file
    filename = secure_filename(file.filename)
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    filepath = UPLOAD_FOLDER / filename
    file.save(str(filepath))

    # Validasi citra: Pastikan berkas benar-benar radiograf/rontgen gigi
    gemini = _get_gemini_service()
    val_result = gemini.validate_dental_xray(filepath)
    if not val_result.get("is_dental_xray", True):
        # Hapus berkas non-dental yang ditolak agar tidak mengotori storage
        try:
            filepath.unlink(missing_ok=True)
        except Exception:
            pass

        reason = val_result.get("reason", "Citra yang diunggah terdeteksi bukan radiograf gigi panoramik.")
        error_msg = f"Sistem Menolak Citra: Berkas yang diunggah bukan citra radiograf/rontgen gigi panoramik. ({reason})"

        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({
                "success": False,
                "is_dental_xray": False,
                "error": error_msg,
                "reason": reason,
                "detections": [],
            }), 400

        flash(error_msg, "error")
        return redirect(url_for("detection.upload_page"))

    # Pastikan model detector tersedia untuk backbone yang diminta
    service = _get_detection_service()
    try:
        service.get_detector(backbone)
    except FileNotFoundError as fnf_err:
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": str(fnf_err), "detections": []}), 400
        flash(str(fnf_err), "error")
        return redirect(url_for("detection.upload_page"))

    # Tangani berkas anotasi Ground Truth opsional jika diunggah pengguna
    label_path = None
    gt_file = request.files.get("ground_truth_label") or request.files.get("label")
    if gt_file and gt_file.filename:
        lbl_name = secure_filename(gt_file.filename)
        if lbl_name.lower().endswith(".txt"):
            temp_lbl_path = UPLOAD_FOLDER / f"gt_{filename}_{lbl_name}"
            gt_file.save(str(temp_lbl_path))
            label_path = temp_lbl_path

    # Jalankan deteksi
    with_gradcam = request.form.get("gradcam", "true").lower() == "true"
    result = service.run_detection(
        image_path=str(filepath),
        backbone=backbone,
        with_gradcam=with_gradcam,
        label_path=label_path,
    )


    # Simpan ke database
    if result["success"]:
        user_name = session.get("user_name", "")
        result["user_name"] = user_name

        # Ekstrak bounding box dan confidence scores secara aman
        boxes = []
        scores = []
        if len(result.get("detections", [])) > 0:
            for det in result["detections"]:
                if isinstance(det, dict):
                    bbox = det.get("bbox", {})
                    boxes.append([bbox.get("x1", 0), bbox.get("y1", 0), bbox.get("x2", 0), bbox.get("y2", 0)])
                    scores.append(float(det.get("confidence", 0.0)))
                elif isinstance(det, (list, tuple)):
                    boxes.append(list(det[:4]))
                    scores.append(float(det[4]))

        max_score = max(scores) if scores else 0.0

        db = _get_supabase_service()
        db.save_detection({
            "user_id": session.get("user_id"),
            "result_id": result["result_id"],
            "original_image": filename,
            "gradcam_image": f"{result['result_id']}_gradcam.jpg" if with_gradcam else "",
            "disease_class": json.dumps(result["classes_found"]),
            "bounding_box": json.dumps(boxes),
            "confidence_score": max_score,
            "gemini_analysis": "",
        })

        # Prefetch Gemini AI di background thread agar siap secepat mungkin tanpa memblokir redirect
        gemini_ctx = {
            "success": True,
            "result_id": result["result_id"],
            "user_name": user_name,
            "disease_class": result["classes_found"],
            "classes_found": result["classes_found"],
            "num_detections": len(boxes),
            "confidence_score": max_score,
            "detections": result.get("detections", []),
        }
        import threading
        def _bg_prefetch(rid, ctx, uid):
            try:
                g_svc = _get_gemini_service()
                exp = g_svc.explain_detection(ctx)
                if exp.get("success"):
                    _get_supabase_service().update_gemini_analysis(rid, exp.get("response", ""), user_id=uid)
            except Exception as bg_err:
                print(f"[AsyncGeminiPrefetch] Error: {bg_err}")

        threading.Thread(
            target=_bg_prefetch,
            args=(result["result_id"], gemini_ctx, session.get("user_id")),
            daemon=True,
        ).start()

    # Response
    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(result)
    else:
        if result["success"]:
            return redirect(
                url_for("detection.result_page", result_id=result["result_id"])
            )
        else:
            flash(f"Deteksi gagal: {result.get('error', 'Unknown error')}", "error")
            return redirect(url_for("detection.upload_page"))


@detection_bp.route("/api/explain/<result_id>", methods=["GET", "POST"])
@login_required
def api_explain(result_id: str):
    """
    Endpoint asinkron untuk mengambil atau menyintesis interpretasi klinis Gemini AI.
    Dipanggil via AJAX oleh halaman hasil tanpa memblokir pemuatan awal citra panoramik.
    """
    db = _get_supabase_service()
    record = db.get_detection_by_id(result_id, user_id=session.get("user_id"))

    results_dir = UPLOAD_FOLDER / "results" / result_id
    info_path = results_dir / "info.json"

    # Fallback ke info.json jika belum tersinkron di basis data
    if not record and info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                finfo = json.load(f)
            record = {
                "result_id": result_id,
                "original_image": finfo.get("original_image", ""),
                "disease_class": [c.get("name") for c in finfo.get("detected_classes", [])],
                "confidence_score": 0.9,
                "gemini_analysis": finfo.get("gemini_analysis", ""),
                "bounding_box": [],
            }
        except Exception:
            pass

    if not record:
        return jsonify({"success": False, "error": "Rekam pemeriksaan tidak ditemukan."}), 404

    existing = record.get("gemini_analysis")
    if existing and existing.strip():
        import markdown
        html = markdown.markdown(existing, extensions=["extra", "nl2br"])
        return jsonify({
            "success": True,
            "gemini_analysis": existing,
            "html": html,
            "cached": True,
        })

    # Jika belum ada di database, minta penjelasan ke Gemini AI
    gemini = _get_gemini_service()
    context = {
        "success": True,
        "result_id": result_id,
        "user_name": session.get("user_name", ""),
        "disease_class": record.get("disease_class", []),
        "classes_found": record.get("disease_class", []),
        "num_detections": len(record.get("bounding_box", [])) if isinstance(record.get("bounding_box"), list) else 0,
        "confidence_score": record.get("confidence_score", 0.0),
    }

    explanation = gemini.explain_detection(context)
    if explanation.get("success"):
        text = explanation.get("response", "")
        db.update_gemini_analysis(result_id, text, user_id=session.get("user_id"))
        if info_path.exists():
            try:
                with open(info_path, "r", encoding="utf-8") as f:
                    idata = json.load(f)
                idata["gemini_analysis"] = text
                with open(info_path, "w", encoding="utf-8") as f:
                    json.dump(idata, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
        import markdown
        html = markdown.markdown(text, extensions=["extra", "nl2br"])
        return jsonify({
            "success": True,
            "gemini_analysis": text,
            "html": html,
            "cached": False,
        })
    else:
        err_msg = explanation.get("response") or explanation.get("error") or "Layanan Gemini AI sedang tidak tersedia."
        return jsonify({
            "success": False,
            "error": err_msg,
        }), 500


@detection_bp.route("/result/<result_id>")
@login_required
def result_page(result_id: str):
    """Halaman hasil deteksi."""
    db = _get_supabase_service()
    record = db.get_detection_by_id(result_id, user_id=session.get("user_id"))

    # Baca metadata info kelas dan ground truth jika tersedia
    detected_classes_info = []
    has_ground_truth = False
    ground_truth_count = 0
    results_dir = UPLOAD_FOLDER / "results" / result_id
    info_path = results_dir / "info.json"

    # Fallback jika record tidak ada di database namun file hasil lokal tersedia
    if not record and info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                fallback_info = json.load(f)
            record = {
                "result_id": result_id,
                "original_image": fallback_info.get("original_image", ""),
                "disease_class": [c.get("name") for c in fallback_info.get("detected_classes", [])],
                "confidence_score": 0.9,
                "gemini_analysis": "",
                "created_at": "Baru saja",
            }
        except Exception:
            pass

    if not record:
        flash("Hasil deteksi tidak ditemukan.", "error")
        return redirect(url_for("detection.history_page"))

    ground_truth_classes_info = []
    if info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info_data = json.load(f)
                detected_classes_info = info_data.get("detected_classes", [])
                has_ground_truth = bool(info_data.get("has_ground_truth", False))
                ground_truth_count = int(info_data.get("ground_truth_count", 0))
                ground_truth_classes_info = info_data.get("ground_truth_classes", [])
        except Exception:
            pass

    # Verifikasi langsung keberadaan berkas fisik result_ground_truth.jpg
    if (results_dir / "result_ground_truth.jpg").exists():
        has_ground_truth = True

    # Fallback jika record lama belum memiliki ground_truth_classes di info.json
    if has_ground_truth and not ground_truth_classes_info:
        try:
            service = _get_detection_service()
            detector = service.get_detector(DEFAULT_BACKBONE)
            found_gt_ids = []
            for p in results_dir.glob("result_ground_truth_class_*.jpg"):
                parts = p.stem.split("result_ground_truth_class_")
                if len(parts) == 2 and parts[1].isdigit():
                    found_gt_ids.append(int(parts[1]))
            if found_gt_ids:
                for cls_id in sorted(set(found_gt_ids)):
                    cname = detector.class_names.get(cls_id, f"Kelas {cls_id}") if isinstance(detector.class_names, dict) else str(cls_id)
                    ground_truth_classes_info.append({"id": cls_id, "name": cname, "count": 1})
            elif record.get("original_image"):
                from app.services.detection_service import resolve_ground_truth_label
                from gradcam.inference import parse_yolo_labels
                from collections import Counter
                lbl_path = resolve_ground_truth_label(record["original_image"])
                if lbl_path:
                    parsed_boxes = parse_yolo_labels(lbl_path, (640, 640))
                    gt_counts = Counter(int(b["class_id"]) for b in parsed_boxes)
                    for cls_id in sorted(gt_counts.keys()):
                        cname = detector.class_names.get(cls_id, f"Kelas {cls_id}") if isinstance(detector.class_names, dict) else str(cls_id)
                        ground_truth_classes_info.append({"id": cls_id, "name": cname, "count": gt_counts[cls_id]})
        except Exception:
            pass

    # Fallback jika record lama belum memiliki info.json
    if not detected_classes_info and record.get("disease_class"):
        classes_raw = record["disease_class"]
        if isinstance(classes_raw, str):
            try:
                classes_raw = json.loads(classes_raw)
            except Exception:
                classes_raw = [classes_raw]
        if isinstance(classes_raw, list):
            for idx, cname in enumerate(classes_raw):
                detected_classes_info.append({
                    "id": idx,
                    "name": str(cname),
                    "count": 1,
                })

    # Pastikan record['disease_class'] selalu list, bukan string atau JSON string
    if record and "disease_class" in record:
        if isinstance(record["disease_class"], str):
            try:
                record["disease_class"] = json.loads(record["disease_class"])
            except Exception:
                record["disease_class"] = [record["disease_class"]]
        elif not isinstance(record["disease_class"], list):
            record["disease_class"] = [record["disease_class"]] if record["disease_class"] else []

    return render_template(
        "result.html",
        result_id=result_id,
        record=record,
        detected_classes_info=detected_classes_info,
        ground_truth_classes_info=ground_truth_classes_info,
        has_ground_truth=has_ground_truth,
        ground_truth_count=ground_truth_count,
    )


@detection_bp.route("/upload-ground-truth/<result_id>", methods=["POST"])
@login_required
def upload_ground_truth(result_id: str):
    """
    Endpoint untuk dokter mengunggah berkas label anotasi Ground Truth (.txt YOLO)
    secara langsung dari tab Empty State di halaman hasil.
    Menyimpan label ke assets/labels/, me-render visualisasi Ground Truth,
    dan mengembalikan status berhasil via JSON.
    """
    db = _get_supabase_service()
    record = db.get_detection_by_id(result_id, user_id=session.get("user_id"))

    results_dir = UPLOAD_FOLDER / "results" / result_id
    info_path = results_dir / "info.json"

    # Fallback ke info.json lokal jika rekam database belum tersinkron
    if not record and info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                finfo = json.load(f)
            record = {
                "result_id": result_id,
                "original_image": finfo.get("original_image", ""),
            }
        except Exception:
            pass

    if not record:
        return jsonify({"success": False, "error": "Rekam deteksi tidak ditemukan."}), 404

    gt_file = request.files.get("ground_truth_label") or request.files.get("label") or request.files.get("file")
    if not gt_file or not gt_file.filename:
        return jsonify({"success": False, "error": "Berkas label .txt tidak ditemukan dalam permintaan."}), 400

    filename = gt_file.filename
    if not filename.lower().endswith(".txt"):
        return jsonify({"success": False, "error": "Format berkas harus berupa file teks berformat .txt (YOLO label)."}), 400

    try:
        content = gt_file.read().decode("utf-8")
    except Exception as e:
        return jsonify({"success": False, "error": f"Gagal membaca isi berkas label: {str(e)}"}), 400

    original_image_name = record.get("original_image", "")
    if not original_image_name and info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                original_image_name = json.load(f).get("original_image", "")
        except Exception:
            pass

    if not original_image_name:
        return jsonify({"success": False, "error": "Citra asli tidak tercatat dalam rekam medis."}), 400

    # 1. Simpan secara permanen ke assets/labels
    from app.services.detection_service import save_new_ground_truth_label
    save_new_ground_truth_label(original_image_name, content)

    # 2. Muat citra asli
    import cv2
    img_path = UPLOAD_FOLDER / original_image_name
    if not img_path.exists():
        # Fallback cari di assets/images
        cand = list((PROJECT_ROOT / "assets" / "images").rglob(original_image_name))
        if cand:
            img_path = cand[0]
        else:
            return jsonify({"success": False, "error": "Berkas citra asli tidak ditemukan pada storage."}), 404

    orig_img_bgr = cv2.imread(str(img_path))
    if orig_img_bgr is None:
        return jsonify({"success": False, "error": "Gagal membaca citra rontgen asli."}), 500
    orig_img = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)

    # 3. Parse label
    from gradcam.inference import parse_yolo_labels
    gt_boxes = parse_yolo_labels(content, orig_img.shape[:2])
    if not gt_boxes:
        return jsonify({
            "success": False,
            "error": "Berkas .txt tidak memuat anotasi YOLO yang valid (pastikan format: 'class_id x y w h' atau poligon)."
        }), 400

    # 4. Render visualisasi Ground Truth
    from gradcam.visualize import draw_ground_truth, save_visualization
    service = _get_detection_service()
    detector = service.get_detector(DEFAULT_BACKBONE)

    results_dir = UPLOAD_FOLDER / "results" / result_id
    results_dir.mkdir(parents=True, exist_ok=True)

    gt_all_img = draw_ground_truth(orig_img, gt_boxes, class_names=detector.class_names)
    save_visualization(gt_all_img, results_dir / "result_ground_truth.jpg")

    # Render per-kelas
    unique_gt_classes = set(int(b["class_id"]) for b in gt_boxes)
    for cls_id in unique_gt_classes:
        gt_cls_img = draw_ground_truth(orig_img, gt_boxes, class_names=detector.class_names, target_class=cls_id)
        save_visualization(gt_cls_img, results_dir / f"result_ground_truth_class_{cls_id}.jpg")

    # 5. Muat info.json untuk identifikasi kelas terdeteksi
    info_path = results_dir / "info.json"
    info_data = {}
    if info_path.exists():
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info_data = json.load(f)
        except Exception:
            pass

    # 6. Perbarui grid matriks komparasi menjadi 3-panel [Original | Ground Truth | Deteksi & Grad-CAM]
    import numpy as np
    import shutil
    W = orig_img.shape[1]
    for comp_path in list(results_dir.glob("result_comparison_*.jpg")):
        comp_bgr = cv2.imread(str(comp_path))
        if comp_bgr is None:
            continue
        comp_rgb = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)

        target_cls = None
        stem_parts = comp_path.stem.split("result_comparison_")
        if len(stem_parts) == 2:
            identifier = stem_parts[1]
            if identifier.isdigit():
                idx = int(identifier)
                det_classes = info_data.get("detected_classes", [])
                if idx < len(det_classes):
                    target_cls = det_classes[idx].get("id")
            else:
                for det_c in info_data.get("detected_classes", []):
                    cname_clean = str(det_c.get("name", "")).lower().replace(" ", "_")
                    if cname_clean == identifier:
                        target_cls = det_c.get("id")
                        break

        gt_panel = draw_ground_truth(
            orig_img,
            gt_boxes,
            class_names=detector.class_names,
            target_class=target_cls,
            include_banner=False,
            label_prefix="Ground Truth",
        )

        if comp_rgb.shape[1] == 2 * W:
            left_orig = comp_rgb[:, :W]
            right_det = comp_rgb[:, W:]
            new_comp = np.concatenate([left_orig, gt_panel, right_det], axis=1)
            save_visualization(new_comp, comp_path)
        elif comp_rgb.shape[1] == 3 * W:
            left_orig = comp_rgb[:, :W]
            right_det = comp_rgb[:, 2 * W:]
            new_comp = np.concatenate([left_orig, gt_panel, right_det], axis=1)
            save_visualization(new_comp, comp_path)

    # Sinkronisasi fallback result_comparison.jpg
    main_comp_path = results_dir / "result_comparison.jpg"
    comp_0_path = results_dir / "result_comparison_0.jpg"
    if comp_0_path.exists():
        shutil.copyfile(str(comp_0_path), str(main_comp_path))
    elif main_comp_path.exists():
        comp_bgr = cv2.imread(str(main_comp_path))
        if comp_bgr is not None:
            comp_rgb = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)
            gt_panel = draw_ground_truth(
                orig_img,
                gt_boxes,
                class_names=detector.class_names,
                target_class=None,
                include_banner=False,
                label_prefix="Ground Truth",
            )
            if comp_rgb.shape[1] == 2 * W:
                left_orig = comp_rgb[:, :W]
                right_det = comp_rgb[:, W:]
                new_comp = np.concatenate([left_orig, gt_panel, right_det], axis=1)
                save_visualization(new_comp, main_comp_path)

    # 7. Update info.json
    info_data["has_ground_truth"] = True
    info_data["ground_truth_count"] = len(gt_boxes)
    from collections import Counter
    gt_counts = Counter(int(b["class_id"]) for b in gt_boxes)
    unique_classes_info = []
    for cls_id in sorted(list(unique_gt_classes)):
        cname = detector.class_names.get(cls_id, f"Kelas {cls_id}") if isinstance(detector.class_names, dict) else str(cls_id)
        unique_classes_info.append({"id": cls_id, "name": cname, "count": gt_counts[cls_id]})
    info_data["ground_truth_classes"] = unique_classes_info

    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info_data, f, indent=2, ensure_ascii=False)

    return jsonify({
        "success": True,
        "message": "Anotasi Ground Truth berhasil disimpan ke repositori dan diterapkan!",
        "ground_truth_count": len(gt_boxes),
        "ground_truth_classes": unique_classes_info,
        "ground_truth_url": url_for("detection.serve_result_file", filename=f"{result_id}/result_ground_truth.jpg") + f"?t={int(time.time())}",
    })


@detection_bp.route("/history")
@login_required
def history_page():
    """Halaman riwayat deteksi."""
    db = _get_supabase_service()
    history = db.get_history(user_id=session.get("user_id"), limit=50)

    return render_template("history.html", history=history)


@detection_bp.route("/history/delete/<result_id>", methods=["POST"])
@login_required
def delete_detection(result_id: str):
    """Hapus record deteksi."""
    db = _get_supabase_service()
    db.delete_detection(result_id, user_id=session.get("user_id"))
    flash("Record berhasil dihapus", "success")
    return redirect(url_for("detection.history_page"))


@detection_bp.route("/results/<path:filename>")
def serve_result_file(filename: str):
    """Serve file hasil deteksi (gambar visualisasi)."""
    results_dir = UPLOAD_FOLDER / "results"
    target_path = results_dir / filename

    if not target_path.exists():
        # Fallback alias antara result_detection.jpg (singular) dan result_detections.jpg (plural)
        if filename.endswith("result_detection.jpg"):
            alt_filename = filename[:-20] + "result_detections.jpg"
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif filename.endswith("result_detections.jpg"):
            alt_filename = filename[:-21] + "result_detection.jpg"
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif "result_detections_class_" in filename and filename.endswith(".jpg"):
            alt_filename = filename[:filename.rfind("result_detections_class_")] + "result_detections.jpg"
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif filename.endswith("result_gradcam_overlay.jpg"):
            alt_filename = filename.replace("result_gradcam_overlay.jpg", "result_gradcam.jpg")
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif "result_gradcam_overlay_class_" in filename and filename.endswith(".jpg"):
            alt_filename = filename[:filename.rfind("result_gradcam_overlay_class_")] + "result_gradcam_overlay.jpg"
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif "result_gradcam_heatmap_class_" in filename and filename.endswith(".jpg"):
            alt_filename = filename[:filename.rfind("result_gradcam_heatmap_class_")] + "result_gradcam_heatmap.jpg"
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif filename.endswith("result_gradcam.jpg"):
            alt_filename = filename.replace("result_gradcam.jpg", "result_gradcam_overlay.jpg")
            if (results_dir / alt_filename).exists():
                return send_from_directory(str(results_dir), alt_filename)
        elif "result_comparison_" in filename and filename.endswith(".jpg"):
            base_comp = filename[:filename.rfind("result_comparison_")] + "result_comparison.jpg"
            if (results_dir / base_comp).exists():
                return send_from_directory(str(results_dir), base_comp)

    return send_from_directory(str(results_dir), filename)
