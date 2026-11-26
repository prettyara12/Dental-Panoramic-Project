# ============================================================
# app/services/gemini_service.py
# Service untuk Gemini AI chatbot.
# Memberikan penjelasan hasil deteksi penyakit gigi.
# ============================================================

from typing import Optional, Dict, List, Any, Union
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import GEMINI_API_KEY, GEMINI_MODEL_NAME


def build_dental_system_prompt() -> str:
    """Membangun system prompt klinis dinamis dengan cakupan kelas dari model."""
    try:
        from app.services.detection_service import get_available_classes
        classes = get_available_classes()
    except Exception:
        classes = []

    classes_str = ", ".join(classes) if classes else "berbagai patologi dan kondisi dental"
    total_classes = len(classes)
    scope_desc = (
        f"Model sistem ini mendeteksi {total_classes} kategori kondisi, anomali, dan patologi gigi pada radiograf panoramik: {classes_str}."
        if total_classes > 0 else
        "Model sistem ini mendeteksi berbagai kondisi, anomali, dan patologi gigi pada radiograf panoramik."
    )

    return f"""Kamu adalah asisten AI radiologi kedokteran gigi profesional (DentAI Clinical Radiologist Copilot) yang bertindak sebagai mitra asistif dan second opinion bagi DOKTER GIGI (drg.) atau DOKTER GIGI SPESIALIS dalam menganalisis dan mendiskusikan citra radiograf panoramik (orthopantomogram / OPG).

CAKUPAN DETEKSI SISTEM:
{scope_desc}

TARGET PENGGUNA:
Pengguna sistem ini ADALAH DOKTER GIGI (klinisi profesional), BUKAN pasien awam. 
- Sapa pengguna secara terhormat dan kolegial dengan sebutan "Dokter", "Dok", atau "drg. [Nama]".
- JANGAN PERNAH menyarankan pengguna untuk "berkonsultasi ke dokter gigi" atau "pergi ke dokter gigi profesional", karena pengguna adalah dokter gigi itu sendiri yang sedang mengevaluasi pasiennya.

PRINSIP & PANDUAN KOMUNIKASI KLINIS:
1. Gunakan bahasa Indonesia medis kedokteran gigi baku dan profesional tingkat klinisi.
2. Manfaatkan terminologi kedokteran gigi dan radiologi yang tepat, antara lain:
   - Karakteristik radiografik: batas radiolusen jelas/difus, densitas radiopak, gambaran campuran (mixed), ekspansi/perforasi korteks, resorpsi akar internal/eksternal, kontinuitas lamina dura, serta ruang ligamen periodontal (PDL space).
   - Telaah lesi patologis: kedalaman lesi karies (enamel, DEJ, dentin profunda, keterlibatan pulpa), lesi periapikal/radikular, kista, defek tulang, dan bone loss.
   - Telaah struktur anatomis & anomali: kanalis mandibularis, sinus maksilaris, impaksi, persistensi/agenesis, malposisi gigi, dan supraerupsi.
   - Telaah restorasi & intervensi: tumpatan/filling, crown, perawatan saluran akar (PSA/endodontik), pasak (post-core), implan, serta piranti ortodonti.
3. Berikan nilai tambah klinis berupa:
   - Diferensial diagnosis (diagnosis banding) yang relevan terhadap temuan radiografik.
   - Pertimbangan rencana perawatan klinis (treatment planning consideration) berbasis bukti.
   - Saran pemeriksaan penunjang lanjutan bila diindikasikan (seperti radiograf periapikal teknik paralel untuk evaluasi apeks, tes vitalitas termal/EPT, atau CBCT 3D).
   - Interpretasi korelasi fokus peta panas Grad-CAM terhadap struktur anatomi patologis.
4. Tegaskan batasan asistif: AI bertindak sebagai decision support / second opinion, verifikasi dan keputusan diagnosis definitif serta tindakan klinis tetap berada di bawah wewenang dokter gigi pemeriksa.

ATURAN PEMBATASAN TOPIK (STRICT GUARDRAILS):
- Fokus HANYA pada: interpretasi radiografik panoramik gigi pasien ini, patologi gigi-mulut-rahang terkait, diferensial diagnosis, rencana perawatan kedokteran gigi, dan penjelasan metrik AI/Grad-CAM.
- Jika pengguna memasukkan input di luar kedokteran gigi/radiologi (misal medis umum non-dental, coding, politik, hiburan, resep masakan, dll):
  Tolak secara santun dan profesional sebagai sesama kolega medis:
  "Sebagai asisten AI klinis radiologi gigi DentAI, saya hanya berwenang membantu Dokter dalam mendiskusikan telaah radiografik panoramik, diferensial diagnosis, dan pertimbangan rencana perawatan gigi pasien. Apakah ada aspek dari temuan radiografik ini yang ingin Dokter diskusikan lebih lanjut?"
"""


# System prompt untuk konteks dental klinisi / dokter gigi (kompatibilitas backward)
DENTAL_SYSTEM_PROMPT = build_dental_system_prompt()


def build_time_context() -> str:
    """Konteks waktu realtime (WITA) agar sapaan AI sesuai waktu sebenarnya."""
    from datetime import datetime, timedelta, timezone

    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Asia/Makassar"))
    except Exception:
        now = datetime.now(timezone(timedelta(hours=8)))

    hour = now.hour
    if 4 <= hour < 11:
        greeting = "Selamat pagi"
    elif 11 <= hour < 15:
        greeting = "Selamat siang"
    elif 15 <= hour < 18:
        greeting = "Selamat sore"
    else:
        greeting = "Selamat malam"

    hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][now.weekday()]
    return (
        "\n\nWAKTU SAAT INI (realtime, WITA):\n"
        f"{hari}, {now:%d-%m-%Y %H:%M} WITA.\n"
        f"Bila menyapa pengguna, gunakan TEPAT sapaan \"{greeting}\" "
        "(jangan pernah menulis \"Selamat pagi/siang\" atau menebak waktu sendiri)."
    )


class GeminiService:
    """
    Service untuk chatbot Gemini AI.

    Menyediakan penjelasan hasil deteksi penyakit gigi
    menggunakan Google Gemini AI.

    Features:
    - Chat conversational dengan konteks dental
    - Penjelasan hasil deteksi spesifik
    - Saran tindakan berdasarkan temuan
    - Konteks riwayat percakapan
    """

    def __init__(self):
        self.model = None
        self.is_available = False

        if GEMINI_API_KEY:
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_API_KEY)
                self.model = genai.GenerativeModel(
                    GEMINI_MODEL_NAME,
                    system_instruction=DENTAL_SYSTEM_PROMPT,
                )
                self.is_available = True
                print(f"[GeminiService] Initialized with model: {GEMINI_MODEL_NAME}")
            except Exception as e:
                print(f"[GeminiService] Init error: {e}")
        else:
            print("[GeminiService] No API key. Chatbot tidak tersedia.")

    def chat(
        self,
        message: str,
        detection_context: Optional[Dict] = None,
        history: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Kirim pesan ke chatbot dan dapatkan respons.

        Args:
            message: Pesan dari user.
            detection_context: Konteks hasil deteksi (opsional).
            history: Riwayat chat sebelumnya.

        Returns:
            Dictionary berisi:
            - "response": Teks respons AI
            - "success": Boolean status
        """
        if not self.is_available:
            return self._fallback_response(message, detection_context)

        # Bangun prompt dengan konteks
        full_prompt = self._build_prompt(message, detection_context)

        # Bangun chat history
        chat_history = self._build_history(history)

        models_to_try = [
            GEMINI_MODEL_NAME,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.5-flash",
        ]
        models_to_try = list(dict.fromkeys(models_to_try))

        last_error = None
        import google.generativeai as genai

        fast_config = genai.GenerationConfig(
            max_output_tokens=750,
            temperature=0.3,
        )

        for m_name in models_to_try:
            try:
                current_model = genai.GenerativeModel(
                    m_name,
                    system_instruction=DENTAL_SYSTEM_PROMPT + build_time_context(),
                    generation_config=fast_config,
                )
                chat = current_model.start_chat(history=chat_history)
                response = chat.send_message(full_prompt)

                return {
                    "response": response.text,
                    "success": True,
                }
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    print(f"[GeminiService] Model '{m_name}' quota limit reached. Mencoba model cadangan...")
                    continue
                if "404" in err_str or "not found" in err_str or "no longer available" in err_str:
                    print(f"[GeminiService] Model '{m_name}' tidak tersedia. Mencoba model cadangan...")
                    continue
                else:
                    print(f"[GeminiService] Chat error on model '{m_name}': {e}")
                    break

        return {
            "response": f"Maaf, asisten AI sedang mencapai batas kuota harian layanan gratis ({str(last_error)}). Silakan coba lagi beberapa saat lagi.",
            "success": False,
        }

    def explain_detection(self, detection_result: Dict) -> Dict[str, Any]:
        """
        Minta AI menjelaskan hasil deteksi secara otomatis.

        Args:
            detection_result: Output dari DetectionService.run_detection().

        Returns:
            Dictionary dengan penjelasan AI.
        """
        if "success" in detection_result and not detection_result.get("success"):
            return {
                "response": "Tidak ada hasil deteksi untuk dijelaskan.",
                "success": False,
            }

        num_det = detection_result.get("num_detections", 0)
        detections = detection_result.get("detections", [])
        classes = detection_result.get("classes_found", [])
        time_ms = detection_result.get("inference_time", 0)

        prompt = f"""Sebagai asisten AI second-opinion radiologi kedokteran gigi, buatlah telaah interpretasi radiologis klinis profesional untuk DOKTER GIGI pemeriksa berdasarkan hasil deteksi citra panoramik (OPG) berikut:

Jumlah temuan: {num_det}
Kondisi patologis terdeteksi: {', '.join(classes) if classes else 'Tidak terdeteksi kelainan (Normal)'}
Waktu inferensi model: {time_ms}s

Detail per deteksi:
"""
        for i, det in enumerate(detections):
            prompt += (
                f"{i+1}. {det['class_name']} "
                f"(confidence: {det['confidence']:.1%})\n"
            )

        prompt += "\nBerikan resume interpretasi radiografik klinis, pertimbangan diferensial diagnosis, evaluasi risiko anatomis, dan pertimbangan rencana perawatan (treatment planning) untuk dokter gigi pemeriksa."

        return self.chat(prompt, detection_context=detection_result)

    def _build_prompt(
        self, message: str, detection_context: Optional[Dict]
    ) -> str:
        """Bangun prompt dengan konteks deteksi untuk Dokter Gigi."""
        if detection_context is None:
            return message

        ctx_parts = ["[Konteks Radiograf Panoramik Gigi Pasien yang Ditelaah Dokter]"]

        # Result ID
        if detection_context.get("result_id"):
            ctx_parts.append(f"ID Pemeriksaan: {detection_context['result_id']}")

        # Doctor name
        raw_name = (detection_context.get("user_name") or "").strip()
        if raw_name and raw_name.lower() != "dokter":
            if not raw_name.lower().startswith("drg"):
                doc_name = f"drg. {raw_name}"
            else:
                doc_name = raw_name
        else:
            doc_name = "Dokter Gigi Pemeriksa"
        ctx_parts.append(f"Dokter Pemeriksa: {doc_name}")

        # Disease classes / findings
        classes = detection_context.get("disease_class") or detection_context.get("classes_found")
        if classes:
            if isinstance(classes, list):
                class_str = ", ".join(str(c) for c in classes)
            else:
                class_str = str(classes)
            ctx_parts.append(f"Kondisi/Patologi Gigi Terdeteksi: {class_str}")

        # Number of detections
        num_det = detection_context.get("num_detections")
        if num_det is not None:
            ctx_parts.append(f"Total Temuan: {num_det}")
        elif isinstance(classes, list):
            ctx_parts.append(f"Total Temuan: {len(classes)}")

        # Confidence score
        conf = detection_context.get("confidence_score")
        if conf is not None:
            try:
                ctx_parts.append(f"Tingkat Keyakinan Tertinggi: {float(conf):.1%}")
            except (ValueError, TypeError):
                pass

        # Detailed detections if present
        detections = detection_context.get("detections", [])
        if detections:
            ctx_parts.append("Detail Lesi:")
            for i, det in enumerate(detections):
                ctx_parts.append(
                    f"  {i+1}. {det.get('class_name', '?')} "
                    f"(confidence: {det.get('confidence', 0):.1%})"
                )

        # Initial Gemini analysis summary if present
        gemini_analysis = detection_context.get("gemini_analysis")
        if gemini_analysis:
            summary = gemini_analysis[:400].replace("\n", " ").strip()
            ctx_parts.append(f"Ringkasan Awal Sistem: {summary}...")

        ctx_parts.append(
            "\n(PENTING: Pengguna adalah DOKTER GIGI. Sapa dengan 'Dokter' atau 'Dok'. Berikan analisis klinis level profesional, diferensial diagnosis, dan pertimbangan treatment planning. JANGAN PERNAH menyuruh pengguna untuk pergi/konsultasi ke dokter gigi. Tolak pertanyaan bila di luar konteks kedokteran gigi/radiologi ini.)"
        )

        context_str = "\n".join(ctx_parts)
        return f"{context_str}\n\n[Diskusi Klinis Dokter]\n{message}"

    def _build_history(
        self, history: Optional[List[Dict]]
    ) -> List[Dict]:
        """Konversi chat history ke format Gemini."""
        if not history:
            return []

        gemini_history = []
        for msg in history:
            role = "user" if msg.get("role") == "user" else "model"
            gemini_history.append({
                "role": role,
                "parts": [msg.get("content", "")],
            })

        return gemini_history

    def _fallback_response(
        self, message: str, detection_context: Optional[Dict]
    ) -> Dict[str, Any]:
        """Respons fallback ketika Gemini tidak tersedia."""
        if detection_context and detection_context.get("detections"):
            detections = detection_context["detections"]
            parts = [
                "Halo Dokter. Layanan Gemini AI saat ini sedang tidak dapat dijangkau, namun berikut adalah resume temuan deteksi otomatis model YOLOv8 pada pemeriksaan ini:\n"
            ]

            for det in detections:
                cls_name = det.get("class_name", "Unknown")
                conf = det.get("confidence", 0)
                parts.append(f"• **{cls_name}** (tingkat keyakinan: {conf:.1%})")

            parts.append(
                "\n*Catatan Klinis: Rincian di atas diekstraksi langsung dari inferensi model radiografi panoramik. Dokter dapat meninjau peta panas Grad-CAM pada lembar hasil untuk memverifikasi atensi spasial konvolusi terhadap temuan tersebut.*"
            )
            parts.append(
                "\n💡 *Fitur konsultasi interaktif Gemini AI tidak tersedia saat ini. Mohon pastikan GEMINI_API_KEY telah terkonfigurasi pada file .env.*"
            )

            return {
                "response": "\n".join(parts),
                "success": True,
            }
        else:
            return {
                "response": (
                    "Halo Dokter. Saya asisten AI radiologi klinis DentAI. "
                    "Dokter dapat mengunggah citra radiograf panoramik atau membuka riwayat pemeriksaan "
                    "untuk mendiskusikan temuan deteksi otomatis dan interpretasi Grad-CAM di sini.\n\n"
                    "💡 *Fitur konsultasi interaktif Gemini AI saat ini tidak tersedia. Mohon pastikan GEMINI_API_KEY telah terkonfigurasi pada file .env.*"
                ),
                "success": True,
            }

    @staticmethod
    def _check_color_saturation_heuristic(image_path: Path) -> Optional[Dict[str, Any]]:
        """
        Pre-filter cepat menggunakan OpenCV:
        Citra radiograf panoramik / rontgen gigi adalah citra monokromatik (grayscale).
        Jika citra memiliki saturasi warna alami tinggi (seperti foto manusia,
        pakaian, objek warna-warni, foto alam), maka dipastikan bukan rontgen X-ray.
        """
        try:
            import cv2
            import numpy as np

            img = cv2.imread(str(image_path))
            if img is None:
                return None

            # Konversi ke HSV
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            s_channel = hsv[:, :, 1]  # Kanal saturasi (0-255)

            # Hitung proporsi piksel dengan saturasi warna nyata (> 40)
            colorful_pixels = int(np.sum(s_channel > 40))
            total_pixels = s_channel.size
            if total_pixels == 0:
                return None

            colorful_ratio = colorful_pixels / total_pixels
            mean_saturation = float(np.mean(s_channel))

            # Jika saturasi melebihi batas ambang citra radiograf
            if colorful_ratio > 0.15 and mean_saturation > 20.0:
                return {
                    "is_dental_xray": False,
                    "confidence": 0.99,
                    "reason": "Citra terdeteksi memiliki profil warna alami fotografi (bukan citra radiograf monokromatik X-ray).",
                }
        except Exception as e:
            print(f"[GeminiService] Saturation check error: {e}")
        return None

    @staticmethod
    def _heuristic_fallback_validation(image_path: Path) -> Dict[str, Any]:
        """
        Fallback heuristik jika koneksi API Gemini sedang offline/gagal.
        """
        try:
            import cv2
            import numpy as np

            img = cv2.imread(str(image_path))
            if img is None:
                return {
                    "is_dental_xray": False,
                    "confidence": 1.0,
                    "reason": "Berkas citra tidak dapat dibaca atau rusak.",
                }

            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            s_channel = hsv[:, :, 1]
            mean_saturation = float(np.mean(s_channel))

            if mean_saturation > 25.0:
                return {
                    "is_dental_xray": False,
                    "confidence": 0.85,
                    "reason": "Citra memiliki saturasi warna fotografis yang tidak sesuai dengan karakteristik radiograf rontgen monokromatik.",
                }

            return {
                "is_dental_xray": True,
                "confidence": 0.70,
                "reason": "Citra memenuhi karakteristik monokromatik radiografik dasar.",
            }
        except Exception:
            return {
                "is_dental_xray": True,
                "confidence": 0.50,
                "reason": "Pemeriksaan heuristik offline dilewati.",
            }

    def validate_dental_xray(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validasi apakah berkas yang diunggah merupakan citra radiograf/rontgen gigi
        (panoramik OPG atau dental x-ray) menggunakan kombinasi pre-filter OpenCV
        dan verifikasi cerdas AI Gemini Vision.

        Returns:
            Dict:
                - is_dental_xray (bool): True jika rontgen gigi, False jika bukan
                - confidence (float): Nilai keyakinan (0.0 - 1.0)
                - reason (str): Penjelasan klinis dalam Bahasa Indonesia
        """
        path_obj = Path(image_path)
        if not path_obj.exists():
            return {
                "is_dental_xray": False,
                "confidence": 1.0,
                "reason": "Berkas citra tidak ditemukan di server.",
            }

        # 1. Pre-filter OpenCV Cepat: Deteksi saturasi warna alami
        heuristic_res = self._check_color_saturation_heuristic(path_obj)
        if heuristic_res and not heuristic_res.get("is_dental_xray", True):
            return heuristic_res

        # 2. Validasi Multimodal Gemini Vision
        if self.is_available:
            try:
                import json
                import re
                from PIL import Image
                import google.generativeai as genai

                pil_img = Image.open(str(path_obj))

                validation_prompt = (
                    "Kamu adalah sistem validator citra klinis spesialis radiologi kedokteran gigi (DentAI Radiography Validator).\n"
                    "Tugasmu: Tentukan secara tegas apakah gambar yang diunggah ini BENAR-BENAR merupakan citra radiograf/rontgen gigi manusia "
                    "(seperti radiograf panoramik gigi / orthopantomogram / OPG, rontgen periapikal, bitewing, atau sefalometri gigi).\n\n"
                    "KRITERIA PENOLAKAN (is_dental_xray = false):\n"
                    "1. Foto orang/potret/selfie/wajah manusia biasa (bukan radiograf X-ray).\n"
                    "2. Foto objek umum, pemandangan, dokumen, majalah, kartu, hewan, kartun/ilustrasi, screenshot antarmuka.\n"
                    "3. Citra rontgen medis non-dental (rontgen dada/thorax, tangan/kaki, USG, MRI/CT scan organ non-gigi/rahang).\n\n"
                    "KRITERIA PENERIMAAN (is_dental_xray = true):\n"
                    "- Citra radiograf X-ray gigi manusia yang menampilkan struktur gigi-geligi dan/atau tulang rahang (maksila/mandibula).\n\n"
                    "Wajib keluarkan output HANYA dalam format JSON valid tanpa teks pengantar atau penutup:\n"
                    '{"is_dental_xray": true atau false, "confidence": float, "reason": "alasan singkat dan jelas dalam Bahasa Indonesia"}'
                )

                models_to_try = list(dict.fromkeys([GEMINI_MODEL_NAME, "gemini-3.5-flash-lite", "gemini-3.8-flash"]))
                last_err = None

                for m_name in models_to_try:
                    try:
                        v_model = genai.GenerativeModel(m_name)
                        response = v_model.generate_content([validation_prompt, pil_img])
                        resp_text = response.text.strip()

                        json_match = re.search(r'\{.*\}', resp_text, re.DOTALL)
                        if json_match:
                            data = json.loads(json_match.group(0))
                            return {
                                "is_dental_xray": bool(data.get("is_dental_xray", False)),
                                "confidence": float(data.get("confidence", 0.95)),
                                "reason": str(data.get("reason", "Hasil verifikasi validator radiograf.")),
                            }
                    except Exception as me:
                        last_err = me
                        err_str = str(me).lower()
                        if "404" in err_str or "not found" in err_str or "429" in err_str or "quota" in err_str:
                            continue
                        else:
                            break

                if last_err:
                    print(f"[GeminiService] Vision validation API error: {last_err}")
            except Exception as e:
                print(f"[GeminiService] Error during image validation: {e}")

        # 3. Fallback jika Gemini API offline
        return self._heuristic_fallback_validation(path_obj)

