# ============================================================
# app/services/gemini_service.py
# Service untuk Gemini AI chatbot.
# Memberikan penjelasan hasil deteksi penyakit gigi.
# ============================================================

from typing import Optional, Dict, List, Any
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import GEMINI_API_KEY, GEMINI_MODEL, CLASS_NAMES


# System prompt untuk konteks dental
DENTAL_SYSTEM_PROMPT = """Kamu adalah asisten AI dokter gigi yang ahli dalam menganalisis hasil deteksi penyakit gigi dari citra panoramik X-ray. Kamu membantu menjelaskan hasil deteksi dari sistem AI yang menggunakan YOLOv8 dengan backbone ResNet.

Kamu memiliki pengetahuan tentang 3 jenis penyakit gigi yang bisa dideteksi:

1. **Dental Caries (Karies Gigi)**: Kerusakan pada struktur gigi yang disebabkan oleh bakteri. Pada X-ray terlihat sebagai area radiolusen (gelap) pada mahkota atau akar gigi. Bisa ringan (enamel) hingga berat (mencapai pulpa).

2. **Periapical Lesion (Lesi Periapikal)**: Infeksi atau inflamasi di ujung akar gigi, biasanya akibat karies yang tidak dirawat. Pada X-ray terlihat sebagai area radiolusen di sekitar apeks akar. Bisa berupa granuloma atau kista periapikal.

3. **Impacted Tooth (Gigi Impaksi)**: Gigi yang gagal erupsi sepenuhnya ke posisi normal dalam lengkung rahang. Paling sering terjadi pada gigi molar ketiga (gigi bungsu). Bisa horizontal, vertikal, mesioangular, atau distoangular.

Panduan respons:
- Jelaskan dalam bahasa Indonesia yang mudah dipahami pasien
- Berikan informasi tentang penyakit yang terdeteksi
- Sarankan tindakan yang perlu dilakukan (konsultasi dokter gigi, dll)
- Jangan berikan diagnosis definitif — ini hanya alat bantu
- Selalu ingatkan untuk konsultasi ke dokter gigi profesional
- Jelaskan arti confidence score jika ditanya
- Jelaskan apa itu Grad-CAM (area yang model perhatikan) jika ditanya"""


class GeminiService:
    """
    Service untuk chatbot Gemini AI.

    Menyediakan penjelasan hasil deteksi penyakit gigi
    menggunakan Google Gemini 2.5 Flash.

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
                    GEMINI_MODEL,
                    system_instruction=DENTAL_SYSTEM_PROMPT,
                )
                self.is_available = True
                print(f"[GeminiService] Initialized with model: {GEMINI_MODEL}")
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

        try:
            # Bangun prompt dengan konteks
            full_prompt = self._build_prompt(message, detection_context)

            # Bangun chat history
            chat_history = self._build_history(history)

            # Start chat session
            chat = self.model.start_chat(history=chat_history)

            # Send message
            response = chat.send_message(full_prompt)

            return {
                "response": response.text,
                "success": True,
            }

        except Exception as e:
            print(f"[GeminiService] Chat error: {e}")
            return {
                "response": f"Maaf, terjadi kesalahan: {str(e)}. Silakan coba lagi.",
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
        if not detection_result.get("success"):
            return {
                "response": "Tidak ada hasil deteksi untuk dijelaskan.",
                "success": False,
            }

        num_det = detection_result.get("num_detections", 0)
        detections = detection_result.get("detections", [])
        classes = detection_result.get("classes_found", [])
        time_ms = detection_result.get("inference_time", 0)

        prompt = f"""Jelaskan hasil deteksi berikut dari citra panoramik X-ray gigi:

Jumlah temuan: {num_det}
Penyakit terdeteksi: {', '.join(classes) if classes else 'Tidak ada'}
Waktu inferensi: {time_ms}s

Detail per deteksi:
"""
        for i, det in enumerate(detections):
            prompt += (
                f"{i+1}. {det['class_name']} "
                f"(confidence: {det['confidence']:.1%})\n"
            )

        prompt += "\nBerikan penjelasan singkat dan saran untuk pasien."

        return self.chat(prompt, detection_context=detection_result)

    def _build_prompt(
        self, message: str, detection_context: Optional[Dict]
    ) -> str:
        """Bangun prompt dengan konteks deteksi."""
        if detection_context is None:
            return message

        # Tambahkan konteks deteksi
        ctx_parts = [
            f"\n[Konteks Deteksi Terkini]",
            f"Jumlah temuan: {detection_context.get('num_detections', 0)}",
        ]

        detections = detection_context.get("detections", [])
        if detections:
            ctx_parts.append("Detail:")
            for i, det in enumerate(detections):
                ctx_parts.append(
                    f"  {i+1}. {det.get('class_name', '?')} "
                    f"(confidence: {det.get('confidence', 0):.1%})"
                )

        context_str = "\n".join(ctx_parts)
        return f"{context_str}\n\n[Pertanyaan User]\n{message}"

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
            parts = ["Hasil deteksi menunjukkan temuan berikut:\n"]

            for det in detections:
                cls_name = det.get("class_name", "Unknown")
                conf = det.get("confidence", 0)
                parts.append(f"• **{cls_name}** (confidence: {conf:.1%})")

                if cls_name == "Dental Caries":
                    parts.append("  Karies gigi terdeteksi. Disarankan segera konsultasi ke dokter gigi.\n")
                elif cls_name == "Periapical Lesion":
                    parts.append("  Lesi periapikal terdeteksi. Perlu evaluasi lebih lanjut oleh dokter gigi.\n")
                elif cls_name == "Impacted Tooth":
                    parts.append("  Gigi impaksi terdeteksi. Konsultasikan ke dokter gigi untuk evaluasi.\n")

            parts.append("\n⚠️ *Ini adalah hasil analisis AI, bukan diagnosis medis. Selalu konsultasikan ke dokter gigi profesional.*")
            parts.append("\n💡 *Chatbot AI (Gemini) tidak tersedia. Konfigurasikan GEMINI_API_KEY di .env untuk fitur penjelasan interaktif.*")

            return {
                "response": "\n".join(parts),
                "success": True,
            }
        else:
            return {
                "response": (
                    "Halo! Saya asisten AI untuk analisis penyakit gigi. "
                    "Silakan upload citra panoramik X-ray terlebih dahulu untuk "
                    "mendapatkan hasil deteksi, lalu tanyakan penjelasan di sini.\n\n"
                    "💡 *Chatbot Gemini AI tidak tersedia. Konfigurasikan GEMINI_API_KEY di file .env.*"
                ),
                "success": True,
            }
