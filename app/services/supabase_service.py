# ============================================================
# app/services/supabase_service.py
# Service untuk operasi database Supabase.
# Menyimpan dan mengambil riwayat deteksi serta autentikasi pengguna.
# ============================================================

import json
from datetime import datetime
from typing import Optional, Dict, List, Any
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import SUPABASE_URL, SUPABASE_KEY


class SupabaseService:
    """
    Service untuk interaksi dengan database Supabase.

    Tabel yang digunakan:
    - users: Data pengguna
    - history: Riwayat deteksi
    """

    def __init__(self):
        self.client = None
        self.is_connected = False

        if SUPABASE_URL and SUPABASE_KEY:
            try:
                from supabase import create_client
                self.client = create_client(SUPABASE_URL, SUPABASE_KEY)
                self.is_connected = True
                print("[SupabaseService] Connected to Supabase")
            except Exception as e:
                print(f"[SupabaseService] Connection failed: {e}")
        else:
            print("[SupabaseService] No credentials. Local storage fallback not fully supported for new schema.")

    # ===== Auth Methods =====

    def sign_up(
        self,
        fullname: str,
        email: str,
        password: str,
        str_number: Optional[str] = None,
        clinic_institution: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Daftar dokter baru (default role: doctor, status: pending approval)."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        
        try:
            email_clean = email.strip().lower()
            # Cek apakah email sudah terdaftar
            existing = self.client.table("users").select("id").ilike("email", email_clean).execute()
            if existing.data:
                return {"success": False, "message": "Email sudah terdaftar. Silakan gunakan email lain atau login."}
            
            hashed_pw = generate_password_hash(password)
            user_data = {
                "fullname": fullname.strip(),
                "email": email_clean,
                "password": hashed_pw,
                "role": "doctor",
                "status": "pending",
                "str_number": str_number.strip() if str_number else None,
                "clinic_institution": clinic_institution.strip() if clinic_institution else None,
            }
            res = self.client.table("users").insert(user_data).execute()
            if res.data:
                return {"success": True, "user": res.data[0]}
            return {"success": False, "message": "Gagal membuat akun dokter."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def sign_in(self, email: str, password: str) -> Dict[str, Any]:
        """Login user (dokter atau admin)."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        
        try:
            email_clean = email.strip()
            res = self.client.table("users").select("*").ilike("email", email_clean).limit(1).execute()
            if not res.data:
                return {"success": False, "message": "Email atau password salah."}
            
            user = res.data[0]
            if not check_password_hash(user["password"], password):
                return {"success": False, "message": "Email atau password salah."}

            user_status = (user.get("status") or "approved").lower()
            user_role = (user.get("role") or "doctor").lower()

            # Verifikasi status approval untuk dokter
            if user_role != "admin":
                if user_status == "pending":
                    return {
                        "success": False,
                        "status": "pending",
                        "message": "Akun Anda sedang menunggu persetujuan (approval) oleh Administrator sebelum dapat digunakan.",
                    }
                elif user_status in ("rejected", "suspended"):
                    return {
                        "success": False,
                        "status": "rejected",
                        "message": "Akun Anda telah dinonaktifkan atau ditolak oleh Administrator. Silakan hubungi admin.",
                    }

            # Jangan return password hash
            user.pop("password", None)
            return {"success": True, "user": user}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        if not self.is_connected:
            return None
        try:
            res = self.client.table("users").select("id, fullname, email, avatar_url, str_number, created_at, updated_at").eq("id", user_id).limit(1).execute()
            if res.data:
                return res.data[0]
            return None
        except Exception:
            return None

    # ===== Lupa Kata Sandi =====

    def get_user_for_password_reset(self, email: str = None, user_id: str = None) -> Optional[Dict]:
        """Ambil data akun (termasuk hash sandi) untuk proses reset kata sandi via email."""
        if not self.is_connected or not (email or user_id):
            return None
        try:
            query = self.client.table("users").select("id, fullname, email, password, role, status")
            if user_id:
                query = query.eq("id", user_id)
            else:
                query = query.ilike("email", email.strip().lower())
            res = query.limit(1).execute()
            return res.data[0] if res.data else None
        except Exception as e:
            print(f"[SupabaseService] get_user_for_password_reset error: {e}")
            return None

    def update_profile(self, user_id: str, fullname: str, avatar_url: Optional[str] = None) -> Dict[str, Any]:
        """Perbarui data profil pengguna (nama lengkap dan/atau foto profil)."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            update_data = {
                "fullname": fullname.strip(),
                "updated_at": datetime.now().isoformat(),
            }
            if avatar_url is not None:
                update_data["avatar_url"] = avatar_url

            res = self.client.table("users").update(update_data).eq("id", user_id).execute()
            if res.data:
                user = res.data[0]
                user.pop("password", None)
                return {"success": True, "user": user}
            return {"success": False, "message": "Gagal memperbarui profil pengguna."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def update_password(self, user_id: str, current_password: str, new_password: str) -> Dict[str, Any]:
        """Perbarui password pengguna setelah verifikasi password saat ini."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            res = self.client.table("users").select("id, password").eq("id", user_id).limit(1).execute()
            if not res.data:
                return {"success": False, "message": "Pengguna tidak ditemukan."}

            user = res.data[0]
            if not check_password_hash(user["password"], current_password):
                return {"success": False, "message": "Password saat ini tidak sesuai."}

            new_hashed = generate_password_hash(new_password)
            upd = self.client.table("users").update({
                "password": new_hashed,
                "updated_at": datetime.now().isoformat(),
            }).eq("id", user_id).execute()

            if upd.data:
                return {"success": True, "message": "Password berhasil diperbarui."}
            return {"success": False, "message": "Gagal menyimpan password baru."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Ambil statistik aktivitas pemeriksaan klinis pengguna."""
        if not self.is_connected:
            return {"total_examinations": 0}
        try:
            res = self.client.table("history").select("id", count="exact").eq("user_id", user_id).execute()
            count = res.count if hasattr(res, "count") and res.count is not None else len(res.data or [])
            return {"total_examinations": count}
        except Exception:
            return {"total_examinations": 0}


    # ===== Admin Doctor Management Methods =====

    def get_all_doctors(
        self,
        status_filter: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Mengambil seluruh data akun dokter (non-admin) dengan filter status & pencarian."""
        if not self.is_connected:
            return []
        try:
            query = self.client.table("users").select(
                "id, fullname, email, role, status, str_number, clinic_institution, created_at, updated_at, avatar_url"
            ).neq("role", "admin").order("created_at", desc=True)

            if status_filter and status_filter.lower() != "all":
                query = query.eq("status", status_filter.lower().strip())

            res = query.execute()
            data = res.data or []

            # In-memory search filter jika query pencarian diisi
            if search_query and search_query.strip():
                sq = search_query.strip().lower()
                data = [
                    u for u in data
                    if sq in (u.get("fullname") or "").lower()
                    or sq in (u.get("email") or "").lower()
                    or sq in (u.get("str_number") or "").lower()
                    or sq in (u.get("clinic_institution") or "").lower()
                ]

            return data
        except Exception as e:
            print(f"[SupabaseService] get_all_doctors error: {e}")
            return []

    def get_doctor_stats(self) -> Dict[str, int]:
        """Ambil rekap kuantitatif status dokter untuk kartu statistik admin."""
        stats = {"total": 0, "pending": 0, "approved": 0, "rejected": 0}
        if not self.is_connected:
            return stats
        try:
            res = self.client.table("users").select("status").neq("role", "admin").execute()
            rows = res.data or []
            stats["total"] = len(rows)
            for r in rows:
                st = (r.get("status") or "approved").lower()
                if st in stats:
                    stats[st] += 1
                elif st == "suspended":
                    stats["rejected"] += 1
            return stats
        except Exception as e:
            print(f"[SupabaseService] get_doctor_stats error: {e}")
            return stats

    def approve_doctor(self, user_id: str) -> Dict[str, Any]:
        """Setujui akun dokter agar aktif dan bisa login."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            upd = self.client.table("users").update({
                "status": "approved",
                "updated_at": datetime.now().isoformat(),
            }).eq("id", user_id).execute()
            if upd.data:
                return {"success": True, "message": "Akun dokter berhasil disetujui (Approved)."}
            return {"success": False, "message": "Gagal menyetujui akun dokter."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def reject_doctor(self, user_id: str) -> Dict[str, Any]:
        """Tolak atau nonaktifkan akun dokter."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            upd = self.client.table("users").update({
                "status": "rejected",
                "updated_at": datetime.now().isoformat(),
            }).eq("id", user_id).execute()
            if upd.data:
                return {"success": True, "message": "Akun dokter berhasil ditolak / dinonaktifkan."}
            return {"success": False, "message": "Gagal menonaktifkan akun dokter."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def reset_doctor_password(self, user_id: str, new_password: str) -> Dict[str, Any]:
        """Reset password akun dokter oleh Admin."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            new_hashed = generate_password_hash(new_password)
            upd = self.client.table("users").update({
                "password": new_hashed,
                "updated_at": datetime.now().isoformat(),
            }).eq("id", user_id).execute()
            if upd.data:
                return {"success": True, "message": "Password dokter berhasil direset."}
            return {"success": False, "message": "Gagal memperbarui password dokter."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def delete_doctor(self, user_id: str) -> Dict[str, Any]:
        """Hapus akun dokter secara permanen dari sistem."""
        if not self.is_connected:
            return {"success": False, "message": "Database tidak terhubung."}
        try:
            # Hapus juga riwayat jika ada
            try:
                self.client.table("history").delete().eq("user_id", user_id).execute()
            except Exception:
                pass

            res = self.client.table("users").delete().eq("id", user_id).execute()
            return {"success": True, "message": "Akun dokter berhasil dihapus permanen."}
        except Exception as e:
            return {"success": False, "message": str(e)}


    # ===== History Methods =====

    def save_detection(self, data: Dict[str, Any]) -> bool:
        """
        Simpan hasil deteksi ke tabel history.
        """
        record = {
            "user_id": data.get("user_id"),
            "result_id": data.get("result_id", ""),
            "original_image": data.get("original_image", ""),
            "gradcam_image": data.get("gradcam_image", ""),
            "disease_class": data.get("disease_class", ""),
            "bounding_box": data.get("bounding_box", ""),
            "confidence_score": data.get("confidence_score", 0.0),
            "gemini_analysis": data.get("gemini_analysis", ""),
            "created_at": datetime.now().isoformat(),
        }

        if self.is_connected:
            try:
                self.client.table("history").insert(record).execute()
                return True
            except Exception as e:
                print(f"[SupabaseService] Insert error: {e}")
                return False
        return False

    def get_history(self, user_id: str, limit: int = 50) -> List[Dict]:
        """Ambil riwayat deteksi berdasarkan user_id."""
        if self.is_connected:
            try:
                response = (
                    self.client.table("history")
                    .select("*")
                    .eq("user_id", user_id)
                    .order("created_at", desc=True)
                    .limit(limit)
                    .execute()
                )
                records = response.data
                for r in records:
                    if r.get("disease_class"):
                        try:
                            r["disease_class"] = json.loads(r["disease_class"])
                        except:
                            pass
                    if r.get("bounding_box"):
                        try:
                            r["bounding_box"] = json.loads(r["bounding_box"])
                        except:
                            pass
                    if r.get("chat_history"):
                        try:
                            r["chat_history"] = json.loads(r["chat_history"])
                        except:
                            r["chat_history"] = []
                    else:
                        r["chat_history"] = []
                return records
            except Exception as e:
                print(f"[SupabaseService] Query error: {e}")
                return []
        return []

    def get_detection_by_id(self, result_id: str, user_id: str = None) -> Optional[Dict]:
        """Ambil satu record deteksi berdasarkan result_id."""
        if self.is_connected:
            try:
                query = self.client.table("history").select("*").eq("result_id", result_id)
                if user_id:
                    query = query.eq("user_id", user_id)
                
                response = query.limit(1).execute()
                if response.data:
                    record = response.data[0]
                    if record.get("disease_class"):
                        try:
                            record["disease_class"] = json.loads(record["disease_class"])
                        except:
                            pass
                    if record.get("bounding_box"):
                        try:
                            record["bounding_box"] = json.loads(record["bounding_box"])
                        except:
                            pass
                    if record.get("chat_history"):
                        try:
                            record["chat_history"] = json.loads(record["chat_history"])
                        except:
                            record["chat_history"] = []
                    else:
                        record["chat_history"] = []
                    return record
                return None
            except Exception as e:
                print(f"[SupabaseService] Query error: {e}")
                return None
        return None

    def update_chat_history(self, result_id: str, chat_history: List[Dict], user_id: Optional[str] = None) -> bool:
        """
        Simpan atau perbarui riwayat chat untuk rekam deteksi tertentu.
        chat_history disimpan dalam bentuk JSON string.
        """
        if self.is_connected:
            try:
                payload = {
                    "chat_history": json.dumps(chat_history) if chat_history else None
                }
                query = self.client.table("history").update(payload).eq("result_id", result_id)
                if user_id:
                    query = query.eq("user_id", user_id)
                query.execute()
                return True
            except Exception as e:
                print(f"[SupabaseService] Update chat history error: {e}")
                return False
        return False

    def update_gemini_analysis(self, result_id: str, gemini_analysis: str, user_id: Optional[str] = None) -> bool:
        """Simpan atau perbarui teks analisis interpretasi klinis Gemini AI."""
        if self.is_connected:
            try:
                payload = {"gemini_analysis": gemini_analysis}
                query = self.client.table("history").update(payload).eq("result_id", result_id)
                if user_id:
                    query = query.eq("user_id", user_id)
                query.execute()
                return True
            except Exception as e:
                print(f"[SupabaseService] Update gemini analysis error: {e}")
                return False
        return False

    def delete_detection(self, result_id: str, user_id: str) -> bool:
        """Hapus record deteksi."""
        if self.is_connected:
            try:
                self.client.table("history").delete().eq("result_id", result_id).eq("user_id", user_id).execute()
                return True
            except Exception as e:
                print(f"[SupabaseService] Delete error: {e}")
                return False
        return False

    # ===== Chat Sessions Methods (Konsultasi Mandiri / Bebas) =====

    def create_chat_session(
        self,
        user_id: str,
        session_id: str,
        title: str,
        chat_history: Optional[List[Dict]] = None,
    ) -> bool:
        """Buat sesi chat umum baru di tabel chat_sessions."""
        if not self.is_connected:
            return False
        try:
            now_iso = datetime.now().isoformat()
            record = {
                "user_id": user_id,
                "session_id": session_id,
                "title": title[:100] if title else "Konsultasi Baru",
                "chat_history": json.dumps(chat_history or []),
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            self.client.table("chat_sessions").insert(record).execute()
            return True
        except Exception as e:
            print(f"[SupabaseService] Create chat session error: {e}")
            return False

    def get_chat_session(self, session_id: str, user_id: Optional[str] = None) -> Optional[Dict]:
        """Ambil satu sesi chat umum berdasarkan session_id."""
        if not self.is_connected:
            return None
        try:
            query = self.client.table("chat_sessions").select("*").eq("session_id", session_id)
            if user_id:
                query = query.eq("user_id", user_id)
            res = query.limit(1).execute()
            if res.data:
                record = res.data[0]
                if record.get("chat_history"):
                    try:
                        record["chat_history"] = json.loads(record["chat_history"])
                    except Exception:
                        record["chat_history"] = []
                else:
                    record["chat_history"] = []
                return record
            return None
        except Exception as e:
            print(f"[SupabaseService] Get chat session error: {e}")
            return None

    def update_chat_session_history(
        self,
        session_id: str,
        chat_history: List[Dict],
        user_id: Optional[str] = None,
        title: Optional[str] = None,
    ) -> bool:
        """Perbarui percakapan (dan opsi judul) untuk sesi chat umum."""
        if not self.is_connected:
            return False
        try:
            update_data = {
                "chat_history": json.dumps(chat_history),
                "updated_at": datetime.now().isoformat(),
            }
            if title:
                update_data["title"] = title[:100]

            query = self.client.table("chat_sessions").update(update_data).eq("session_id", session_id)
            if user_id:
                query = query.eq("user_id", user_id)
            query.execute()
            return True
        except Exception as e:
            print(f"[SupabaseService] Update chat session error: {e}")
            return False

    def delete_chat_session(self, session_id: str, user_id: Optional[str] = None) -> bool:
        """Hapus sesi chat umum."""
        if not self.is_connected:
            return False
        try:
            query = self.client.table("chat_sessions").delete().eq("session_id", session_id)
            if user_id:
                query = query.eq("user_id", user_id)
            query.execute()
            return True
        except Exception as e:
            print(f"[SupabaseService] Delete chat session error: {e}")
            return False

    def get_all_chat_sessions(self, user_id: str) -> List[Dict]:
        """
        Ambil gabungan seluruh riwayat sesi percakapan untuk user tertentu:
        1. Sesi terkait pemeriksaan rontgen (dari tabel history).
        2. Sesi konsultasi bebas/umum (dari tabel chat_sessions).
        Diurutkan berdasarkan timestamp terbaru.
        """
        combined: List[Dict] = []
        if not self.is_connected:
            return combined

        # 1. Ambil dari tabel history
        try:
            hist_res = (
                self.client.table("history")
                .select("id, result_id, disease_class, created_at, chat_history")
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .limit(50)
                .execute()
            )
            for h in (hist_res.data or []):
                disease_list = []
                if h.get("disease_class"):
                    try:
                        disease_list = json.loads(h["disease_class"])
                    except Exception:
                        disease_list = []

                chat_msgs = []
                if h.get("chat_history"):
                    try:
                        chat_msgs = json.loads(h["chat_history"])
                    except Exception:
                        chat_msgs = []

                last_msg = ""
                if chat_msgs and len(chat_msgs) > 0:
                    last_msg = chat_msgs[-1].get("content", "")

                subtitle_str = ", ".join(disease_list) if disease_list else "Normal / Tidak ada kelainan"
                combined.append({
                    "id": h["result_id"],
                    "session_id": h["result_id"],
                    "type": "examination",
                    "title": f"Pemeriksaan #{h['result_id']}",
                    "subtitle": subtitle_str,
                    "disease_class": disease_list,
                    "created_at": h.get("created_at", ""),
                    "message_count": len(chat_msgs),
                    "has_chat": len(chat_msgs) > 0,
                    "last_message": last_msg[:120],
                })
        except Exception as e:
            print(f"[SupabaseService] Error fetching history sessions: {e}")

        # 2. Ambil dari tabel chat_sessions
        try:
            cs_res = (
                self.client.table("chat_sessions")
                .select("id, session_id, title, created_at, updated_at, chat_history")
                .eq("user_id", user_id)
                .order("updated_at", desc=True)
                .limit(50)
                .execute()
            )
            for cs in (cs_res.data or []):
                chat_msgs = []
                if cs.get("chat_history"):
                    try:
                        chat_msgs = json.loads(cs["chat_history"])
                    except Exception:
                        chat_msgs = []

                last_msg = ""
                if chat_msgs and len(chat_msgs) > 0:
                    last_msg = chat_msgs[-1].get("content", "")

                combined.append({
                    "id": cs["session_id"],
                    "session_id": cs["session_id"],
                    "type": "general",
                    "title": cs.get("title") or "Konsultasi Umum",
                    "subtitle": "Konsultasi Klinis Bebas",
                    "disease_class": [],
                    "created_at": cs.get("updated_at") or cs.get("created_at") or "",
                    "message_count": len(chat_msgs),
                    "has_chat": len(chat_msgs) > 0,
                    "last_message": last_msg[:120],
                })
        except Exception as e:
            print(f"[SupabaseService] Error fetching general chat sessions: {e}")

        # 3. Urutkan berdasarkan created_at descending (terbaru di atas)
        combined.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return combined


_supabase_instance = None

def get_supabase_service() -> SupabaseService:
    """Helper singleton untuk mengakses instance SupabaseService."""
    global _supabase_instance
    if _supabase_instance is None:
        _supabase_instance = SupabaseService()
    return _supabase_instance

