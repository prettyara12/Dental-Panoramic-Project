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

    def sign_up(self, fullname: str, email: str, password: str) -> Dict[str, Any]:
        """Daftar user baru."""
        if not self.is_connected:
            return {"success": False, "message": "Database not connected"}
        
        try:
            email_clean = email.strip().lower()
            # Check if email exists
            existing = self.client.table("users").select("id").ilike("email", email_clean).execute()
            if existing.data:
                return {"success": False, "message": "Email already registered"}
            
            hashed_pw = generate_password_hash(password)
            user_data = {
                "fullname": fullname.strip(),
                "email": email_clean,
                "password": hashed_pw
            }
            res = self.client.table("users").insert(user_data).execute()
            if res.data:
                return {"success": True, "user": res.data[0]}
            return {"success": False, "message": "Failed to create user"}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def sign_in(self, email: str, password: str) -> Dict[str, Any]:
        """Login user."""
        if not self.is_connected:
            return {"success": False, "message": "Database not connected"}
        
        try:
            email_clean = email.strip()
            res = self.client.table("users").select("*").ilike("email", email_clean).limit(1).execute()
            if not res.data:
                return {"success": False, "message": "Invalid email or password"}
            
            user = res.data[0]
            if check_password_hash(user["password"], password):
                # Jangan return password hash
                user.pop("password", None)
                return {"success": True, "user": user}
            return {"success": False, "message": "Invalid email or password"}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        if not self.is_connected:
            return None
        try:
            res = self.client.table("users").select("id, fullname, email, avatar_url, created_at, updated_at").eq("id", user_id).limit(1).execute()
            if res.data:
                return res.data[0]
            return None
        except Exception:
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


_supabase_instance = None

def get_supabase_service() -> SupabaseService:
    """Helper singleton untuk mengakses instance SupabaseService."""
    global _supabase_instance
    if _supabase_instance is None:
        _supabase_instance = SupabaseService()
    return _supabase_instance

