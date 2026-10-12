# ============================================================
# app/services/class_catalog.py
# Katalog metadata klinis 31 kelas kondisi & patologi gigi
# Menyimpan deskripsi radiografis, kategori, dan path citra referensi
# ============================================================

from typing import Dict, Any, List

CLASS_CATALOG_DATA: Dict[str, Dict[str, Any]] = {
    "abutment": {
        "slug": "abutment",
        "name": "abutment",
        "display_name": "Abutment (Penyangga Protesa)",
        "category": "Restorasi & Prostodonsia",
        "description": "Komponen penghubung antara implan atau gigi asli penyangga dengan mahkota tiruan atau jembatan (bridge), tampak sebagai struktur radiopak berdensitas tinggi yang menyatu dengan restorasi.",
        "image_file": "abutment.png",
        "thumb_file": "abutment.webp",
    },
    "attrition": {
        "slug": "attrition",
        "name": "attrition",
        "display_name": "Atrisi Gigi (Attrition)",
        "category": "Patologi & Keausan Jaringan",
        "description": "Keausan mekanis jaringan keras gigi pada permukaan oklusal atau insisal akibat kontak gesekan antar gigi secara fisiologis maupun patologis (misal: bruxism), tampak sebagai pemendekan mahkota dengan dataran oklusal mendatar.",
        "image_file": "attrition.png",
        "thumb_file": "attrition.webp",
    },
    "bone defect": {
        "slug": "bone_defect",
        "name": "bone defect",
        "display_name": "Defek Tulang Alveolar (Bone Defect)",
        "category": "Patologi & Kerusakan Tulang",
        "description": "Area destruksi atau kerusakan fokal pada tulang alveolar rahang di sekitar soket gigi akibat proses inflamasi, lesi kistik, atau trauma, tampak sebagai area radiolusen ireguler pada trabekula tulang.",
        "image_file": "bone_defect.png",
        "thumb_file": "bone_defect.webp",
    },
    "Bone Loss": {
        "slug": "bone_loss",
        "name": "Bone Loss",
        "display_name": "Penurunan Tulang Alveolar (Bone Loss)",
        "category": "Patologi & Periodontitis",
        "description": "Resorpsi atau penurunan ketinggian puncak tulang alveolar (baik horizontal maupun vertikal) akibat periodontitis kronis, menyebabkan berkurangnya dukungan tulang terhadap akar gigi.",
        "image_file": "bone_loss.png",
        "thumb_file": "bone_loss.webp",
    },
    "Caries": {
        "slug": "caries",
        "name": "Caries",
        "display_name": "Karies Gigi (Dental Caries)",
        "category": "Patologi & Kerusakan Jaringan",
        "description": "Demineralisasi jaringan keras gigi (email, dentin, sementum) oleh asam produk bakteri kariogenik, tampak sebagai zona radiolusen pada mahkota atau leher akar gigi.",
        "image_file": "caries.png",
        "thumb_file": "caries.webp",
    },
    "Crown": {
        "slug": "crown",
        "name": "Crown",
        "display_name": "Mahkota Tiruan (Artificial Crown)",
        "category": "Restorasi & Prostodonsia",
        "description": "Restorasi cekat yang menyelubungi seluruh mahkota klinis gigi untuk mengembalikan anatomi, fungsi, dan kekuatan gigi pasca preparasi, tampak sebagai kontur radiopak seragam di atas preparasi gigi.",
        "image_file": "crown.png",
        "thumb_file": "crown.webp",
    },
    "Cyst": {
        "slug": "cyst",
        "name": "Cyst",
        "display_name": "Kista Rahang (Odontogenic Cyst)",
        "category": "Patologi & Kista",
        "description": "Rongga patologis di dalam tulang rahang berbatas tegas kortikal tipis berisi cairan (seperti kista radikuler atau dentigerous), tampak sebagai radiolusensi unilokuler atau multilokuler bulat/oval berbatas jelas.",
        "image_file": "cyst.png",
        "thumb_file": "cyst.webp",
    },
    "Filling": {
        "slug": "filling",
        "name": "Filling",
        "display_name": "Restorasi Penambalan (Dental Filling)",
        "category": "Restorasi & Endodonti",
        "description": "Bahan tambal gigi (amalgam, komposit radiopak, atau semen ionomer kaca) yang ditempatkan pada kavitas mahkota gigi untuk menggantikan jaringan karies yang telah dibersihkan.",
        "image_file": "filling.png",
        "thumb_file": "filling.webp",
    },
    "Fracture teeth": {
        "slug": "fracture_teeth",
        "name": "Fracture teeth",
        "display_name": "Fraktur Gigi (Fractured Tooth)",
        "category": "Patologi & Trauma",
        "description": "Patah atau diskontinuitas struktural pada mahkota atau akar gigi akibat trauma fisik atau tekanan kunyah berlebihan, tampak sebagai garis radiolusen tipis diskontinu pada struktur gigi.",
        "image_file": "fracture_teeth.png",
        "thumb_file": "fracture_teeth.webp",
    },
    "gingival former": {
        "slug": "gingival_former",
        "name": "gingival former",
        "display_name": "Gingival Former (Healing Abutment)",
        "category": "Implantologi & Bedah",
        "description": "Komponen logam silindris sementara yang dipasang pada kepala sekrup implan selama fase penyembuhan untuk membentuk kontur jaringan mukosa gingiva sebelum restorasi mahkota permanen dipasang.",
        "image_file": "gingival_former.png",
        "thumb_file": "gingival_former.webp",
    },
    "impacted tooth": {
        "slug": "impacted_tooth",
        "name": "impacted tooth",
        "display_name": "Gigi Impaksi (Impacted Tooth)",
        "category": "Anomali & Erupsi Gigi",
        "description": "Gigi yang gagal erupsi sempurna ke posisi fungsional normal pada lengkung rahang karena terhalang tulang alveolar, jaringan lunak, atau gigi tetangga (paling sering pada molar ketiga atau kaninus).",
        "image_file": "impacted_tooth.png",
        "thumb_file": "impacted_tooth.webp",
    },
    "Implant": {
        "slug": "implant",
        "name": "Implant",
        "display_name": "Implan Gigi (Dental Implant Fixture)",
        "category": "Implantologi & Bedah",
        "description": "Sekrup titanium bertingkat biokompatibel yang ditanam secara bedah ke dalam tulang rahang untuk menggantikan akar gigi yang hilang dan mendukung restorasi prostetik.",
        "image_file": "implant.png",
        "thumb_file": "implant.webp",
    },
    "Malaligned": {
        "slug": "malaligned",
        "name": "Malaligned",
        "display_name": "Gigi Malposisi (Malaligned / Crowded)",
        "category": "Anomali & Ortodonti",
        "description": "Penyimpangan posisi gigi individual atau kelompok gigi dari lengkung oklusi ideal (misal: rotasi, linguoversi, labioversi, atau berjejal/crowding), terlihat tumpang tindih pada gambaran radiograf.",
        "image_file": "malaligned.png",
        "thumb_file": "malaligned.webp",
    },
    "Mandibular Canal": {
        "slug": "mandibular_canal",
        "name": "Mandibular Canal",
        "display_name": "Kanalis Mandibularis (Mandibular Canal)",
        "category": "Struktur Anatomis Normal",
        "description": "Saluran saraf anatomis bilateral yang memuat nervus dan pembuluh darah alveolaris inferior, tampak sebagai pita radiolusen horizontal yang diapit dua garis radiopak tipis pada korpus mandibula.",
        "image_file": "mandibular_canal.png",
        "thumb_file": "mandibular_canal.webp",
    },
    "maxillary sinus": {
        "slug": "maxillary_sinus",
        "name": "maxillary sinus",
        "display_name": "Sinus Maksilaris (Maxillary Sinus)",
        "category": "Struktur Anatomis Normal",
        "description": "Rongga pneumatisasi bilateral normal di dalam tulang maksila di atas apeks gigi posterior atas, tampak sebagai area radiolusen luas berbatas garis kortikal radiopak tipis melengkung halus.",
        "image_file": "maxillary_sinus.png",
        "thumb_file": "maxillary_sinus.webp",
    },
    "metal band": {
        "slug": "metal_band",
        "name": "metal band",
        "display_name": "Molar Band Ortodonti (Metal Band)",
        "category": "Ortodonti & Piranti",
        "description": "Cincin logam presisi ortodonti yang disemenkan melingkari mahkota gigi molar sebagai jangkar penahan kawat lengkung atau piranti ortodonti tambahan, tampak sangat radiopak membungkus mahkota.",
        "image_file": "metal_band.png",
        "thumb_file": "metal_band.webp",
    },
    "Missing teeth": {
        "slug": "missing_teeth",
        "name": "Missing teeth",
        "display_name": "Gigi Hilang (Missing Tooth / Agenesis)",
        "category": "Anomali & Erupsi Gigi",
        "description": "Ketiadaan unit gigi pada lengkung rahang, baik karena agenesis kongenital (hipodonsia) maupun akibat tindakan ekstraksi/pencabutan gigi sebelumnya.",
        "image_file": "missing_teeth.png",
        "thumb_file": "missing_teeth.webp",
    },
    "orthodontic brackets": {
        "slug": "orthodontic_brackets",
        "name": "orthodontic brackets",
        "display_name": "Braket Ortodonti (Orthodontic Brackets)",
        "category": "Ortodonti & Piranti",
        "description": "Komponen braket behel ortodonti logam yang dilekatkan pada permukaan fasial/labial email gigi untuk menyalurkan gaya mekanis dari kawat lengkung ke gigi.",
        "image_file": "orthodontic_brackets.png",
        "thumb_file": "orthodontic_brackets.webp",
    },
    "Periapical lesion": {
        "slug": "periapical_lesion",
        "name": "Periapical lesion",
        "display_name": "Lesi Periapikal (Periapical Lesion)",
        "category": "Patologi & Endodonti",
        "description": "Zona radiolusen patologis di sekitar apeks (ujung akar) gigi yang timbul akibat inflamasi atau infeksi nekrosis pulpa yang menyebar ke ruang periodontal dan tulang alveolar sekitar.",
        "image_file": "periapical_lesion.png",
        "thumb_file": "periapical_lesion.webp",
    },
    "permanent retainer": {
        "slug": "permanent_retainer",
        "name": "permanent retainer",
        "display_name": "Retainer Kawat Permanen (Lingual Retainer)",
        "category": "Ortodonti & Piranti",
        "description": "Kawat retensi pasif tipis yang disemen permanen pada aspek lingual gigi anterior (kaninus ke kaninus) pasca perawatan ortodonti untuk mencegah relaps pergeseran gigi.",
        "image_file": "permanent_retainer.png",
        "thumb_file": "permanent_retainer.webp",
    },
    "Permanent Teeth": {
        "slug": "permanent_teeth",
        "name": "Permanent Teeth",
        "display_name": "Gigi Permanen (Permanent Dentition)",
        "category": "Struktur Anatomis Normal",
        "description": "Unit gigi dewasa sekunder normal yang memiliki anatomi mahkota dan akar matang dengan foramen apikal tertutup sempurna pada lengkung geligi dewasa.",
        "image_file": "permanent_teeth.png",
        "thumb_file": "permanent_teeth.webp",
    },
    "plating": {
        "slug": "plating",
        "name": "plating",
        "display_name": "Pelat Fiksasi Bedah (Surgical Plating)",
        "category": "Bedah Maksilofasial",
        "description": "Pelat logam fiksasi osteosintesis dan sekrup bikortikal bedah yang dipasang pada tulang mandibula/maksila untuk reduksi stabil pasca fraktur atau osteotomi bedah rahang.",
        "image_file": "plating.png",
        "thumb_file": "plating.webp",
    },
    "post - core": {
        "slug": "post_core",
        "name": "post - core",
        "display_name": "Pasak & Inti (Post and Core)",
        "category": "Restorasi & Endodonti",
        "description": "Batang pasak radiopak yang disemenkan ke dalam saluran akar yang telah diobturasi dengan inti restorasi di bagian mahkota untuk menyediakan retensi bagi mahkota tiruan.",
        "image_file": "post_core.png",
        "thumb_file": "post_core.webp",
    },
    "Primary teeth": {
        "slug": "primary_teeth",
        "name": "Primary teeth",
        "display_name": "Gigi Sulung (Primary / Deciduous Teeth)",
        "category": "Struktur Anatomis Normal",
        "description": "Gigi susu pada periode geligi anak atau masa geligi pergantian, memiliki ukuran lebih kecil, lapisan enamel-dentin lebih tipis, dan kamar pulpa relatif lebih besar daripada gigi permanen.",
        "image_file": "primary_teeth.png",
        "thumb_file": "primary_teeth.webp",
    },
    "Retained root": {
        "slug": "retained_root",
        "name": "Retained root",
        "display_name": "Sisa Akar Tertinggal (Retained Root)",
        "category": "Patologi & Bedah",
        "description": "Fragmen sisa akar gigi yang tertinggal di dalam prosesus alveolaris setelah mahkota klinis hancur total akibat karies parah atau fraktur pasca pencabutan gigi yang tidak lengkap.",
        "image_file": "retained_root.png",
        "thumb_file": "retained_root.webp",
    },
    "Root Canal Treatment": {
        "slug": "root_canal_treatment",
        "name": "Root Canal Treatment",
        "display_name": "Perawatan Saluran Akar (Endodontic Obturation)",
        "category": "Restorasi & Endodonti",
        "description": "Pengisian hermetis saluran akar gigi dengan bahan obturasi radiopak (seperti gutta-percha dan sealer endodonti) pasca pulpektomi dan disinfeksi saluran akar.",
        "image_file": "root_canal_treatment.png",
        "thumb_file": "root_canal_treatment.webp",
    },
    "Root Piece": {
        "slug": "root_piece",
        "name": "Root Piece",
        "display_name": "Pecahan Akar Gigi (Root Fragment)",
        "category": "Patologi & Bedah",
        "description": "Fragmen kecil pecahan atau patahan akar gigi (seringkali pada sepertiga apikal) yang tertinggal di dalam soket tulang pasca ekstraksi pembedahan.",
        "image_file": "root_piece.png",
        "thumb_file": "root_piece.webp",
    },
    "Root resorption": {
        "slug": "root_resorption",
        "name": "Root resorption",
        "display_name": "Resorpsi Akar Gigi (Root Resorption)",
        "category": "Patologi & Periodontitis",
        "description": "Kehilangan atau penyerapan jaringan keras akar gigi (sementum dan dentin), dapat berupa resorpsi eksternal akibat tekanan ortodonti/inflamasi periapikal maupun resorpsi internal pulpa.",
        "image_file": "root_resorption.png",
        "thumb_file": "root_resorption.webp",
    },
    "Supra Eruption": {
        "slug": "supra_eruption",
        "name": "Supra Eruption",
        "display_name": "Supraerupsi Gigi (Supra Eruption / Extrusion)",
        "category": "Anomali & Erupsi Gigi",
        "description": "Pergerakan erupsi gigi melampaui bidang oklusal normal karena ketiadaan gigi antagonis pada rahang lawan (antagonist missing), menyebabkan gangguan oklusi dan disharmoni lengkung.",
        "image_file": "supra_eruption.png",
        "thumb_file": "supra_eruption.webp",
    },
    "TAD": {
        "slug": "tad",
        "name": "TAD",
        "display_name": "TAD (Temporary Anchorage Device / Mini Screw)",
        "category": "Ortodonti & Piranti",
        "description": "Sekrup mini titanium ortodonti yang dipasang sementara pada tulang kortikal rahang untuk menyediakan penjangkaran absolut skelet selama pergerakan gigi ortodonti.",
        "image_file": "tad.png",
        "thumb_file": "tad.webp",
    },
    "wire": {
        "slug": "wire",
        "name": "wire",
        "display_name": "Kawat Ortodonti / Fiksasi (Archwire / Ligature)",
        "category": "Ortodonti & Piranti",
        "description": "Kawat lengkung ortodonti logam fleksibel (*archwire*) yang dipasang melintasi slot braket gigi, atau kawat bedah fiksasi intermaksiler yang tampak radiopak tipis linear melengkung.",
        "image_file": "wire.png",
        "thumb_file": "wire.webp",
    },
}


def get_class_info(class_name: str) -> Dict[str, Any]:
    """
    Mengambil data klinis dan referensi citra untuk satu nama kelas model.
    Fallback disediakan jika nama kelas tidak terdaftar secara presisi.
    """
    key = class_name.strip()
    if key in CLASS_CATALOG_DATA:
        return CLASS_CATALOG_DATA[key]

    # Coba case-insensitive lookup
    for k, v in CLASS_CATALOG_DATA.items():
        if k.lower() == key.lower():
            return v

    # Fallback default
    slug = key.lower().replace(" - ", "_").replace(" ", "_")
    return {
        "slug": slug,
        "name": key,
        "display_name": key.title(),
        "category": "Kondisi Gigi",
        "description": f"Kondisi radiografis {key} pada pemeriksaan panoramik gigi.",
        "image_file": f"{slug}.png",
        "thumb_file": f"{slug}.webp",
    }


def get_full_catalog(ordered_class_names: List[str] = None) -> List[Dict[str, Any]]:
    """
    Mengembalikan katalog lengkap dalam bentuk list terurut.
    Jika ordered_class_names diberikan, mengurutkan sesuai list tersebut.
    """
    if ordered_class_names is None:
        from app.services.detection_service import get_available_classes
        ordered_class_names = get_available_classes()

    catalog = []
    for idx, cname in enumerate(ordered_class_names, start=1):
        info = get_class_info(cname).copy()
        info["order_index"] = idx
        info["order_label"] = f"Kelas {idx:02d}"
        catalog.append(info)

    return catalog
