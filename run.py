# ============================================================
# run.py
# Entry point untuk menjalankan aplikasi Flask.
#
# Cara menjalankan:
#   python run.py
#   python run.py --port 8080
#   python run.py --host 0.0.0.0 --debug
# ============================================================

import argparse
import sys
from pathlib import Path

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import create_app
from configs.config import FLASK_DEBUG, FLASK_PORT, FLASK_HOST


def main():
    parser = argparse.ArgumentParser(
        description="DentAI — Sistem Deteksi Penyakit Gigi"
    )
    parser.add_argument(
        "--host", type=str, default=FLASK_HOST,
        help=f"Host address (default: {FLASK_HOST})"
    )
    parser.add_argument(
        "--port", type=int, default=FLASK_PORT,
        help=f"Port number (default: {FLASK_PORT})"
    )
    parser.add_argument(
        "--debug", action="store_true", default=FLASK_DEBUG,
        help="Enable debug mode"
    )

    args = parser.parse_args()

    app = create_app()

    print("=" * 60)
    print("DentAI - Sistem Deteksi Penyakit Gigi")
    print("=" * 60)
    print(f"  Host    : {args.host}")
    print(f"  Port    : {args.port}")
    print(f"  Debug   : {args.debug}")
    print(f"  URL     : http://{args.host}:{args.port}")
    print("=" * 60)

    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
