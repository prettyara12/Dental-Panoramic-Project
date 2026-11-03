import os
import sys
from pathlib import Path

# Tambahkan root direktori proyek ke sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app

# Vercel Serverless Function entry point
app = create_app()

if __name__ == "__main__":
    app.run()

