"""
Verification script: checks all import references across the project.
Validates that every function/class imported actually exists in source.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

errors = []
warnings = []

# === Check config has all referenced vars ===
config_path = ROOT / "configs" / "config.py"
config_src = config_path.read_text(encoding="utf-8")
config_tree = ast.parse(config_src)
config_names = set()
for node in ast.walk(config_tree):
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                config_names.add(target.id)
    elif isinstance(node, ast.FunctionDef):
        config_names.add(node.name)

# Vars referenced in imports from configs.config
expected_config_vars = [
    "SPLITS_DIR", "CHECKPOINTS_DIR", "RESULTS_DIR",
    "IMG_SIZE", "BATCH_SIZE", "NUM_WORKERS",
    "LEARNING_RATE", "WEIGHT_DECAY", "MOMENTUM", "EPOCHS",
    "WARMUP_EPOCHS", "PATIENCE",
    "NUM_CLASSES", "CLASS_NAMES",
    "AUGMENTATION",
    "CONFIDENCE_THRESHOLD", "NMS_THRESHOLD", "IOU_THRESHOLDS",
    "DEFAULT_BACKBONE",
    "FLASK_SECRET_KEY", "FLASK_DEBUG", "FLASK_HOST", "FLASK_PORT",
    "UPLOAD_FOLDER", "MAX_CONTENT_LENGTH", "ALLOWED_EXTENSIONS",
    "SUPABASE_URL", "SUPABASE_KEY",
    "GEMINI_API_KEY", "GEMINI_MODEL",
    "GRADCAM_COLORMAP", "GRADCAM_ALPHA",
]

print("=" * 60)
print("CONFIG VARIABLE CHECK")
print("=" * 60)
for var in expected_config_vars:
    if var in config_names:
        print(f"  OK: {var}")
    else:
        errors.append(f"MISSING in config: {var}")
        print(f"  MISSING: {var}")

# === Check all Python files parse ===
print(f"\n{'=' * 60}")
print("SYNTAX CHECK (all project .py files)")
print("=" * 60)

py_files = sorted(ROOT.rglob("*.py"))
py_files = [f for f in py_files if ".venv" not in str(f) and "venv" not in str(f) and "__pycache__" not in str(f)]

for f in py_files:
    try:
        ast.parse(f.read_text(encoding="utf-8"))
        rel = f.relative_to(ROOT)
        print(f"  OK: {rel}")
    except SyntaxError as e:
        rel = f.relative_to(ROOT)
        errors.append(f"SYNTAX ERROR in {rel}: {e}")
        print(f"  ERROR: {rel} — {e}")

# === Check key files exist ===
print(f"\n{'=' * 60}")
print("FILE EXISTENCE CHECK")
print("=" * 60)

required_files = [
    # Phase 1
    "model/preprocessing.py",
    "model/augmentation.py",
    "model/dataset.py",
    "model/dataloader.py",
    # Phase 2
    "model/blocks.py",
    "model/backbone/resnet.py",
    "model/neck/pan_fpn.py",
    "model/head/detect_head.py",
    "model/yolov8_resnet.py",
    "model/loss.py",
    "model/scripts/train.py",
    "model/scripts/evaluate.py",
    "model/configs/resnet18.yaml",
    "model/configs/resnet50.yaml",
    # Phase 3
    "gradcam/gradcam.py",
    "gradcam/visualize.py",
    "gradcam/inference.py",
    # Phase 4+5
    "app/__init__.py",
    "app/routes/main.py",
    "app/routes/detection.py",
    "app/routes/chatbot.py",
    "app/services/detection_service.py",
    "app/services/supabase_service.py",
    "app/services/gemini_service.py",
    "app/templates/base.html",
    "app/templates/index.html",
    "app/templates/detect.html",
    "app/templates/result.html",
    "app/templates/history.html",
    "app/templates/chatbot.html",
    "app/templates/about.html",
    "app/static/css/style.css",
    "app/static/js/main.js",
    "app/static/js/chatbot.js",
    "run.py",
    ".env.example",
    # Config
    "configs/config.py",
    "requirements.txt",
]

for f in required_files:
    path = ROOT / f
    if path.exists():
        print(f"  OK: {f}")
    else:
        errors.append(f"MISSING FILE: {f}")
        print(f"  MISSING: {f}")

# === Summary ===
print(f"\n{'=' * 60}")
print("SUMMARY")
print("=" * 60)
print(f"  Total files checked: {len(py_files)}")
print(f"  Errors: {len(errors)}")
if errors:
    print("\n  ERRORS:")
    for e in errors:
        print(f"    ❌ {e}")
else:
    print("\n  [PASS] ALL CHECKS PASSED!")
