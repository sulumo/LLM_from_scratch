from pathlib import Path

# Path(__file__).parent is always the folder where config.py lives
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "the-verdict.txt"

def load_text() -> str:
    return DATA_FILE.read_text(encoding="utf-8")
