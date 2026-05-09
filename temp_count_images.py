from pathlib import Path
import json

root = Path("dataset")
exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
counts = {
    split: sum(1 for p in (root / split).rglob("*") if p.suffix.lower() in exts)
    for split in ["train", "valid", "test"]
}
print(json.dumps(counts, ensure_ascii=False))
print("TOTAL", sum(counts.values()))
