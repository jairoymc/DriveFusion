from pathlib import Path
import random
import json

root = Path("data/raw/camera_image")

segments = sorted(
    path.stem for path in root.glob("*.parquet")
)

official_validation = [
    "10203656353524179475_7625_000_7645_000",
    "1024360143612057520_3580_000_3600_000",
]

remaining = [
    s for s in segments
    if s not in official_validation
]

random.Random(42).shuffle(remaining)

splits = {
    "train": remaining[:14],
    "val": remaining[14:],
    "test": official_validation,
}

output = Path("configs/splits.json")
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(json.dumps(splits, indent=4))

for name, ids in splits.items():
    print(f"{name}: {len(ids)} segments")