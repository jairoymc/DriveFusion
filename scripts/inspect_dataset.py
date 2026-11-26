from pathlib import Path

import pyarrow.parquet as pq

DATA_ROOT = Path("data/raw")

components = {}

for directory in sorted(DATA_ROOT.iterdir()):
    if not directory.is_dir():
        continue

    files = sorted(directory.glob("*.parquet"))

    components[directory.name] = {
        file.stem for file in files
    }

    print(f"{directory.name}: {len(files)} segments")

common_segments = set.intersection(*components.values())

print(f"\nCommon segments: {len(common_segments)}")

for name, segments in components.items():
    missing = common_segments.symmetric_difference(segments)

    if missing:
        print(f"{name}: unmatched segments: {missing}")

segment = sorted(common_segments)[0]

for name in components:
    path = DATA_ROOT / name / f"{segment}.parquet"

    print(f"\n{'=' * 50}")
    print(name)
    print(pq.ParquetFile(path).schema_arrow)