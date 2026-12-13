"""Training script stub for the CPU-based prompt injection classifier."""

import csv
import json
from pathlib import Path
from typing import Any

# TODO(Data): Expand, deduplicate, and split data/data.csv into train/val/test sets.
# TODO(ML): Implement real CPU training (e.g., scikit-learn TF-IDF + LogisticRegression
# or lightweight quantized encoder) and export artifacts for app/model.py.

DATA_PATH = Path(__file__).resolve().parent / "data" / "data.csv"


def train(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run the model training stub.

    Reads the dataset to verify schema availability, then exits with a clear
    stub reason stating training is not real yet.
    """
    safe_count = 0
    attack_count = 0

    if data_path.exists():
        with data_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                label = str(row.get("label", "")).strip()
                if label == "0":
                    safe_count += 1
                elif label == "1":
                    attack_count += 1

    return {
        "status": "stub",
        "data_path": str(data_path),
        "safe_samples": safe_count,
        "attack_samples": attack_count,
        "reason": (
            "STUB (ML & Data): Model training is not real yet "
            "(TODO(ML): train CPU classifier; TODO(Data): expand labeled dataset)."
        ),
    }


def main() -> None:
    result = train()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
