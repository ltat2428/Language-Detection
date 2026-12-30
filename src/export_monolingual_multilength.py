
"""
Validate and export the final monolingual multilingual-length datasets.

The script checks dataset structure and group distribution, then exports
the final dataset with and without origin identifiers.
"""

import pandas as pd
from pathlib import Path


LANGUAGES = ["en", "de", "es", "fr", "vi"]
LENGTH_TYPES = ["very_short", "short", "full"]
SAMPLES_PER_GROUP = 1000

# Locate the balanced dataset in the processed data directory.
PROJECT_DIR = Path(__file__).resolve().parent

files = [
    path for path in PROJECT_DIR.rglob("balanced_dataset.csv")
    if path.parent.name == "processed"
    and path.parent.parent.name == "dataset"
]

if len(files) != 1:
    raise FileNotFoundError(
        "Expected exactly one balanced dataset in dataset/processed."
    )

input_path = files[0]

# Load the dataset and preserve origin identifiers as strings.
data = pd.read_csv(
    input_path,
    encoding="utf-8-sig",
    dtype={"origin_id": str}
)

# Validate required columns and remove invalid records.
required_columns = [
    "text", "label", "length_type", "origin_id"
]

if not set(required_columns).issubset(data.columns):
    raise ValueError("Missing required columns.")

data = data[required_columns].dropna().copy()
data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].str.lower().str.strip()
data["length_type"] = data["length_type"].str.strip()
data = data[data["text"] != ""].copy()

# Check supported languages and text-length categories.
if set(data["label"].unique()) != set(LANGUAGES):
    raise ValueError("Invalid language labels.")

if set(data["length_type"].unique()) != set(LENGTH_TYPES):
    raise ValueError("Invalid length categories.")

# Verify that each language-length group has the required sample count.
distribution = (
    data.groupby(["label", "length_type"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=LANGUAGES,
        columns=LENGTH_TYPES,
        fill_value=0
    )
)

print("Dataset distribution:")
print(distribution)

if not (distribution == SAMPLES_PER_GROUP).all().all():
    raise ValueError(
        "Each language and length group must contain 1000 samples."
    )

# Export the dataset with origin identifiers for leakage control.
output_dir = input_path.parent
origin_path = output_dir / "monolingual_multilength_with_origin.csv"
final_path = output_dir / "monolingual_multilength.csv"

data.to_csv(
    origin_path,
    index=False,
    encoding="utf-8-sig"
)

# Export the final dataset using the required three-column structure.
data[["text", "label", "length_type"]].to_csv(
    final_path,
    index=False,
    encoding="utf-8-sig"
)

# Display export statistics.
print(f"\nTotal samples: {len(data)}")
print(f"Unique original records: {data['origin_id'].nunique()}")
print(f"Final dataset saved: {final_path}")
print(f"Dataset with origin IDs saved: {origin_path}")
