import pandas as pd
from pathlib import Path


# Define the supported language codes and dataset sources.
languages = ["en", "de", "es", "fr", "vi"]
sources = ["wili", "tatoeba"]


# Resolve the directory containing this script.
project_dir = Path(__file__).resolve().parent


# Locate the prepared directory containing all required CSV files.
prepared_dirs = [
    path
    for path in project_dir.rglob("prepared")
    if all(
        (path / source / f"{language}.csv").is_file()
        for source in sources
        for language in languages
    )
]

if not prepared_dirs:
    raise FileNotFoundError(
        "No prepared directory containing all required CSV files was found."
    )

if len(prepared_dirs) > 1:
    raise RuntimeError(
        "Multiple prepared directories were found. "
        "Please check the project directory structure."
    )

base_path = prepared_dirs[0]

print(f"Dataset directory: {base_path}")


# Load and validate each language dataset.
datasets = []

for source in sources:
    for language in languages:
        file_path = base_path / source / f"{language}.csv"

        df = pd.read_csv(file_path, encoding="utf-8-sig")

        if not {"text", "label"}.issubset(df.columns):
            raise ValueError(
                f"Required columns 'text' and 'label' are missing: {file_path}"
            )

        # Retain the required columns and record the dataset source.
        df = df[["text", "label"]].copy()
        df["source"] = source

        datasets.append(df)

        print(f"Loaded {source.upper()} - {language}: {len(df)} samples")


# Merge all datasets into a single DataFrame.
data = pd.concat(datasets, ignore_index=True)


# Remove missing, empty, and duplicate records.
initial_sample_count = len(data)

data = data.dropna(subset=["text", "label"]).copy()
data["text"] = data["text"].astype(str).str.strip()
data = data[data["text"] != ""].copy()

# Remove duplicates only when both text and language label match.
data = data.drop_duplicates(
    subset=["text", "label"]
).copy()

removed_sample_count = initial_sample_count - len(data)


# Display dataset statistics after cleaning.
print("\nDATA MERGING RESULTS")
print(f"Initial samples: {initial_sample_count}")
print(f"Removed samples: {removed_sample_count}")
print(f"Remaining samples: {len(data)}")

print("\nSample distribution by language:")
print(data["label"].value_counts())

print("\nSample distribution by source and language:")
print(
    data.groupby(["source", "label"])
    .size()
    .unstack(fill_value=0)
)

print("\nFirst five records:")
print(data.head())


# Export the merged dataset for subsequent preprocessing stages.
output_path = base_path.parent / "combined_dataset.csv"

data.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nCombined dataset saved to: {output_path}")
