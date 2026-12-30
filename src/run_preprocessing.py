
from pathlib import Path
import pandas as pd

from preprocess import clean_text


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset" / "processed"

FILES = [
    "monolingual_multilength.csv",
    "noisy_vi.csv",
    "codeswitching.csv"
]


def process_dataset(filename):
    df = pd.read_csv(DATA_DIR / filename, encoding="utf-8-sig")

    df["text"] = df["text"].fillna("").astype(str).apply(clean_text)
    df = df[df["text"] != ""]

    df = df.drop_duplicates().reset_index(drop=True)

    output_name = filename.replace(".csv", "_cleaned.csv")
    df.to_csv(DATA_DIR / output_name, index=False, encoding="utf-8-sig")

    print(f"{output_name}: {len(df)} rows")


for file in FILES:
    process_dataset(file)

print("Preprocessing completed.")
