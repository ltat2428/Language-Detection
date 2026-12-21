
from pathlib import Path
import pandas as pd

from preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "processed_data"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = [
    "monolingual_multilength.csv",
    "noisy_vi.csv",
    "codeswitching.csv"
]


def process_dataset(filename):
    df = pd.read_csv(BASE_DIR / filename, encoding="utf-8-sig")

    if filename == "codeswitching.csv":
        cleaned_rows = []

        for _, row in df.iterrows():
            if pd.isna(row["text"]) or pd.isna(row["token_labels"]):
                continue

            tokens = str(row["text"]).split()
            labels = str(row["token_labels"]).split()

            if len(tokens) != len(labels):
                raise ValueError(f"Token-label mismatch in row {_}")

            pairs = [
                (clean_text(token), label)
                for token, label in zip(tokens, labels)
            ]
            pairs = [
                (token, label)
                for token, label in pairs
                if token and len(token.split()) == 1
            ]

            if pairs:
                row["text"] = " ".join(token for token, _ in pairs)
                row["token_labels"] = " ".join(label for _, label in pairs)
                cleaned_rows.append(row)

        df = pd.DataFrame(cleaned_rows, columns=df.columns)

    else:
        df["text"] = df["text"].apply(clean_text)
        df = df[df["text"] != ""]

    df = df.drop_duplicates().reset_index(drop=True)

    output_name = filename.replace(".csv", "_cleaned.csv")
    df.to_csv(OUTPUT_DIR / output_name, index=False, encoding="utf-8-sig")

    print(f"{output_name}: {len(df)} rows")


for file in FILES:
    process_dataset(file)

print("Preprocessing completed.")
