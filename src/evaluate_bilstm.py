"""Evaluate the trained Bi-LSTM language classifier and plot confusion matrices."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from train_bilstm import (
    BiLSTMLanguageClassifier,
    FastTextVectorizer,
    LanguageDataset,
    collate_batch,
    resolve_root_dir,
)

LENGTH_ORDER = ["very_short", "short", "full"]
LENGTH_BIN_MAP = {
    "lt2": "very_short",
    "2-3": "very_short",
    "4-6": "short",
    "7+": "full",
}


def resolve_length_bucket(row: pd.Series) -> str:
    """Map length_type or length_bin into canonical length categories."""
    length_type = str(row.get("length_type", "")).strip()
    if length_type in LENGTH_ORDER:
        return length_type
    length_bin = str(row.get("length_bin", "")).strip()
    return LENGTH_BIN_MAP.get(length_bin, "unknown")


def resolve_subgroup(row: pd.Series) -> str:
    """Extract a clean subgroup name combining data_type and noise_type."""
    noise_type = str(row.get("noise_type", "")).strip()
    if noise_type and noise_type != "nan":
        return noise_type
    data_type = str(row.get("data_type", "")).strip()
    return data_type if data_type and data_type != "nan" else "unknown"


def load_dataset_split(csv_path: Path) -> pd.DataFrame:
    """Load a dataset CSV and filter invalid or empty text rows."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    df["length_bucket"] = df.apply(resolve_length_bucket, axis=1)
    df["subgroup"] = df.apply(resolve_subgroup, axis=1)
    return df


def predict_split(
    model: BiLSTMLanguageClassifier,
    df: pd.DataFrame,
    label2id: Dict[str, int],
    vectorizer: FastTextVectorizer,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched inference and return ground-truth IDs, predicted IDs, and confidences."""
    y_true = np.array([label2id[lbl] for lbl in df["label"]], dtype=np.int64)
    dataset = LanguageDataset(
        texts=df["text"].tolist(),
        labels=y_true.tolist(),
        vectorizer=vectorizer,
        max_len=max_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    preds: List[int] = []
    confidences: List[float] = []
    model.eval()
    with torch.no_grad():
        for inputs, lengths, _ in loader:
            inputs = inputs.to(device)
            lengths = lengths.to(device)
            logits = model(inputs, lengths)
            probs = F.softmax(logits, dim=1)
            batch_conf, batch_pred = probs.max(dim=1)
            preds.extend(batch_pred.cpu().tolist())
            confidences.extend(batch_conf.cpu().tolist())

    return y_true, np.array(preds, dtype=np.int64), np.array(confidences, dtype=np.float32)


def compute_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Accuracy and Macro Precision, Recall, and F1-score."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "samples": int(len(y_true)),
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(macro_f1), 4),
    }


def compute_per_label_table(
    y_true: np.ndarray, y_pred: np.ndarray, labels_ordered: List[str]
) -> pd.DataFrame:
    """Build per-class Precision, Recall, F1-score, and support table."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels_ordered))),
        target_names=labels_ordered,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label in labels_ordered:
        entry = report[label]
        rows.append(
            {
                "label": label,
                "precision": round(float(entry["precision"]), 4),
                "recall": round(float(entry["recall"]), 4),
                "f1_score": round(float(entry["f1-score"]), 4),
                "support": int(entry["support"]),
            }
        )
    return pd.DataFrame(rows)


def compute_grouped_table(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_col: str,
    ordered_values: List[str] = None,
) -> pd.DataFrame:
    """Compute evaluation metrics stratified by a metadata column."""
    values = ordered_values or sorted(df[group_col].unique().tolist())
    rows = []
    for val in values:
        mask = (df[group_col] == val).to_numpy()
        if not mask.any():
            continue
        metrics = compute_summary_metrics(y_true[mask], y_pred[mask])
        rows.append({group_col: val, **metrics})
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    output_path: Path,
    normalize: bool,
) -> None:
    """Render and save a 6x6 confusion matrix heatmap."""
    plt.figure(figsize=(8.5, 7))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(cm.astype(np.float64), row_sums, where=row_sums != 0) * 100.0
        fmt = ".2f"
        title = "Bi-LSTM Confusion Matrix (Row-Normalized %)"
        cbar_label = "Percentage (%)"
    else:
        matrix = cm
        fmt = "d"
        title = "Bi-LSTM Confusion Matrix (Sample Counts)"
        cbar_label = "Sample Count"

    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="#E5E7EB",
        cbar_kws={"label": cbar_label},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, labelpad=8)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def parse_args() -> argparse.Namespace:
    root_dir = resolve_root_dir()
    parser = argparse.ArgumentParser(
        description="Evaluate the Bi-LSTM classifier on train and test splits."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=root_dir / "dataset" / "processed" / "train.csv",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=root_dir / "dataset" / "processed" / "test.csv",
    )
    parser.add_argument(
        "--fasttext-model",
        type=Path,
        default=root_dir / "models" / "custom_fasttext.model",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root_dir / "models" / "bilstm_best.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root_dir / "results",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.train_csv, args.test_csv, args.fasttext_model, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    label2id: Dict[str, int] = checkpoint["label2id"]
    id2label: Dict[int, str] = {int(k): v for k, v in checkpoint["id2label"].items()}
    labels_ordered = [id2label[idx] for idx in range(len(id2label))]

    vectorizer = FastTextVectorizer(args.fasttext_model)
    model = BiLSTMLanguageClassifier(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_df = load_dataset_split(args.train_csv)
    test_df = load_dataset_split(args.test_csv)

    y_train_true, y_train_pred, _ = predict_split(
        model, train_df, label2id, vectorizer, config["max_len"], args.batch_size, device
    )
    y_test_true, y_test_pred, y_test_conf = predict_split(
        model, test_df, label2id, vectorizer, config["max_len"], args.batch_size, device
    )

    overall_df = pd.DataFrame(
        [
            {"split": "train", **compute_summary_metrics(y_train_true, y_train_pred)},
            {"split": "test", **compute_summary_metrics(y_test_true, y_test_pred)},
        ]
    )
    per_label_df = compute_per_label_table(y_test_true, y_test_pred, labels_ordered)
    per_length_df = compute_grouped_table(
        test_df, y_test_true, y_test_pred, "length_bucket", LENGTH_ORDER
    )
    per_subgroup_df = compute_grouped_table(
        test_df, y_test_true, y_test_pred, "subgroup"
    )

    overall_df.to_csv(args.output_dir / "overall_metrics.csv", index=False, encoding="utf-8-sig")
    per_label_df.to_csv(args.output_dir / "per_label_metrics.csv", index=False, encoding="utf-8-sig")
    per_length_df.to_csv(args.output_dir / "per_length_metrics.csv", index=False, encoding="utf-8-sig")
    per_subgroup_df.to_csv(args.output_dir / "per_subgroup_metrics.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(
        y_test_true, y_test_pred, labels=list(range(len(labels_ordered)))
    )
    plot_confusion_matrix(
        cm, labels_ordered, args.output_dir / "confusion_matrix_counts.png", normalize=False
    )
    plot_confusion_matrix(
        cm, labels_ordered, args.output_dir / "confusion_matrix_normalized.png", normalize=True
    )

    misclassified_mask = y_test_true != y_test_pred
    misclassified_df = test_df.loc[
        misclassified_mask,
        ["sample_id", "text", "label", "length_bucket", "data_type", "noise_type"],
    ].copy()
    misclassified_df["true_label"] = misclassified_df.pop("label")
    misclassified_df["pred_label"] = [id2label[idx] for idx in y_test_pred[misclassified_mask]]
    misclassified_df["confidence"] = np.round(y_test_conf[misclassified_mask], 4)
    misclassified_df.to_csv(
        args.output_dir / "misclassified_samples.csv", index=False, encoding="utf-8-sig"
    )

    print("--- OVERALL METRICS ---")
    print(overall_df.to_string(index=False))
    print("\n--- TEST METRICS BY LABEL ---")
    print(per_label_df.to_string(index=False))
    print("\n--- TEST METRICS BY LENGTH ---")
    print(per_length_df.to_string(index=False))
    print("\n--- TEST METRICS BY SUBGROUP ---")
    print(per_subgroup_df.to_string(index=False))
    print(f"\nMisclassified test samples: {len(misclassified_df)} / {len(test_df)}")
    print(f"Saved evaluation outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()