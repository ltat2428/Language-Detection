import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import FastText
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset


LABEL_LIST = ["vi", "en", "fr", "es", "de", "vi_nonstandard"]


def resolve_root_dir() -> Path:
    """Locate the project root directory containing dataset and models folders."""
    # Walk up from the current working directory so the script works from root, src/
    current = Path.cwd()
    for candidate in [current, *current.parents]:
        if (candidate / "dataset").is_dir() and (
            (candidate / "src").is_dir() or (candidate / "models").is_dir()
        ):
            return candidate
    return current


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_text(text: str) -> List[str]:
    """Split preprocessed text into whitespace-delimited tokens."""
    if not isinstance(text, str):
        return []
    return text.strip().split()


class FastTextVectorizer:
    """Convert token sequences into fixed-dimension FastText embedding arrays with caching."""

    def __init__(self, model_path: Path) -> None:
        self.model = FastText.load(str(model_path))
        self.vector_size = self.model.wv.vector_size
        # Cache computed token vectors in memory to avoid repeated subword lookups across epochs
        self._cache: Dict[str, np.ndarray] = {}

    def get_token_vector(self, token: str) -> np.ndarray:
        """Retrieve or compute the embedding vector for a single token."""
        if token in self._cache:
            return self._cache[token]
        try:
            # FastText synthesizes vectors from character n-grams even for out-of-vocabulary or noisy tokens
            vec = self.model.wv[token].astype(np.float32)
        except KeyError:
            # Fall back to a zero vector if the token contains no known character n-grams
            vec = np.zeros(self.vector_size, dtype=np.float32)
        self._cache[token] = vec
        return vec

    def encode_sequence(self, tokens: List[str], max_len: int) -> np.ndarray:
        """Encode a token list into a 2D array of shape (seq_len, vector_size)."""
        truncated = tokens[:max_len]
        if not truncated:
            # Return a single zero frame so pack_padded_sequence always receives length >= 1
            return np.zeros((1, self.vector_size), dtype=np.float32)
        vectors = [self.get_token_vector(tok) for tok in truncated]
        return np.stack(vectors, axis=0)


class LanguageDataset(Dataset):
    """PyTorch Dataset for sentence-level language identification using FastText vectors."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vectorizer: FastTextVectorizer,
        max_len: int,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.vectorizer = vectorizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        # Convert raw text into a variable-length embedding matrix and keep its true token count
        tokens = tokenize_text(self.texts[idx])
        seq_array = self.vectorizer.encode_sequence(tokens, self.max_len)
        seq_len = seq_array.shape[0]
        return torch.from_numpy(seq_array), seq_len, self.labels[idx]


def collate_batch(
    batch: List[Tuple[torch.Tensor, int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length embedding sequences within a batch."""
    sequences, lengths, labels = zip(*batch)
    batch_size = len(sequences)
    max_seq_len = max(lengths)
    embed_dim = sequences[0].shape[1]

    # Zero-pad all sequences in the batch to match the longest sequence length
    padded = torch.zeros((batch_size, max_seq_len, embed_dim), dtype=torch.float32)
    for i, seq in enumerate(sequences):
        padded[i, : seq.shape[0], :] = seq

    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class BiLSTMLanguageClassifier(nn.Module):
    """Sentence-level Bi-LSTM classifier using masked mean pooling."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_dropout = nn.Dropout(dropout)
        # Bidirectional LSTM reads context left-to-right and right-to-left, doubling output size
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        # Linear head projects pooled Bi-LSTM representation to language class scores
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode token sequence and classify via masked mean pooling."""
        x = self.input_dropout(x)
        # Pack sequences so the LSTM skips trailing padding frames during recurrence
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )

        # Average hidden states only over valid tokens so padding does not dilute sentence representation
        max_len = x.size(1)
        mask = torch.arange(max_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        mask_float = mask.unsqueeze(-1).float()
        pooled = (lstm_out * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.output_dropout(pooled))


def split_train_validation(
    df: pd.DataFrame, val_ratio: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data into train and validation subsets without group leakage."""
    if "split_group_id" in df.columns and df["split_group_id"].notna().all():
        # Group by split_group_id so variants derived from the same source sentence stay in one split
        groups = df["split_group_id"].astype(str)
        labels = df["label"].astype(str)
        n_splits = max(2, round(1.0 / val_ratio))
        try:
            # Prefer stratified group split to keep language proportions balanced across train and val
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            train_idx, val_idx = next(splitter.split(df, labels, groups))
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)
        except ValueError:
            # Fall back to unstratified group split if group sizes prevent balanced folding
            gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            train_idx, val_idx = next(gss.split(df, labels, groups))
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)

    # Random split fallback when split_group_id is unavailable
    val_df = df.sample(frac=val_ratio, random_state=seed)
    train_df = df.drop(val_df.index).reset_index(drop=True)
    return train_df, val_df.reset_index(drop=True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Tuple[float, float, float]:
    """Execute one training or evaluation epoch and return loss, accuracy, and macro F1."""
    # Toggle model mode and gradient tracking depending on whether an optimizer is provided
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, lengths, targets in loader:
            inputs = inputs.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs, lengths)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                # Clip gradient norms to stabilize Bi-LSTM backpropagation
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Weight batch loss by sample count so the final average accounts for partial last batches
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1


def parse_args() -> argparse.Namespace:
    root_dir = resolve_root_dir()
    parser = argparse.ArgumentParser(
        description="Train a Bi-LSTM language identification model using custom FastText embeddings."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=root_dir / "dataset" / "processed" / "train.csv",
        help="Path to the training CSV file.",
    )
    parser.add_argument(
        "--fasttext-model",
        type=Path,
        default=root_dir / "models" / "custom_fasttext.model",
        help="Path to the trained custom FastText model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root_dir / "models",
        help="Directory to save model weights, config, and training logs.",
    )
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Validate required input artifacts before loading data or allocating model memory
    if not args.train_csv.is_file():
        raise FileNotFoundError(f"Training dataset not found: {args.train_csv}")
    if not args.fasttext_model.is_file():
        raise FileNotFoundError(f"FastText model not found: {args.fasttext_model}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load training dataset and filter out missing or whitespace-only rows
    df = pd.read_csv(args.train_csv, encoding="utf-8-sig")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)

    # Build deterministic label mappings preserving canonical LABEL_LIST ordering
    available_labels = sorted(df["label"].unique().tolist())
    labels_ordered = [lbl for lbl in LABEL_LIST if lbl in available_labels]
    for lbl in available_labels:
        if lbl not in labels_ordered:
            labels_ordered.append(lbl)

    label2id = {lbl: idx for idx, lbl in enumerate(labels_ordered)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    # Partition train.csv into training and validation subsets without touching test files
    train_df, val_df = split_train_validation(df, val_ratio=args.val_ratio, seed=args.seed)
    print(
        f"Loaded {len(df)} samples -> Train: {len(train_df)}, Validation: {len(val_df)}"
    )

    vectorizer = FastTextVectorizer(args.fasttext_model)
    print(
        f"Loaded FastText model (vector_size={vectorizer.vector_size}, vocab={len(vectorizer.model.wv)})"
    )

    # Wrap datasets in PyTorch DataLoaders with dynamic sequence padding
    train_dataset = LanguageDataset(
        texts=train_df["text"].tolist(),
        labels=[label2id[lbl] for lbl in train_df["label"]],
        vectorizer=vectorizer,
        max_len=args.max_len,
    )
    val_dataset = LanguageDataset(
        texts=val_df["text"].tolist(),
        labels=[label2id[lbl] for lbl in val_df["label"]],
        vectorizer=vectorizer,
        max_len=args.max_len,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    # Initialize Bi-LSTM classifier, loss function, AdamW optimizer, and LR scheduler
    model = BiLSTMLanguageClassifier(
        input_dim=vectorizer.vector_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=len(label2id),
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    # Halve learning rate when validation Macro F1 stalls for 2 consecutive epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    checkpoint_path = args.output_dir / "bilstm_best.pt"
    log_path = args.output_dir / "bilstm_training_log.csv"
    config_path = args.output_dir / "bilstm_config.json"

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    # Run training loop with best-checkpoint saving and early stopping
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "train_macro_f1": round(train_f1, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": current_lr,
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_without_improvement = 0
            # Save weights alongside label mappings and architecture config for downstream inference
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label2id": label2id,
                    "id2label": id2label,
                    "config": {
                        "input_dim": vectorizer.vector_size,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "num_classes": len(label2id),
                        "dropout": args.dropout,
                        "max_len": args.max_len,
                    },
                    "best_val_macro_f1": best_val_f1,
                },
                checkpoint_path,
            )
            print(f"Saved improved checkpoint to {checkpoint_path} (Val F1: {best_val_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    # Persist per-epoch metrics and final model metadata for reporting and evaluation
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label2id": label2id,
                "id2label": id2label,
                "max_len": args.max_len,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "batch_size": args.batch_size,
                "best_val_macro_f1": round(best_val_f1, 6),
            },
            f,
            indent=2,
        )

    print(f"Training completed. Best validation Macro F1: {best_val_f1:.4f}")
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
