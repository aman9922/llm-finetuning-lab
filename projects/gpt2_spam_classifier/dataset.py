"""UCI SMS Spam Collection: download, balance, and a padded SpamDataset."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

# Allow importing ft_utils when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

PRIMARY_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
BACKUP_URL = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms_spam_collection.zip"


def download_and_extract(data_dir: str | Path = "data") -> Path:
    """Download + unzip the SMS Spam Collection. Returns the TSV path."""
    from ft_utils.download import download_file

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "sms_spam_collection.zip"
    extracted = data_dir / "SMSSpamCollection.tsv"
    if extracted.exists():
        return extracted

    download_file(PRIMARY_URL, zip_path, backup_url=BACKUP_URL)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    # The archive ships the data as "SMSSpamCollection" (no extension).
    raw = data_dir / "SMSSpamCollection"
    if raw.exists():
        raw.rename(extracted)
    return extracted


def load_balanced_dataframe(tsv_path: str | Path):
    """Load the TSV and downsample 'ham' to balance the two classes."""
    import pandas as pd

    df = pd.read_csv(tsv_path, sep="\t", header=None, names=["label", "text"])
    n_spam = int((df["label"] == "spam").sum())
    ham = df[df["label"] == "ham"].sample(n_spam, random_state=42)
    spam = df[df["label"] == "spam"]
    balanced = pd.concat([ham, spam]).sample(frac=1, random_state=42).reset_index(drop=True)
    balanced["label"] = balanced["label"].map({"ham": 0, "spam": 1})
    return balanced


def split_dataframe(df, train_frac: float = 0.7, val_frac: float = 0.1):
    """Return (train, val, test) dataframes."""
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return (
        df.iloc[:n_train],
        df.iloc[n_train:n_train + n_val],
        df.iloc[n_train + n_val:],
    )


def make_spam_dataset(dataframe, tokenizer, max_length=None, pad_token_id: int = 50256):
    """Build a torch ``Dataset`` of (token_ids, label) padded to ``max_length``."""
    import torch
    from torch.utils.data import Dataset

    class SpamDataset(Dataset):
        def __init__(self, df, tok, max_len, pad_id):
            self.encoded = [tok.encode(t) for t in df["text"].tolist()]
            self.labels = df["label"].tolist()
            self.max_length = max_len or max(len(e) for e in self.encoded)
            # Truncate then right-pad to a uniform length.
            self.encoded = [
                e[: self.max_length] + [pad_id] * (self.max_length - len(e[: self.max_length]))
                for e in self.encoded
            ]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return (
                torch.tensor(self.encoded[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long),
            )

    return SpamDataset(dataframe, tokenizer, max_length, pad_token_id)
