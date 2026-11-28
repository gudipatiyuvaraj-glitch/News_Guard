import argparse
import os
import zipfile
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

LIAR_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"

LIAR_LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 1,
    "barely-true": 0,
    "false": 0,
    "pants-fire": 0,
}


def load_liar(raw_dir: str) -> pd.DataFrame:
    zip_path = os.path.join(raw_dir, "liar_dataset.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading LIAR dataset from {LIAR_URL}...")
        urllib.request.urlretrieve(LIAR_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    cols = [
        "id", "label_raw", "text", "subject", "speaker", "job",
        "state", "party", "barely_true_ct", "false_ct", "half_true_ct",
        "mostly_true_ct", "pants_fire_ct", "context"
    ]
    dfs = []
    for split in ["train.tsv", "valid.tsv", "test.tsv"]:
        path = os.path.join(raw_dir, split)
        dfs.append(pd.read_csv(path, sep="\t", header=None, names=cols))
    df = pd.concat(dfs, ignore_index=True)
    df["label"] = df["label_raw"].map(LIAR_LABEL_MAP)
    return df[["text", "label"]].dropna()


def load_isot(fake_csv: str, true_csv: str) -> pd.DataFrame:
    fake_df = pd.read_csv(fake_csv)
    true_df = pd.read_csv(true_csv)
    fake_df["text"] = fake_df.get("title", "").fillna("") + " " + fake_df.get("text", "").fillna("")
    true_df["text"] = true_df.get("title", "").fillna("") + " " + true_df.get("text", "").fillna("")
    fake_df["label"] = 0
    true_df["label"] = 1
    return pd.concat([fake_df[["text", "label"]], true_df[["text", "label"]]], ignore_index=True)


def load_csv(csv_path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must contain '{text_col}' and '{label_col}'. Found: {list(df.columns)}")
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df = df.dropna(subset=["text", "label"]).copy()

    if df["label"].dtype == object or str(df["label"].dtype) == "str":
        df["label"] = (
            df["label"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"real": 1, "true": 1, "1": 1, "fake": 0, "false": 0, "0": 0})
        )
    df["label"] = df["label"].astype(int)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["csv", "isot", "liar"], default="csv")
    parser.add_argument("--csv-path", default="data/raw/news.csv")
    parser.add_argument("--fake-csv", default="data/raw/Fake.csv")
    parser.add_argument("--true-csv", default="data/raw/True.csv")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.source == "liar":
        df = load_liar("data/raw")
    elif args.source == "isot":
        df = load_isot(args.fake_csv, args.true_csv)
    else:
        df = load_csv(args.csv_path, args.text_col, args.label_col)

    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 10].drop_duplicates(subset=["text"]).reset_index(drop=True)

    if len(df) < 5000:
        raise ValueError(f"Dataset has {len(df)} samples; constraint requires >= 5,000 samples.")

    if args.max_samples and len(df) > args.max_samples:
        df, _ = train_test_split(
            df, train_size=args.max_samples, stratify=df["label"], random_state=42
        )
        df = df.reset_index(drop=True)

    print(f"Total clean samples: {len(df)}")
    print("Class balance:\n", df["label"].value_counts(normalize=True))

    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
    )

    train_df.to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(args.out_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(args.out_dir, "test.csv"), index=False)
    print(f"Saved splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")


if __name__ == "__main__":
    main()
