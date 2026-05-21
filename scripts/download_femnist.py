"""
Download flwrlabs/femnist from HuggingFace and save as parquet
to the path the existing FemnistLoader expects.

Usage:
    .venv\Scripts\python.exe scripts\download_femnist.py
"""
from __future__ import annotations

import sys
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "dataset" / "femnist"

def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: run:  pip install datasets huggingface_hub")
        sys.exit(1)

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    parquet_out = OUTPUT_PATH / "train-00000-of-00001.parquet"

    if parquet_out.exists():
        print(f"Already exists: {parquet_out}  ({parquet_out.stat().st_size // 1024} KB)")
        return

    print("Downloading flwrlabs/femnist from HuggingFace …")
    ds = load_dataset("flwrlabs/femnist", split="train")

    print(f"Downloaded {len(ds):,} samples.  Columns: {ds.column_names}")
    print(f"Saving to {parquet_out} …")
    ds.to_parquet(str(parquet_out))

    size_mb = parquet_out.stat().st_size / 1_048_576
    print(f"Done! Saved {size_mb:.1f} MB  →  {parquet_out}")

if __name__ == "__main__":
    main()
