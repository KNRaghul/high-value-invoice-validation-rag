"""Download SROIE and keep only the labels and the provided OCR text.

Source: https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE (CC-BY-4.0, per the mirror's
LICENSE/NOTICE; original: ICDAR 2019 SROIE, Huang et al.). The parquet files (510 MB, mostly
images) are downloaded to a temporary folder, reduced to {key, split, entities, words}, and
deleted. Images are never decoded or kept.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from invoice_rag.config import Settings

SPLITS = {"train": "data/train-00000-of-00001.parquet", "test": "data/test-00000-of-00001.parquet"}


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=settings.raw_jsonl)
    args = parser.parse_args()
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    part = out.with_name(out.name + ".part")  # replaces `out` only once every split is written
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, part.open("w", encoding="utf-8") as f:
        for split, filename in SPLITS.items():
            path = hf_hub_download(
                settings.dataset_repo,
                filename,
                repo_type="dataset",
                revision=settings.dataset_revision,
                local_dir=tmp,
                cache_dir=tmp,
            )
            for row in pq.read_table(path, columns=["key", "entities", "words"]).to_pylist():
                f.write(json.dumps({"split": split, **row}, ensure_ascii=False) + "\n")
                count += 1
            print(f"{split}: {filename} read ({Path(path).stat().st_size / 1e6:.1f} MB parquet)")
    part.replace(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {count} records to {out} ({out.stat().st_size / 1e6:.2f} MB), sha256={digest}")
    print(f"temporary parquet folder removed: {not Path(tmp).exists()}")


if __name__ == "__main__":
    main()
