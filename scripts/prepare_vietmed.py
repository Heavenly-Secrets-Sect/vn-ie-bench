"""VietMed-NER parquet to text-only JSONL (needs pyarrow). The audio column is never read.

    python3 scripts/prepare_vietmed.py --out data/vietmed-ner --parquet-dir <folder with train/validation/test parquet>
    python3 scripts/prepare_vietmed.py --out /tmp/VietMed-NER --download        # pinned revision from Hugging Face

The output is checked against the SHA-256 of the files used in the pilot, so every session trains on the same bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO, REVISION = "leduckhai/VietMed-NER", "e3d0393c733858402a7c04228f45d351d2ce6d8f"
SPLITS = {"train": "train", "dev": "validation", "test": "test"}
SHA256 = {
    "train": "44332ec45225f2edb79a6e4a2af8c5f12b0d96fb07286cf4b7f164b54c7459fa",
    "dev": "38f2dd97c3851c47f3e288411b7d262fd94dfb25cd2e4066fde34c9cd02e9d4f",
    "test": "ecd99912e181cbabd1d72d413d5ef8510cf5589945ba9045e58c56d8c1fa4b04",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parquet-dir")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if bool(a.parquet_dir) == a.download:
        ap.error("give exactly one of --parquet-dir and --download")
    import pyarrow.parquet as pq
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in SPLITS.items():
        if a.download:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(REPO, f"data/{name}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
        else:
            src = Path(a.parquet_dir) / f"{name}.parquet"
        rows = pq.read_table(src, columns=["words", "labels"]).to_pylist()
        body = "".join(json.dumps({"words": r["words"], "labels": r["labels"]}, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        if digest != SHA256.get(split):
            raise SystemExit(f"{split}: sha256 {digest}, expected {SHA256.get(split)}")
        tmp = out / f"{split}.jsonl.tmp"
        tmp.write_bytes(body)
        tmp.rename(out / f"{split}.jsonl")
        print(f"{split}: {len(rows)} sentences, sha256 {digest}", flush=True)


if __name__ == "__main__":
    main()
