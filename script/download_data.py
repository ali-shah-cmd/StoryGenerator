"""
Download story corpora into data/raw, all in one format:
stories separated by a line containing <|endoftext|>.

Run from D:\\StoryGenerator:
    pip install huggingface_hub datasets
    python script\\download_data.py                      # both sets
    python script\\download_data.py --sets simplestories  # just one
"""
import argparse
import sys
from pathlib import Path

MARK = "<|endoftext|>"


def get_tinystories(raw: Path):
    """TinyStories V2 (GPT-4 only generations). ~2 GB text file."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(
        "roneneldan/TinyStories",
        "TinyStoriesV2-GPT4-train.txt",
        repo_type="dataset",
        local_dir=str(raw),
    )
    print("TinyStoriesV2 ->", p)


def get_simplestories(raw: Path):
    """SimpleStories (>2M stories). Written out as one marker-separated .txt."""
    from datasets import load_dataset
    out = raw / "simplestories.txt"
    if out.exists():
        print("already exists:", out)
        return
    ds = None
    for name in ("SimpleStories/SimpleStories", "lennart-finke/SimpleStories"):
        try:
            ds = load_dataset(name)
            print("loaded", name)
            break
        except Exception as e:  # try the alternate repo id
            print(f"{name} failed: {e}")
    if ds is None:
        sys.exit("Could not load SimpleStories. Check your internet connection / HF access.")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for split in ds.keys():          # train + test; we re-split ourselves later
            for row in ds[split]:
                s = (row.get("story") or "").strip()
                if s:
                    f.write(s + "\n" + MARK + "\n")
                    n += 1
    print(f"SimpleStories: {n:,} stories -> {out}")


SETS = {"tinystories": get_tinystories, "simplestories": get_simplestories}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    a = ap.parse_args()
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    for s in a.sets:
        SETS[s](raw)
    print("done. next: python -m src.data.prepare")