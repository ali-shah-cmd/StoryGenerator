"""
Download text datasets into data/raw.

All datasets are saved in a common format:
Each document is followed by <|endoftext|>.

Run from D:\\StoryGenerator:

    pip install huggingface_hub datasets

    python script\\download_data.py
    python script\\download_data.py --sets fineweb_edu --max-docs 0     # full 10BT sample
    python script\\download_data.py --sets tinystories simplestories
    python script\\download_data.py --sets all --max-docs 0

FineWeb-Edu defaults to a limited sample (100k docs). Use --max-docs 0 for all.
The FineWeb-Edu download is resumable: if it stops, run the same command again.
"""

import argparse
import sys
from pathlib import Path

MARK = "<|endoftext|>"


def get_tinystories(raw: Path):
    """TinyStories V2 GPT-4 generated stories."""
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        "roneneldan/TinyStories",
        "TinyStoriesV2-GPT4-train.txt",
        repo_type="dataset",
        local_dir=str(raw),
    )

    print("TinyStoriesV2 ->", p)


def get_simplestories(raw: Path):
    """SimpleStories dataset."""
    from datasets import load_dataset

    out = raw / "simplestories.txt"

    if out.exists():
        print("already exists:", out)
        return

    ds = None

    for name in (
        "SimpleStories/SimpleStories",
        "lennart-finke/SimpleStories",
    ):
        try:
            ds = load_dataset(name)
            print("loaded", name)
            break
        except Exception as e:
            print(f"{name} failed: {e}")

    if ds is None:
        sys.exit("Could not load SimpleStories.")

    n = 0

    with open(out, "w", encoding="utf-8") as f:
        for split in ds.keys():
            for row in ds[split]:
                s = (row.get("story") or "").strip()

                if s:
                    f.write(s + "\n" + MARK + "\n")
                    n += 1

    print(f"SimpleStories: {n:,} stories -> {out}")


def get_fineweb_edu(raw: Path, max_docs: int):
    """
    FineWeb-Edu sample-10BT, streamed to disk (never fully in RAM).

    - Writes to fineweb_edu.txt.part and renames to fineweb_edu.txt only when
      finished, so a crash can never leave a half-finished file that looks complete.
    - Resumable: on re-run it counts the finished documents in the .part file,
      cuts off any half-written last document, and skips ahead in the stream.

    max_docs = total number of documents wanted (0 = all of them).
    """
    from datasets import load_dataset

    out = raw / "fineweb_edu.txt"
    part = raw / "fineweb_edu.txt.part"

    if out.exists():
        print("already exists:", out)
        return

    # ---- resume: count complete documents already in the .part file ----
    done, keep_bytes = 0, 0
    if part.exists():
        pos = 0
        marker = MARK.encode()
        with open(part, "rb") as f:
            for line in f:
                pos += len(line)
                if line.strip() == marker:
                    done += 1
                    keep_bytes = pos  # end of the last COMPLETE document
        with open(part, "r+b") as f:
            f.truncate(keep_bytes)  # drop any half-written document
        print(f"Resuming: {done:,} documents already saved")

    if max_docs > 0 and done >= max_docs:
        part.rename(out)
        print(f"FineWeb-Edu: {done:,} documents -> {out}")
        return

    print("Loading FineWeb-Edu in streaming mode...")

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    if done:
        ds = ds.skip(done)  # jump past documents we already have

    n = done

    # newline="\n" stops Windows from turning \n into \r\n (keeps the file smaller
    # and makes the byte counting above exact)
    with open(part, "a", encoding="utf-8", newline="\n") as f:
        for row in ds:
            text = (row.get("text") or "").strip()

            if not text:
                continue

            f.write(text + "\n" + MARK + "\n")
            n += 1

            if n % 10000 == 0:
                print(f"FineWeb-Edu: {n:,} documents")

            if max_docs > 0 and n >= max_docs:
                break

    part.rename(out)
    print(f"FineWeb-Edu: {n:,} documents -> {out}")


SETS = {
    "tinystories": get_tinystories,
    "simplestories": get_simplestories,
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--raw",
        default="data/raw",
    )

    ap.add_argument(
        "--sets",
        nargs="+",
        default=["tinystories", "simplestories"],
        choices=["tinystories", "simplestories", "fineweb_edu", "all"],
    )

    ap.add_argument(
        "--max-docs",
        type=int,
        default=100000,
        help="Maximum FineWeb-Edu documents. Use 0 for all (~9.7M).",
    )

    a = ap.parse_args()

    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)

    selected = a.sets

    if "all" in selected:
        selected = ["tinystories", "simplestories", "fineweb_edu"]

    for name in selected:
        if name == "fineweb_edu":
            get_fineweb_edu(raw, a.max_docs)
        else:
            SETS[name](raw)

    print("Download complete.")
    print("Next: python -m src.data.prepare")