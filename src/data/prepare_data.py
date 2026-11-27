"""
Clean -> dedupe -> shuffle -> train tokenizer -> encode to uint16 .bin files.

Run from D:\\StoryGenerator (after script\\download_data.py):
    pip install tokenizers numpy
    python -m src.data.prepare
    python -m src.data.prepare --max-stories 50000     # quick smoke test

Outputs:
    data/processed/stories.txt   cleaned, shuffled stories (marker-separated)
    tokenizer/tokenizer.json     4096-token byte-level BPE
    data/processed/train.bin     uint16 token stream  (<bos> story <eos> ...)
    data/processed/val.bin       held-out stream (hash-based split, ~0.5%)
    data/processed/meta.json
"""
import argparse
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

from src.data.story_tokenizer import (BOS_ID, EOS_ID, VOCAB_SIZE, load_tokenizer,
                                sanity_check, train as train_tokenizer)

MARK = "<|endoftext|>"
_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": " - ", "\u2026": "...", "\u00a0": " ",
})


def clean(t):
    """ASCII-only (TTS-friendly), normalised whitespace."""
    t = t.translate(_MAP)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(l.strip() for l in t.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def read_file(path):
    buf = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.strip() == MARK:
                if buf:
                    yield "".join(buf)
                buf = []
            else:
                buf.append(line)
    if buf:
        yield "".join(buf)


def interleave(gens, seed):
    """Randomly mix several generators so the head of the output is a fair blend."""
    rng, gens = random.Random(seed), list(gens)
    while gens:
        g = rng.choice(gens)
        try:
            yield next(g)
        except StopIteration:
            gens.remove(g)


def shuffled(it, buf_size, seed):
    rng, buf = random.Random(seed), []
    for x in it:
        if len(buf) < buf_size:
            buf.append(x)
        else:
            i = rng.randrange(buf_size)
            yield buf[i]
            buf[i] = x
    rng.shuffle(buf)
    yield from buf


# ------------------------------------------------------------------ stage A
def stage_clean(a, stories_path):
    files = sorted(Path(a.raw).glob("*.txt"))
    if not files:
        raise SystemExit(f"no .txt files in {a.raw}; run script\\download_data.py first")
    print("sources:", [f.name for f in files])
    seen, stats = set(), {"read": 0, "filtered": 0, "dups": 0}

    def cleaned():
        for t in interleave([read_file(f) for f in files], a.seed):
            stats["read"] += 1
            t = clean(t)
            w = len(t.split())
            if w < a.min_words or w > a.max_words:
                stats["filtered"] += 1
                continue
            h = int.from_bytes(hashlib.md5(t.encode()).digest()[:8], "little")
            if h in seen:
                stats["dups"] += 1
                continue
            seen.add(h)
            yield t

    n = 0
    with open(stories_path, "w", encoding="utf-8") as f:
        for t in shuffled(cleaned(), 200_000, a.seed):
            f.write(t + "\n" + MARK + "\n")
            n += 1
            if n % 200_000 == 0:
                print(f"  {n:,} stories written")
            if a.max_stories and n >= a.max_stories:
                break
    print(f"kept {n:,} | {stats}")


# ------------------------------------------------------------------ stage B
def stage_tokenizer(a, stories_path):
    tok_file = Path(a.tok_dir) / "tokenizer.json"
    if tok_file.exists() and not a.retrain_tokenizer:
        print("tokenizer exists, skipping (use --retrain-tokenizer to redo)")
        return
    corpus = Path(a.out) / "tokenizer_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i, t in enumerate(read_file(stories_path)):
            if i >= a.tok_stories:
                break
            f.write(t + "\n" + MARK + "\n")
    tok = train_tokenizer(str(corpus), a.tok_dir, a.vocab)
    sanity_check(tok, str(corpus))
    corpus.unlink()


# ------------------------------------------------------------------ stage C
def stage_encode(a, stories_path):
    tok = load_tokenizer(a.tok_dir)
    vocab = tok.get_vocab_size()
    assert vocab <= 65535, "uint16 cannot hold this vocab"
    out = Path(a.out)
    files = {"train": open(out / "train.bin", "wb"), "val": open(out / "val.bin", "wb")}
    toks, stories = {"train": 0, "val": 0}, {"train": 0, "val": 0}
    thresh = int(a.val_frac * 10_000)

    def flush(batch):
        buckets = {"train": [], "val": []}
        for t, e in zip(batch, tok.encode_batch(batch)):
            h = int.from_bytes(hashlib.md5(t.encode()).digest()[8:12], "little") % 10_000
            s = "val" if h < thresh else "train"
            buckets[s].append(BOS_ID)
            buckets[s].extend(e.ids)
            buckets[s].append(EOS_ID)
            stories[s] += 1
        for s, ids in buckets.items():
            if ids:
                np.asarray(ids, dtype=np.uint16).tofile(files[s])
                toks[s] += len(ids)

    batch, t0, n = [], time.time(), 0
    for t in read_file(stories_path):
        batch.append(t)
        n += 1
        if len(batch) == a.encode_batch:
            flush(batch)
            batch = []
            print(f"  {n:,} stories | {sum(toks.values()):,} tokens | {time.time() - t0:.0f}s")
    if batch:
        flush(batch)
    for f in files.values():
        f.close()

    meta = {"vocab_size": vocab, "bos_id": BOS_ID, "eos_id": EOS_ID,
            "train_tokens": toks["train"], "val_tokens": toks["val"],
            "train_stories": stories["train"], "val_stories": stories["val"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if vocab != VOCAB_SIZE:
        print(f"WARNING: vocab {vocab} != {VOCAB_SIZE}; update Config.vocab_size (multiple of 16)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--tok-dir", default="tokenizer")
    ap.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    ap.add_argument("--tok-stories", type=int, default=300_000, help="stories used to train the tokenizer")
    ap.add_argument("--max-stories", type=int, default=0, help="0 = all (use e.g. 50000 for a smoke test)")
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--max-words", type=int, default=1800)
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--encode-batch", type=int, default=5_000,
                    help="documents encoded per batch (lower = less RAM; FineWeb docs are long)")
    ap.add_argument("--force", action="store_true", help="redo the cleaning stage")
    ap.add_argument("--retrain-tokenizer", action="store_true")
    a = ap.parse_args()

    Path(a.out).mkdir(parents=True, exist_ok=True)
    stories_path = Path(a.out) / "stories.txt"
    if stories_path.exists() and not a.force:
        print("stories.txt exists, skipping clean stage (use --force to redo)")
    else:
        stage_clean(a, stories_path)
    stage_tokenizer(a, stories_path)
    stage_encode(a, stories_path)