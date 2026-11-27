"""
Train / load the 4096-token byte-level BPE tokenizer for the story LM.

Usage (from D:\\StoryGenerator):
    pip install tokenizers
    python -m src.data.tokenizer --input data\\stories.txt --out tokenizer
    python -m src.data.tokenizer --input data\\train.jsonl --text-field text --out tokenizer

Input may be a file or a directory of .txt / .jsonl files.
  .txt  : stories separated by a line containing <|endoftext|> (TinyStories format),
          otherwise by blank lines
  .jsonl: one JSON object per line, text taken from --text-field

Special IDs are fixed so the model/data code can rely on them:
    0 <pad>   1 <bos>   2 <eos>   3 <sep>
"""
import argparse
import json
import os
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<pad>", "<bos>", "<eos>", "<sep>"]
PAD_ID, BOS_ID, EOS_ID, SEP_ID = 0, 1, 2, 3
VOCAB_SIZE = 4096  # must equal Config.vocab_size and be a multiple of 16 (FP8)


def _files(path):
    p = Path(path)
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix in (".txt", ".jsonl"))
    return [p]


def iter_texts(path, text_field="text", max_chars=20_000):
    for f in _files(path):
        if f.suffix == ".jsonl":
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        t = json.loads(line).get(text_field)
                        if t:
                            yield t
        else:
            buf, size = [], 0
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if s == "<|endoftext|>" or (s == "" and size > 0 and not _has_marker):
                        if buf:
                            yield "\n".join(buf)
                        buf, size = [], 0
                        continue
                    buf.append(line.rstrip("\n"))
                    size += len(line)
                    if size > max_chars:
                        yield "\n".join(buf)
                        buf, size = [], 0
            if buf:
                yield "\n".join(buf)


# stories in TinyStories-style files contain blank lines inside a story only when the
# file uses <|endoftext|>; if you use that format, blank lines must NOT split stories.
_has_marker = True


def train(inp, out_dir, vocab_size=VOCAB_SIZE, text_field="text", use_blank_split=False):
    global _has_marker
    _has_marker = not use_blank_split
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,                       # get IDs 0..3 in this order
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(iter_texts(inp, text_field), trainer=trainer)

    assert [tok.token_to_id(s) for s in SPECIALS] == [0, 1, 2, 3], "special IDs moved"
    n = tok.get_vocab_size()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tokenizer.json")
    tok.save(path)
    print(f"saved {path} | vocab size = {n}")
    if n != vocab_size:
        print(f"WARNING: got {n}, wanted {vocab_size}. Corpus too small? "
              f"Set Config.vocab_size to {n} (must be a multiple of 16).")
    return tok


def load_tokenizer(out_dir="tokenizer"):
    return Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))


def sanity_check(tok, inp, text_field="text", n_samples=2000):
    """Round-trip test + tokens-per-word on a sample of the corpus."""
    words = toks = bad = 0
    for i, t in enumerate(iter_texts(inp, text_field)):
        if i >= n_samples:
            break
        ids = tok.encode(t).ids
        if tok.decode(ids) != t:
            bad += 1
        words += len(t.split())
        toks += len(ids)
    print(f"round-trip failures: {bad}/{min(n_samples, i + 1)}")
    print(f"tokens per word    : {toks / max(words, 1):.3f}  "
          f"(~{2048 / (toks / max(words, 1)):.0f} words fit in a 2048 context)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="tokenizer")
    ap.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--blank-line-split", action="store_true",
                    help="treat blank lines as story boundaries (only if no <|endoftext|> markers)")
    a = ap.parse_args()
    tk = train(a.input, a.out, a.vocab, a.text_field, a.blank_line_split)
    sanity_check(tk, a.input, a.text_field)
