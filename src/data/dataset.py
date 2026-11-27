"""
Memory-mapped token loader. Serves (B, T+1) windows, which is exactly what
SLM.compute_loss(tokens) expects.

    from src.data.dataset import TokenData
    data = TokenData("data/processed")
    tokens = data.batch("train", batch_size=32, seq_len=cfg.max_seq, device="cuda")
    loss, metrics = model.compute_loss(tokens)

Windows start at random offsets and may span story boundaries (stories are packed
as <bos> story <eos> back-to-back), so the model also sees multi-story 2k contexts.
"""
from pathlib import Path

import numpy as np
import torch


class TokenData:
    def __init__(self, data_dir="data/processed"):
        d = Path(data_dir)
        self.train = np.memmap(d / "train.bin", dtype=np.uint16, mode="r")
        self.val = np.memmap(d / "val.bin", dtype=np.uint16, mode="r")

    def batch(self, split, batch_size, seq_len, device="cpu", generator=None):
        data = self.train if split == "train" else self.val
        ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator).tolist()
        x = torch.from_numpy(np.stack([data[i:i + seq_len + 1] for i in ix]).astype(np.int64))
        if str(device).startswith("cuda"):
            return x.pin_memory().to(device, non_blocking=True)
        return x.to(device)


if __name__ == "__main__":
    from src.data.story_tokenizer import load_tokenizer
    d = TokenData()
    print(f"train tokens: {len(d.train):,} | val tokens: {len(d.val):,}")
    x = d.batch("train", 2, 256)
    print("batch shape:", tuple(x.shape))
    print(load_tokenizer().decode(x[0].tolist()[:200]))
