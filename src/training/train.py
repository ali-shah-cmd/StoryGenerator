"""
Pretraining loop for the story LM (bf16, progressive layer stacking, MTP).

Run from D:\\StoryGenerator:
    python -m src.training.train --epochs 3
    python -m src.training.train --tokens 3e8 --micro-batch 8 --accum 4
    python -m src.training.train --resume checkpoints/latest.pt
    python -m src.training.train --no-stack            # train full depth from step 0

Reads data/processed/{train,val}.bin + meta.json (made by src.data.prepare_data).
Writes checkpoints/latest.pt (resumable), step_N.pt, and slm_inference.pt (MTP stripped).
"""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.data.dataset import TokenData
from src.data.story_tokenizer import BOS_ID, load_tokenizer
from src.model.slm import LM_BUDGET, Config, SLM, maybe_grow, stack_schedule


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "tok_emb" not in n else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def lr_at(step, total, peak, warmup, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def parse_stages(s, final_layers):
    stages = [(int(a), float(b)) for a, b in (x.split(":") for x in s.split(","))]
    assert stages[-1][0] == final_layers, f"last stage must equal n_layers ({final_layers})"
    return tuple(stages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--tok-dir", default="tokenizer")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--tokens", type=float, default=0, help="total training tokens (overrides --epochs)")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--regrow-warmup", type=int, default=150, help="LR re-warm steps after each growth")
    ap.add_argument("--stages", default="4:0.25,8:0.30,11:0.45")
    ap.add_argument("--no-stack", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    print(f"device={device} bf16={use_amp}")
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True

    meta = json.load(open(Path(a.data) / "meta.json"))
    cfg = Config(vocab_size=meta["vocab_size"], grad_ckpt=a.grad_ckpt)
    data = TokenData(a.data)
    tok = load_tokenizer(a.tok_dir)

    tokens_per_step = a.micro_batch * a.accum * a.seq_len
    total_tokens = a.tokens or a.epochs * meta["train_tokens"]
    total_steps = int(total_tokens // tokens_per_step)
    schedule = ([(0, cfg.n_layers)] if a.no_stack
                else stack_schedule(total_steps, parse_stages(a.stages, cfg.n_layers)))
    print(f"train tokens in data: {meta['train_tokens']:,} | planned: {int(total_tokens):,} "
          f"| steps: {total_steps:,} | tokens/step: {tokens_per_step:,}")
    print("stack schedule (step, blocks):", schedule)

    step, last_grow, ckpt = 0, 0, None
    if a.resume:
        ckpt = torch.load(a.resume, map_location=device)
        model = SLM(cfg, n_blocks=ckpt["n_blocks"]).to(device)
        model.load_state_dict(ckpt["model"])
        step, last_grow = ckpt["step"], ckpt.get("last_grow", 0)
        print(f"resumed from {a.resume} at step {step} with {model.n_blocks} blocks")
    else:
        model = SLM(cfg, n_blocks=schedule[0][1]).to(device)
    opt = make_optimizer(model, a.lr, a.wd)
    if ckpt is not None:
        opt.load_state_dict(ckpt["opt"])

    assert model.count_params(False) <= LM_BUDGET

    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)

    def autocast():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp)

    def save(name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "n_blocks": model.n_blocks, "cfg": asdict(cfg), "last_grow": last_grow,
                    "args": vars(a)}, ckpt_dir / name)

    @torch.no_grad()
    def evaluate(n=20):
        model.eval()
        tot = 0.0
        for _ in range(n):
            with autocast():
                _, m = model.compute_loss(data.batch("val", a.micro_batch, a.seq_len, device))
            tot += m["main"].item()
        model.train()
        return tot / n

    @torch.no_grad()
    def sample():
        out = model.generate(torch.tensor([[BOS_ID]], device=device), max_new_tokens=150,
                             temperature=0.8, top_k=50)
        model.train()
        return tok.decode(out[0].tolist()[1:])

    model.train()
    t0, tok_count, agg = time.time(), 0, {}
    try:
        while step < total_steps:
            if maybe_grow(model, step, schedule):
                model.to(device)
                opt = make_optimizer(model, a.lr, a.wd)      # new params -> new optimizer
                last_grow = step
                print(f">>> grew to {model.n_blocks} blocks at step {step} "
                      f"({model.count_params(False):,} params)")

            lr = lr_at(step, total_steps, a.lr, a.warmup)
            since = step - last_grow
            if last_grow > 0 and since < a.regrow_warmup:
                lr *= 0.3 + 0.7 * since / a.regrow_warmup
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            for _ in range(a.accum):
                x = data.batch("train", a.micro_batch, a.seq_len, device)
                with autocast():
                    loss, m = model.compute_loss(x)
                (loss / a.accum).backward()
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + v.item() / a.accum
                agg["loss"] = agg.get("loss", 0.0) + loss.item() / a.accum
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            tok_count += tokens_per_step

            if step % a.log_every == 0:
                dt = time.time() - t0
                parts = " ".join(f"{k}={v / a.log_every:.3f}" for k, v in agg.items() if k != "z")
                print(f"step {step}/{total_steps} {parts} gn={gn:.2f} lr={lr:.2e} "
                      f"blocks={model.n_blocks} {tok_count / dt:,.0f} tok/s")
                agg, t0, tok_count = {}, time.time(), 0
            if step % a.eval_every == 0:
                vl = evaluate()
                print(f"== eval step {step}: val loss {vl:.3f} | ppl {math.exp(vl):.2f}")
                print("-- sample --\n" + sample() + "\n------------")
            if step % a.save_every == 0:
                save("latest.pt")
                if step % (a.save_every * 5) == 0:
                    save(f"step_{step}.pt")
    except KeyboardInterrupt:
        print("interrupted, saving...")
        save("latest.pt")
        return

    save("latest.pt")
    torch.save({"model": model.inference_state_dict(), "cfg": asdict(cfg), "n_blocks": model.n_blocks},
               ckpt_dir / "slm_inference.pt")
    print(f"done. inference params: {model.count_params(True):,}  -> {ckpt_dir / 'slm_inference.pt'}")


if __name__ == "__main__":
    main()