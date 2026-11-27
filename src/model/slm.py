"""
SLM v2 - story-generator language model (no PLE).

Budget: TTS = 4,917,195 params  ->  LM must stay <= 14,000,000 - 4,917,195 = 9,082,805.

Components
----------
Architecture : RMSNorm (pre-norm), GQA, QK-norm, RoPE, SwiGLU, tied embeddings,
               logit soft-capping, optional block-wise layer sharing (layer_repeat)
Training     : Multi-Token Prediction (lightweight, shared lm_head, training-only),
               z-loss, progressive layer stacking (grow()), gradient checkpointing
Inference    : KV-cache generate() with top-k / top-p, inference_state_dict() that
               drops the MTP heads
Quant-ready  : all dims are multiples of 16 (FP8 matmul requirement)
"""
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TTS_PARAMS = 4_917_195
TOTAL_BUDGET = 14_000_000
LM_BUDGET = TOTAL_BUDGET - TTS_PARAMS  # 9,082,805


@dataclass
class Config:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 11          # FINAL number of unique blocks (progressive stacking grows to this)
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 64          # n_heads * head_dim == d_model
    ffn_dim: int = 640
    max_seq: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    layer_repeat: int = 1       # >1: each unique block is applied this many times (weight sharing)
    logit_softcap: float = 30.0  # 0 disables
    z_loss: float = 1e-4

    mtp_depth: int = 2          # extra future tokens predicted during training (0 disables)
    mtp_weight: float = 0.3     # weight of depth-1 MTP loss
    mtp_decay: float = 0.5      # depth k weight = mtp_weight * mtp_decay**(k-1)

    grad_ckpt: bool = False


# ----------------------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


def build_rope(max_seq, head_dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq).float(), inv_freq)
    angles = torch.cat([angles, angles], dim=1)
    return angles.cos(), angles.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        c = self.cfg
        q = self.q_proj(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        past = 0
        if cache is not None:                       # KV cache stores un-repeated K/V
            if "k" in cache:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        g = c.n_heads // c.n_kv_heads
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)

        if past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k, v)
        else:                                       # chunked prefill with existing cache
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, T, c.n_heads * c.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MTPModule(nn.Module):
    """Lightweight MTP head: fuse previous hidden state with the embedding of the
    next token, then reuse the shared final_norm + (tied) lm_head. Training-only."""

    def __init__(self, cfg):
        super().__init__()
        self.h_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.e_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, h, e):
        return h + self.proj(torch.cat([self.h_norm(h), self.e_norm(e)], dim=-1))


# ----------------------------------------------------------------------------- model
class SLM(nn.Module):
    def __init__(self, cfg, n_blocks=None):
        """n_blocks < cfg.n_layers => start small for progressive layer stacking."""
        super().__init__()
        assert cfg.n_heads * cfg.head_dim == cfg.d_model
        assert cfg.n_heads % cfg.n_kv_heads == 0
        for name in ("d_model", "ffn_dim", "vocab_size"):
            assert getattr(cfg, name) % 16 == 0, f"{name} must be a multiple of 16 (FP8)"
        self.cfg = cfg
        n = n_blocks or cfg.n_layers

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(cfg.mtp_depth)])

        cos, sin = build_rope(cfg.max_seq, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # residual-branch scaling uses the FINAL depth so stages share one init scale
        scale = 0.02 / math.sqrt(2 * cfg.n_layers * cfg.layer_repeat)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, 0.0, scale)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def n_blocks(self):
        return len(self.blocks)

    # ---- trunk / head
    def _trunk(self, ids, caches=None, pos=0):
        T = ids.shape[1]
        assert pos + T <= self.cfg.max_seq, "sequence exceeds max_seq"
        x = self.tok_emb(ids)
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        li = 0
        for blk in self.blocks:
            for _ in range(self.cfg.layer_repeat):
                c = caches[li] if caches is not None else None
                if self.training and self.cfg.grad_ckpt and c is None:
                    x = checkpoint(blk, x, cos, sin, use_reentrant=False)
                else:
                    x = blk(x, cos, sin, c)
                li += 1
        return x

    def _logits(self, h):
        logits = self.lm_head(self.final_norm(h))
        cap = self.cfg.logit_softcap
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(self, ids, caches=None, pos=0, last_only=False):
        h = self._trunk(ids, caches, pos)
        if last_only:
            h = h[:, -1:]
        return self._logits(h)

    # ---- training loss (main + MTP + z-loss)
    def compute_loss(self, tokens):
        """tokens: LongTensor (B, T+1). Returns (total_loss, metrics dict)."""
        cfg = self.cfg
        V = cfg.vocab_size
        inp, tgt = tokens[:, :-1], tokens[:, 1:]
        T = inp.shape[1]

        h = self._trunk(inp)
        logits = self._logits(h).float()
        main = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        total = main + cfg.z_loss * z
        metrics = {"main": main.detach(), "z": z.detach()}

        if self.training and cfg.mtp_depth > 0:
            h_prev = h
            for k, mod in enumerate(self.mtp, start=1):
                if T - k < 1:
                    break
                e = self.tok_emb(tokens[:, k:T])               # token at t+k
                h_prev = mod(h_prev[:, :T - k], e)
                lg = self._logits(h_prev).float()
                l = F.cross_entropy(lg.reshape(-1, V), tokens[:, k + 1:T + 1].reshape(-1))
                total = total + cfg.mtp_weight * (cfg.mtp_decay ** (k - 1)) * l
                metrics[f"mtp{k}"] = l.detach()
        return total, metrics

    # ---- progressive layer stacking
    @torch.no_grad()
    def grow(self, new_n, mode="midas", function_preserving=True):
        """Grow the number of unique blocks by duplicating trained ones.
        mode 'midas': interleaved duplication (0,0,1,1,2,2,...)
        mode 'stack': whole-stack repeat (0,1,2,0,1,2,...)
        function_preserving: zero o_proj/down_proj of the NEW copies, so the grown
        network computes exactly the same function at the moment of growth.
        NOTE: rebuild the optimizer after calling this (parameters are new objects)."""
        old = self.n_blocks
        assert new_n > old, "new_n must exceed current block count"
        assert new_n <= self.cfg.n_layers, "cannot exceed cfg.n_layers"
        if mode == "midas":
            src = [min(old - 1, i * old // new_n) for i in range(new_n)]
        elif mode == "stack":
            src = [i % old for i in range(new_n)]
        else:
            raise ValueError(mode)
        seen, blocks = set(), []
        for s in src:
            b = copy.deepcopy(self.blocks[s])
            if s in seen and function_preserving:
                b.attn.o_proj.weight.zero_()
                b.ffn.down_proj.weight.zero_()
            seen.add(s)
            blocks.append(b)
        self.blocks = nn.ModuleList(blocks)
        return self

    # ---- export / accounting
    def count_params(self, inference_only=True):
        return sum(p.numel() for n, p in self.named_parameters()
                   if not (inference_only and n.startswith("mtp.")))

    def inference_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("mtp.")}

    # ---- generation
    @torch.no_grad()
    def generate(self, ids, max_new_tokens=512, temperature=0.8, top_k=50, top_p=0.95, eos_id=None):
        self.eval()
        caches = [{} for _ in range(self.n_blocks * self.cfg.layer_repeat)]
        logits = self(ids, caches=caches, pos=0, last_only=True)
        pos, out = ids.shape[1], [ids]
        for _ in range(max_new_tokens):
            nxt = _sample(logits[:, -1], temperature, top_k, top_p)
            out.append(nxt[:, None])
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
            if pos >= self.cfg.max_seq:
                break
            logits = self(nxt[:, None], caches=caches, pos=pos, last_only=True)
            pos += 1
        return torch.cat(out, dim=1)


def _sample(logits, temperature, top_k, top_p):
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    if top_p < 1.0:
        sl, si = torch.sort(logits, descending=True)
        p = F.softmax(sl, dim=-1)
        sl = sl.masked_fill(p.cumsum(-1) - p > top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)


def stack_schedule(total_steps, stages=((4, 0.25), (8, 0.30), (11, 0.45))):
    """Returns [(start_step, n_blocks), ...]. Fractions must sum to 1."""
    assert abs(sum(f for _, f in stages) - 1.0) < 1e-6
    out, s = [], 0.0
    for n, f in stages:
        out.append((int(s), n))
        s += f * total_steps
    return out


def maybe_grow(model, step, schedule, **kw):
    """Call every step; returns True when growth happened (then rebuild optimizer)."""
    target = max(n for st, n in schedule if st <= step)
    if target > model.n_blocks:
        model.grow(target, **kw)
        return True
    return False


# ----------------------------------------------------------------------------- self-test
if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Config()
    model = SLM(cfg)

    inf, full = model.count_params(True), model.count_params(False)
    print(f"inference params : {inf:,}  (LM budget {LM_BUDGET:,})")
    print(f"training params  : {full:,}  (incl. MTP {full - inf:,})")
    print(f"system total     : {inf + TTS_PARAMS:,} / {TOTAL_BUDGET:,}")
    assert full <= LM_BUDGET, "over budget even during training!"
    assert inf + TTS_PARAMS <= TOTAL_BUDGET
    print("tied weights     :", model.lm_head.weight is model.tok_emb.weight)

    # loss + backward
    tokens = torch.randint(0, cfg.vocab_size, (2, 65))
    model.train()
    loss, m = model.compute_loss(tokens)
    loss.backward()
    print("loss metrics     :", {k: round(v.item(), 3) for k, v in m.items()},
          f"(random = {math.log(cfg.vocab_size):.3f})")

    # KV cache == full forward (single-token decode and chunked prefill)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    ref = model(ids)[:, -1]
    caches = [{} for _ in range(model.n_blocks)]
    model(ids[:, :23], caches=caches, pos=0)
    step = model(ids[:, 23:], caches=caches, pos=23)[:, -1]
    caches = [{} for _ in range(model.n_blocks)]
    model(ids[:, :10], caches=caches, pos=0)
    chunk = model(ids[:, 10:], caches=caches, pos=10)[:, -1]
    print("kv-cache decode  :", torch.allclose(ref, step, atol=1e-4),
          "| chunked prefill:", torch.allclose(ref, chunk, atol=1e-4))

    # progressive growth is function preserving
    small = SLM(cfg, n_blocks=4).eval()
    a = small(ids)
    small.grow(8, mode="midas")
    b = small(ids)
    print("grow 4->8 preserved:", torch.allclose(a, b, atol=1e-5), "| blocks:", small.n_blocks)

    print("schedule (10k steps):", stack_schedule(10_000))
    print("generate shape   :", tuple(model.generate(ids[:, :8], max_new_tokens=16).shape))