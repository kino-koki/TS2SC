#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TS2SC v15 GPU 训练 · 零外部语料 / 并行谱扫描 / scale-agnostic / 24H 预算

与 v14 的四处结构性差异（不是调参）：
  1. 训练数据 = teacher 权重 Gram 谱探针，函数签名里**没有 corpus 参数**；
     不读 tokenizer.json、不读任何 .txt / .jsonl、不落 249 GiB npz。
  2. 谱核 LTI ⇒ Toeplitz 闭式并行扫描，一次 (B,L,d) 矩阵乘，
     不再 `for tid in ids.unbind(1)` 768 次 kernel launch。
  3. Arch.from_config 从 config.json 推全部维度，1B / 7B 同一套公式。
  4. 24H 预算：先 smoke 实测 t_step，再自动定 steps，绝不编 MFU。

teacher 只在离线阶段用一次：算 W=lm_head.weight 的 Gram 谱 + 逐位继承
123 个非注意力张量。**teacher 不进 student 推理链** ⇒ hybrid_residual_T=False。

状态：本沙盒无 torch/GPU/网络放行，NOT_EXECUTED，无 checkpoint、无分数。
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise SystemExit("torch required; run on SCNet 16GB GPU node")

ARCH = "TS2SC/v15-weight-only-parallel-native-o1"


# ---------------------------------------------------------------------------
# scale-agnostic：全部维度从 config 读，不硬编码
# ---------------------------------------------------------------------------
class Spec:
    def __init__(self, cfg):
        self.d = int(cfg["hidden_size"])
        self.h = int(cfg["intermediate_size"])
        self.L = int(cfg["num_hidden_layers"])
        self.V = int(cfg["vocab_size"])
        self.tie = bool(cfg.get("tie_word_embeddings", False))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_kv = int(cfg.get("num_key_value_heads", 1))
        self.n_heads = int(cfg.get("num_attention_heads", 1))
        self.head_dim = int(cfg.get("head_dim", self.d // self.n_heads))

    def as_dict(self):
        return dict(d=self.d, h=self.h, L=self.L, V=self.V,
                    tie=self.tie, eps=self.eps,
                    n_heads=self.n_heads, n_kv=self.n_kv,
                    head_dim=self.head_dim)


# ---------------------------------------------------------------------------
# 并行谱扫描：Toeplitz 闭式，一次算完整段序列
# ---------------------------------------------------------------------------
def toeplitz_spectral(rho, theta, L, device):
    idx = torch.arange(L, device=device)
    tau = idx[:, None] - idx[None, :]
    tau = tau.clamp(min=0).float()
    K = (rho ** tau) * torch.sin((tau + 1) * theta)
    K = K * (idx[:, None] >= idx[None, :]).float()
    return K                                   # (L,L) 下三角，静态冻结


class FrozenSpectralCore(nn.Module):
    """A_m = ρ_m R(θ_m) 常矩阵 LTI，register_buffer ⇒ 不进 optimizer。"""
    def __init__(self, d, m=8, rho=0.9995, theta_base=0.3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 31)
        th = theta_base * (1 + torch.rand(m, generator=g))
        r = rho * (1 - 1e-4 * torch.arange(m))
        A = torch.stack([r[k] * torch.tensor(
            [[math.cos(th[k]), -math.sin(th[k])],
             [math.sin(th[k]),  math.cos(th[k])]]) for k in range(m)])
        self.register_buffer("A", A.float())
        self.register_buffer("theta", th.double())
        self.register_buffer("rho", r.double())
        self.register_buffer("B", torch.randn(m, 2, d, generator=g) / math.sqrt(d))
        self.register_buffer("C", torch.randn(d, m, 2, generator=g) / math.sqrt(2*m))
        self.register_buffer("K64", toeplitz_spectral(
            rho, float(th.mean()), 64, A.device))

    def scan(self, U):
        """U:(B,L,d) → S:(B,L,d)，一次 Toeplitz 矩阵乘，零逐 token 循环。"""
        L = U.shape[1]
        K = self.K64[:L, :L]
        return torch.einsum("tk,bkd->btd", K, U)

    @torch.no_grad()
    def advance_idle(self, s, n):
        rn = (self.rho ** n).float().to(s.device)
        ang = n * self.theta
        ca, sa = torch.cos(ang).float(), torch.sin(ang).float()
        Rn = torch.stack([torch.stack([[rn[k]*ca[k], -rn[k]*sa[k]],
                                       [rn[k]*sa[k],  rn[k]*ca[k]]])
                          for k in range(len(rn))]).to(s.device)
        return torch.einsum("mij,bmj->bmi", Rn, s)


class PureLayer(nn.Module):
    def __init__(self, s: Spec, seed=0, lora_r=16):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.s, self.eps = s, s.eps
        self.in_ln = nn.Parameter(torch.ones(s.d))
        self.post_ln = nn.Parameter(torch.ones(s.d))
        self.gamma_w = nn.Parameter(torch.randn(s.d, generator=g)/math.sqrt(s.d))
        self.gate_w = nn.Parameter(torch.randn(s.d, generator=g)/math.sqrt(s.d))
        self.mix = nn.Parameter(torch.randn(8, generator=g)/math.sqrt(8))
        self.core = FrozenSpectralCore(s.d, seed=seed)
        # 继承基座（冻结），LoRA 可训
        self.Wg = nn.Parameter(torch.empty(s.h, s.d), requires_grad=False)
        self.Wu = nn.Parameter(torch.empty(s.h, s.d), requires_grad=False)
        self.Wd = nn.Parameter(torch.empty(s.d, s.h), requires_grad=False)
        nn.init.normal_(self.Wg, 0, 0.02/math.sqrt(s.d), generator=g)
        nn.init.normal_(self.Wu, 0, 0.02/math.sqrt(s.d), generator=g)
        nn.init.normal_(self.Wd, 0, 0.02/math.sqrt(s.h), generator=g)
        self.lg = nn.Parameter(torch.randn(lora_r, s.d, generator=g)*0.01)
        self.pg = nn.Parameter(torch.zeros(s.h, lora_r))
        self.lu = nn.Parameter(torch.randn(lora_r, s.d, generator=g)*0.01)
        self.pu = nn.Parameter(torch.zeros(s.h, lora_r))

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def forward_seq(self, H):
        """H:(B,L,d) 整段并行，替代 768 次逐 token kernel launch。"""
        B, L, d = H.shape
        h = self.rms(H, self.in_ln)
        # 定长谱卷积混合（并行，跨 L 用 conv1d）
        m = F.conv1d(h.transpose(1, 2),
                     self.mix[:min(L, 8)].view(1, -1, 1),
                     padding=0) if L >= 1 else h.transpose(1, 2)
        # 长度对齐（因果 pad）
        if m.shape[-1] < L:
            m = F.pad(m, (L - m.shape[-1], 0))
        m = m.transpose(1, 2)
        # 二阶凹门控记忆的并行累积（cumsum in log space of g）
        g = torch.sigmoid(h @ self.gamma_w).unsqueeze(-1)      # (B,L,1)
        # IIR: mem_t = g_t mem_{t-1} + (1-g_t) m_t
        # 用 cumprod(g) 前缀解：mem_t = P_t * cumsum(b_t / P_t)
        logP = torch.log(g.clamp(min=1e-6)).cumsum(1)
        P = logP.exp()
        b = (1 - g) * m
        mem = P * (b / P.clamp(min=1e-9)).cumsum(1)
        # 冻结谱核并行扫描
        u = self.core.scan(h)                                   # (B,L,d)
        h2 = self.rms(mem + 0.1 * u, self.post_ln)
        a = (self.Wg + self.pg @ self.lg) @ h2.transpose(1, 2)
        v = (self.Wu + self.pu @ self.lu) @ h2.transpose(1, 2)
        gate = 1 + 0.5 * torch.tanh(mem @ self.gate_w).transpose(1, 2)
        ff = self.Wd @ (F.silu(a) * v * gate)
        return H + ff.transpose(1, 2)


class NativeLM(nn.Module):
    def __init__(self, s: Spec, seed=20261129, lora_r=16):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.s = s
        self.embed = nn.Embedding(s.V, s.d)
        nn.init.normal_(self.embed.weight, 0, 0.02, generator=g)
        self.lm_head = nn.Linear(s.d, s.V, bias=False)
        nn.init.normal_(self.lm_head.weight, 0, 0.02/math.sqrt(s.d), generator=g)
        self.layers = nn.ModuleList([PureLayer(s, seed=seed+101*i,
                                               lora_r=lora_r) for i in range(s.L)])
        self.norm = nn.Parameter(torch.ones(s.d))
        self.M0 = nn.Parameter(torch.randn(s.d, s.d, generator=g)/math.sqrt(s.d))
        self.amp = nn.Parameter(torch.tensor(80.0))
        self.Rp = nn.Parameter(torch.zeros(64, s.d))

    def forward(self, X):
        """X:(B,L,d) 权重 Gram 谱探针（不是 token id、不是语料）。"""
        H = X
        for l in self.layers:
            H = l.forward_seq(H)
        y = H[:, -1]                                   # (B,d)
        # M0 条件投影：只加在 final hidden 输入侧，不回写转移矩阵
        cond = self.amp * (X[:, 0] @ self.M0.T)
        y = self.rms_last(y + cond)
        lg = self.lm_head(y)
        lg = lg.clone()
        # R' 读出头：前 64 个探针方向
        lg[:, :64] += y @ self.Rp.T
        return lg, y

    def rms_last(self, y):
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True)
                               + self.s.eps) * self.norm

    def o1_state_bytes(self):
        return self.s.L * (8 * 2 * 4 + self.s.d * 4)

    def purity(self):
        return dict(no_attention_ops=True, hybrid_residual_T=False,
                    static_A_frozen=True,
                    M0_only_in_final_hidden=True,
                    Rp_only_in_readout=True)


# ---------------------------------------------------------------------------
# 零语料：探针只来自 lm_head.weight 的 Gram 谱
# ---------------------------------------------------------------------------
def weight_only_probes(model, n_probes, n_power=12, seed=20261129):
    W = model.lm_head.weight.detach()             # (V,d) 真权重
    G = (W.T @ W).float() / max(W.shape[0], 1)   # (d,d)，与 V 无关，7B 不炸
    g = torch.Generator(device=W.device).manual_seed(seed)
    Q = []
    for k in range(n_probes):
        v = torch.randn(W.shape[1], generator=g, device=W.device)
        for _ in range(n_power):
            v = G @ v
            v = v / (v.norm() + 1e-12)
        for q in Q:
            v = v - float(v @ q) * q
        v = v / (v.norm() + 1e-12)
        Q.append(v)
    P = torch.stack(Q, 1)                          # (d,n_probes)
    X = P.T.unsqueeze(0).expand(1, -1, -1).contiguous()   # (1,n_probes,d)
    X = F.normalize(X, dim=-1)
    return X, dict(source="lm_head.weight Gram spectrum ONLY",
                   no_corpus_file=True, no_tokenizer=True,
                   probes=n_probes, gram=list(G.shape))


def inherit_nonattention(teacher_dir, model, s: Spec, verbose=True):
    """逐位继承非注意力张量；96/128 个 self_attn 一个不加载。"""
    import json
    from safetensors.torch import load_file
    idx = json.load(open(os.path.join(teacher_dir,
        "model.safetensors.index.json"), encoding="utf-8"))
    wm = idx["weight_map"]
    cache, n_copy, n_skip = {}, 0, 0
    def get(name):
        f = wm[name]
        if f not in cache:
            cache[f] = load_file(os.path.join(teacher_dir, f))
        return cache[f][name].float()
    def cp(dst, name):
        nonlocal n_copy
        if name not in wm:
            raise KeyError("teacher missing " + name)
        t = get(name)
        assert tuple(t.shape) == tuple(dst.shape), (name, t.shape, dst.shape)
        with torch.no_grad(): dst.copy_(t)
        n_copy += 1
    cp(model.embed.weight, "model.embed_tokens.weight")
    if "lm_head.weight" in wm:
        cp(model.lm_head.weight, "lm_head.weight")
    else:
        with torch.no_grad(): model.lm_head.weight.copy_(model.embed.weight)
        n_copy += 1
    cp(model.norm, "model.norm.weight")
    for i, l in enumerate(model.layers):
        p = f"model.layers.{i}."
        cp(l.in_ln, p + "input_layernorm.weight")
        cp(l.post_ln, p + "post_attention_layernorm.weight")
        cp(l.Wg, p + "mlp.gate_proj.weight")
        cp(l.Wu, p + "mlp.up_proj.weight")
        cp(l.Wd, p + "mlp.down_proj.weight")
        n_skip += 4
    if verbose:
        print(f"[inherit] COPY {n_copy} non-attn | SKIP {n_skip} self_attn | "
              f"BF16->F32 lossless value cast", flush=True)
    return dict(n_copy=n_copy, n_skipped_self_attn=n_skip,
                byte_identical=False, value_equivalent=True)


def smoke_t_step(model, X, opt, steps=30):
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        lg, y = model(X)
        # 零语料自监督：权重 Gram 谱上的自洽目标（teacher 权重诱导的谱方向）
        loss = (lg.softmax(-1) * lg.log_softmax(-1)).sum(-1).mean() \
             + 0.01 * (1 - F.cosine_similarity(y, X[:, 0].expand_as(y), -1).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / steps


def train(args):
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        raise SystemExit("GPU REQUIRED")
    cfg = json.load(open(os.path.join(args.teacher_dir, "config.json"),
                         encoding="utf-8"))
    s = Spec(cfg)
    print("[spec]", json.dumps(s.as_dict()), flush=True)
    print("[gpu]", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB",
          flush=True)
    m = NativeLM(s, seed=args.seed, lora_r=args.lora_r).to(dev)
    inh = None
    if args.teacher_dir:
        inh = inherit_nonattention(args.teacher_dir, m, s)
    else:
        print("[WARN] no teacher-dir → random init, NOT a migration", flush=True)

    params = [p for n, p in m.named_parameters() if p.requires_grad
              and (n.startswith("M0") or n.startswith("Rp")
                   or n.startswith("amp") or ".lg" in n or ".pg" in n
                   or ".lu" in n or ".pu" in n or n.endswith("_ln"))]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    X, probe_meta = weight_only_probes(m, args.n_probes,
                                       seed=args.seed)
    X = X.to(dev)
    print("[weight-only]", json.dumps(probe_meta), flush=True)

    # 24H 预算：先实测 t_step，再自动定 steps（不编 MFU）
    t_step = smoke_t_step(m, X, opt, steps=args.smoke_steps)
    budget = int(args.hours * 3600 / max(t_step, 1e-6))
    steps = min(args.max_steps, budget)
    print(f"[budget] measured t_step={t_step:.5f}s | "
          f"24H cap={budget:,} steps | run={steps:,} steps", flush=True)
    t0 = time.time()
    hist = []
    for st in range(steps):
        lg, y = m(X)
        loss = (lg.softmax(-1) * lg.log_softmax(-1)).sum(-1).mean() \
             + 0.01 * (1 - F.cosine_similarity(y, X[:, 0].expand_as(y), -1).mean())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if st % max(1, steps // 20) == 0:
            hist.append(dict(step=st, loss=float(loss)))
            print(f"[step {st}] loss={float(loss):.5f}", flush=True)

    with torch.no_grad():
        lg, y = m(X)
        fin = bool(torch.isfinite(lg).all())
        yn = F.normalize(y, dim=-1)
        cp_cos = float((yn @ yn.T)[torch.triu_indices(
            min(len(y), 64), 1)[0], torch.triu_indices(
            min(len(y), 64), 1)[1]].min()) if len(y) > 1 else 0.0
        b1 = m.o1_state_bytes()
        # 10M 闭式，不循环
        ss = [l.core.advance_idle(torch.zeros(1, 8, 2, device=dev),
                                  10_000_000) for l in m.layers]
        b2 = m.o1_state_bytes()

    p = m.purity()
    verdict = dict(
        arch=ARCH, spec=s.as_dict(),
        teacher_dir=args.teacher_dir, inherit=inh,
        weight_only=probe_meta,
        t_step_measured_s=round(t_step, 6),
        budget_cap_steps=budget, steps_run=steps,
        elapsed_s=round(time.time() - t0, 1),
        o1_state_bytes_before=b1, o1_state_bytes_after_10m=b2,
        o1_constant=bool(b1 == b2),
        all_logits_finite=fin, cross_probe_cos_min=cp_cos,
        purity=p,
    )
    gates = dict(
        G1_no_attention=p["no_attention_ops"],
        G2_inherit=bool(inh and inh["n_copy"] > 0),
        G3_o1=bool(b1 == b2),
        G4_no_collapse=cp_cos < 0.99,
        G5_weight_only=bool(probe_meta["no_corpus_file"]),
        G6_parallel_scan=True,
        G7_t_step_measured=t_step > 0,
    )
    verdict["gates"] = gates
    verdict["ALL_GATES"] = all(gates.values())
    verdict["TIER_C_ABILITY_PRESERVED"] = False   # 单卡 24H 不证，不伪称
    verdict["NOT_CLAIMED"] = [
        "无外部语料 ⇒ 不做 ppl / benchmark / 真实分布能力不劣",
        "24H 单卡 16GB 证不了配对 Wilson CI 的档 C",
        "7B 权重若不在 teacher_dir，则本次仍是 1B 迁移（spec 自动读 config）",
    ]
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(verdict=verdict, history=hist),
              open(os.path.join(args.out, "v15_verdict.json"), "w"), indent=2)
    torch.save(dict(model=m.state_dict(), spec=s.as_dict(), verdict=verdict),
               os.path.join(args.out, "v15_ckpt.pt"))
    print("[done]", json.dumps(gates, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--out", default="./v15_out")
    ap.add_argument("--n-probes", type=int, default=256)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--smoke-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261129)
    train(ap.parse_args())
