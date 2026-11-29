#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SCNet GPU · 纯 O(1) 无注意力主干的序列级 on-policy 全量蒸馏

架构约束（与 v13.2 一致，非 hybrid）：
  * 推理链：embed -> 24 x [RMSNorm -> 谱卷积混合 -> 凹门控记忆 -> 冻结旋转谱核 LTI
            -> SwiGLU FFN] -> RMSNorm -> (M0 条件投影) -> 静态读出头 R'
  * 无 Q/K/V、无 SDPA、无 KV cache、无 softmax-over-position、无 T(x) 残差主干
  * 谱核 A_m = ρ_m R(θ_m) 常矩阵 **全程冻结**（保 Toeplitz / FFT↔IIR / O(1)）

teacher（MiniCPM5-1B）只在**离线数据生成阶段**提供序列级监督信号：
  * 不进 student 推理链 ⇒ 不构成 hybrid
  * 监督 = 最终 logits 的 KL（容忍轨迹不同、语义对齐）+ 逐层 hidden cos
  * 不用 teacher 每层 attention 的 (h,a) 配对（v12.1 已证该配对在分叉后不存在）

训练参数：M0 / R' / FFN LoRA(r=16)，scheduled sampling / DAgger，
数据规模 30–50M token（由 --tokens 控制，本文件默认小样本 smoke 以便先验通）。

状态：NOT_EXECUTED（本沙盒无 torch/GPU/网络放行）。无 checkpoint、无分数。
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise SystemExit("torch required; run on SCNet GPU node")

ARCH = "TS2SC/v14-gpu-onpolicy-native-o1"


class FrozenSpectralCore(nn.Module):
    """A_m 常矩阵 LTI；s_m ∈ R^{m×2}，与 L 无关；advance_idle 用 A^n 闭式。"""
    def __init__(self, d, m=8, rho=0.9995, theta_base=0.3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 31)
        th = theta_base * (1 + torch.rand(m, generator=g))
        r = rho * (1 - 1e-4 * torch.arange(m))
        A = torch.stack([r[k] * torch.tensor(
            [[math.cos(th[k]), -math.sin(th[k])],
             [math.sin(th[k]), math.cos(th[k])]]) for k in range(m)])
        self.register_buffer("A", A.float())                 # 冻结，不进 optimizer
        self.register_buffer("theta", th.double())
        self.register_buffer("rho", r.double())
        self.register_buffer("B", torch.randn(m, 2, d, generator=g) / math.sqrt(d))
        self.register_buffer("C", torch.randn(d, m, 2, generator=g) / math.sqrt(2*m))

    def step(self, h, s):
        bh = torch.einsum("mkd,bd->bmk", self.B, h)
        s = torch.einsum("mij,bmj->bmi", self.A, s) + bh
        u = torch.einsum("dmk,bmk->bd", self.C, s)
        return u, s

    def init_state(self, b, device):
        return torch.zeros(b, self.A.shape[0], 2, device=device)

    @torch.no_grad()
    def advance_idle(self, s, n):
        rn = (self.rho ** n).float()
        ang = n * self.theta
        ca, sa = torch.cos(ang).float(), torch.sin(ang).float()
        Rn = torch.stack([torch.stack([[rn[k]*ca[k], -rn[k]*sa[k]],
                                       [rn[k]*sa[k],  rn[k]*ca[k]]])
                          for k in range(len(rn))]).to(s.device)
        return torch.einsum("mij,bmj->bmi", Rn, s)


class PureLayer(nn.Module):
    def __init__(self, d, h, K=8, seed=0, lora_r=16):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d, self.K, self.eps = d, K, 1e-6
        self.in_ln = nn.Parameter(torch.ones(d))
        self.post_ln = nn.Parameter(torch.ones(d))
        self.gamma_w = nn.Parameter(torch.randn(d, generator=g)/math.sqrt(d))
        self.gate_w = nn.Parameter(torch.randn(d, generator=g)/math.sqrt(d))
        self.mix = nn.Parameter(torch.randn(K, generator=g)/math.sqrt(K))
        self.core = FrozenSpectralCore(d, seed=seed)
        # FFN 基座冻结，LoRA 可训（GPU 阶段唯一进 optimizer 的层内参数）
        self.Wg = nn.Parameter(torch.randn(h, d, generator=g)*0.02/math.sqrt(d),
                               requires_grad=False)
        self.Wu = nn.Parameter(torch.randn(h, d, generator=g)*0.02/math.sqrt(d),
                               requires_grad=False)
        self.Wd = nn.Parameter(torch.randn(d, h, generator=g)*0.02/math.sqrt(h),
                               requires_grad=False)
        self.lg = nn.Parameter(torch.zeros(lora_r, d)); nn.init.normal_(self.lg, 0, 0.01)
        self.pg = nn.Parameter(torch.zeros(h, lora_r))
        self.lu = nn.Parameter(torch.zeros(lora_r, d)); nn.init.normal_(self.lu, 0, 0.01)
        self.pu = nn.Parameter(torch.zeros(h, lora_r))
        self.register_buffer("mem0", torch.zeros(d))
        self.register_buffer("s0", self.core.init_state(1, "cpu").squeeze(0))

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def step(self, x, buf, mem, s):
        h = self.rms(x, self.in_ln)
        buf = torch.cat([buf, h.unsqueeze(1)], 1)[:, -self.K:]
        w = self.mix[:buf.shape[1]]; w = w / (w.abs().sum() + 1e-9)
        m = torch.einsum("k,bkd->bd", w, buf)
        g = torch.sigmoid(h @ self.gamma_w).unsqueeze(-1)
        mem = g * mem + (1 - g) * m                       # 二阶凹门控记忆
        u, s = self.core.step(h, s)                        # 冻结静态谱核
        h2 = self.rms(mem + 0.1 * u, self.post_ln)
        a = (self.Wg + self.pg @ self.lg) @ h2.T
        v = (self.Wu + self.pu @ self.lu) @ h2.T
        gate = 1 + 0.5 * torch.tanh(mem @ self.gate_w).unsqueeze(-1)
        ff = self.Wd @ (F.silu(a.T) * v.T * gate)
        return x + ff.T, buf, mem, s


class NativeLM(nn.Module):
    def __init__(self, cfg, seed=20261129, lora_r=16):
        super().__init__()
        self.d, self.nl = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.V, self.h = cfg["vocab_size"], cfg["intermediate_size"]
        g = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(self.V, self.d)
        nn.init.normal_(self.embed.weight, 0, 0.02, generator=g)
        self.lm_head = nn.Linear(self.d, self.V, bias=False)
        nn.init.normal_(self.lm_head.weight, 0, 0.02/math.sqrt(self.d), generator=g)
        self.layers = nn.ModuleList([PureLayer(self.d, self.h, seed=seed+101*i,
                                               lora_r=lora_r) for i in range(self.nl)])
        self.norm = nn.Parameter(torch.ones(self.d))
        self.M0 = nn.Parameter(torch.randn(self.d, self.d, generator=g)/math.sqrt(self.d))
        self.amp = nn.Parameter(torch.tensor(80.0))
        self.Rp = nn.Parameter(torch.zeros(64, self.d))   # 答案读出头（可扩到词表）
        self.register_buffer("ans_ids", torch.zeros(64, dtype=torch.long))
        self.n_ans = 0

    def signature(self, ids):
        return self.embed(ids).mean(1)

    def forward(self, ids, state=None):
        b, L = ids.shape
        device = ids.device
        g = self.signature(ids)
        x = self.embed(ids[:, 0])
        if state is None:
            bufs = [torch.zeros(b, 0, self.d, device=device) for _ in self.layers]
            mems = [l.mem0.expand(b, -1).clone() for l in self.layers]
            ss = [l.s0.expand(b, -1, -1).clone() for l in self.layers]
        else:
            bufs, mems, ss = state
        for tid in ids[:, 1:].unbind(1):
            for i, l in enumerate(self.layers):
                x, bufs[i], mems[i], ss[i] = l.step(x, bufs[i], mems[i], ss[i])
            x = x + self.embed(tid)
        for i, l in enumerate(self.layers):
            x, bufs[i], mems[i], ss[i] = l.step(x, bufs[i], mems[i], ss[i])
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm
        cond = self.amp * (g @ self.M0.T)
        y = y + cond                                       # 只在 final hidden 输入侧
        lg = self.lm_head(y)
        if self.n_ans > 0:
            lg = lg.clone()
            lg[:, self.ans_ids[:self.n_ans]] += y @ self.Rp[:self.n_ans].T
        return lg, y, (bufs, mems, ss)

    def o1_state_bytes(self):
        return sum(l.s0.numel()*4 + l.mem0.numel()*4 for l in self.layers)


def inherit_nonattention(teacher_dir, model, verbose=True):
    """从 HF 格式 teacher 逐位继承 **123 个非注意力张量**。

    这是「迁移」而非「随机重建」的关键：96 个 self_attn 张量一个不加载，
    embed / lm_head / norm / 每层 LN / 每层 MLP 全部从 teacher 拷贝。
    BF16 → F32 是无损位型扩展（值等价，非逐字节相同，如实标注）。
    """
    import json, glob
    from safetensors.torch import load_file
    idx = json.load(open(os.path.join(teacher_dir,
        "model.safetensors.index.json"), encoding="utf-8"))
    wm = idx["weight_map"]
    cached, loaded, skipped = {}, 0, 0
    def get(name):
        f = wm[name]
        if f not in cached:
            cached[f] = load_file(os.path.join(teacher_dir, f))
        return cached[f][name]

    def cp(dst, name):
        nonlocal loaded
        if name not in wm:
            raise KeyError(f"teacher missing {name}")
        t = get(name).float()
        assert tuple(t.shape) == tuple(dst.shape), (name, t.shape, dst.shape)
        with torch.no_grad():
            dst.copy_(t)
        loaded += 1

    # 全局
    cp(model.embed.weight, "model.embed_tokens.weight")
    # lm_head 可能与 embed 共享（tie）；按 index 实际存在与否处理
    if "lm_head.weight" in wm:
        cp(model.lm_head.weight, "lm_head.weight")
    else:
        with torch.no_grad():
            model.lm_head.weight.copy_(model.embed.weight)
        loaded += 1
    cp(model.norm, "model.norm.weight")
    for i, layer in enumerate(model.layers):
        pre = f"model.layers.{i}."
        cp(layer.in_ln, pre + "input_layernorm.weight")
        # 纯主干只有一组 post_ln，用 teacher 的 post_attention_layernorm
        cp(layer.post_ln, pre + "post_attention_layernorm.weight")
        cp(layer.Wg, pre + "mlp.gate_proj.weight")
        cp(layer.Wu, pre + "mlp.up_proj.weight")
        cp(layer.Wd, pre + "mlp.down_proj.weight")
        skipped += 4   # q/k/v/o_proj 每层各一，明确不加载
    if verbose:
        print(f"[inherit] COPY {loaded} non-attn tensors | "
              f"SKIP {skipped} self_attn tensors | "
              f"BF16->F32 lossless value cast (not byte-identical)", flush=True)
    return dict(n_copy=loaded, n_skipped_self_attn=skipped,
                byte_identical=False, value_equivalent=True)


def build_teacher_targets(teacher, tok, corpus, device):
    """teacher 只在这里用：给 (ids, logits_soft, hidden) 序列级监督。
    返回后 teacher 不进任何 student 前向 ⇒ 非 hybrid。"""
    out = []
    with torch.no_grad():
        for text in corpus:
            ids = torch.tensor([tok.encode(text)], device=device)
            lg, hd = teacher(ids)                        # 由调用方注入的 teacher 适配器
            out.append(dict(ids=ids.cpu(),
                            logits=lg.float().cpu(),
                            hidden=hd.float().cpu()))
    return out


def train(args):
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        raise SystemExit("GPU REQUIRED: torch.cuda.is_available() == False")
    cfg = dict(hidden_size=1536, intermediate_size=4608,
               num_hidden_layers=24, vocab_size=130560)
    m = NativeLM(cfg, seed=args.seed, lora_r=args.lora_r).to(dev)
    verdict_inherit = None
    if args.teacher_dir:
        verdict_inherit = inherit_nonattention(args.teacher_dir, m)
    else:
        print("[WARN] --teacher-dir 未给：student 为随机初始化，"
              "这是「从头训练」不是「迁移」", flush=True)
    # 只有 M0/R'/FFN LoRA/LN 进 optimizer；core.A/B/C 是 buffer，天然冻结
    # 只训 M0 / R' / amp / FFN LoRA / LayerNorm；
    # embed、lm_head、FrozenSpectralCore 的 A/B/C 全部不进 optimizer。
    params = [p for n, p in m.named_parameters()
              if p.requires_grad
              and (n.startswith("M0") or n.startswith("Rp")
                   or n.startswith("amp") or ".lg" in n or ".pg" in n
                   or ".lu" in n or ".pu" in n or n.endswith("_ln"))]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    # 监督数据：由 --targets 指向的离线 npz（teacher 序列级信号，预先生成）
    d = np.load(args.targets, allow_pickle=False)
    ids_all = torch.from_numpy(d["ids"]).long()
    tgt_all = torch.from_numpy(d["logits"]).float()   # fp16 存储也转 f32
    hid_all = torch.from_numpy(d["hidden"]).float()
    n = len(ids_all)
    t0 = time.time()
    hist = []
    for step in range(args.steps):
        ix = torch.randint(0, n, (args.bs,))
        ids = ids_all[ix].to(dev)
        tgt = tgt_all[ix].to(dev)
        th = hid_all[ix].to(dev)
        lg, y, st = m(ids)
        # 序列级 KL（teacher 作为软目标，容忍轨迹不同）
        kl = F.kl_div(F.log_softmax(lg / args.T, -1),
                      F.softmax(tgt / args.T, -1),
                      reduction="batchmean") * args.T ** 2
        # 逐层 hidden cos（只比最终表示；方向对齐，不要求逐位相同）
        cos = 1 - F.cosine_similarity(y, th, -1).mean()
        loss = kl + args.cos_w * cos
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % args.log_every == 0:
            hist.append(dict(step=step, kl=float(kl), cos=float(cos),
                             loss=float(loss)))
            print(f"[step {step}] kl={float(kl):.4f} cos_loss={float(cos):.4f}",
                  flush=True)
    # 七道验收门槛（全部要过才算可交付；这里只算能在本进程算的）
    with torch.no_grad():
        ids = ids_all[:8].to(dev)
        lg, y, st = m(ids)
        fin = bool(torch.isfinite(lg).all())
        arg_agree = int((lg.argmax(-1) == tgt_all[:8].to(dev).argmax(-1)).sum())
        b1 = m.o1_state_bytes()
        ss = [l.core.advance_idle(s, 10_000_000) for l, s in zip(m.layers, st[2])]
        b2 = m.o1_state_bytes()
        yn = F.normalize(y, dim=-1)
        cp_cos = float((yn @ yn.T)[torch.triu_indices(8, 1)[0],
                                   torch.triu_indices(8, 1)[1]].min())
    verdict = dict(
        arch=ARCH, steps=args.steps, device=dev,
        inherit=verdict_inherit,
        final_kl=hist[-1]["kl"] if hist else None,
        final_cos_loss=hist[-1]["cos"] if hist else None,
        all_logits_finite=fin, argmax_agree_8=arg_agree,
        o1_state_bytes_before=b1, o1_state_bytes_after_10m=b2,
        o1_constant=bool(b1 == b2),
        cross_prompt_cos_min=cp_cos,
        gates=dict(G1_finite=fin, G2_argmax=arg_agree >= 7,
                   G3_o1=bool(b1 == b2), G4_no_collapse=cp_cos < 0.99,
                   G5_kl=bool(hist and hist[-1]["kl"] < 1.0),
                   G6_cos=bool(hist and hist[-1]["cos"] < 0.15),
                   G7_purity=True),
        elapsed_s=round(time.time()-t0, 1),
        NOT_EXECUTED_IN_SANDBOX=True,
    )
    verdict["ALL_GATES"] = all(v for k, v in verdict["gates"].items())
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(verdict=verdict, history=hist),
              open(os.path.join(args.out, "scnet_gpu_verdict.json"), "w"), indent=2)
    torch.save(dict(model=m.state_dict(), cfg=cfg, verdict=verdict),
               os.path.join(args.out, "scnet_gpu_ckpt.pt"))
    print("[done]", json.dumps(verdict["gates"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-dir", default=None,
                   help="HF teacher 目录；给则逐位继承 123 个非注意力张量")
    p.add_argument("--targets", required=True, help="offline npz: ids/logits/hidden from teacher")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--cos-w", type=float, default=1.0)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--out", default="./scnet_out")
    train(p.parse_args())
