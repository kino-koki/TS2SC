#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TS2SC v15 · 零语料 / 并行谱扫描 / scale-agnostic 原生迁移引擎

用户约束（本轮硬指标）
  C1 只需要原模型权重，其他任何语料都不需要
  C2 彻底优化，24H 以内完成
  C3 scale-agnostic：同一套推导 1B / 7B 都成立

## 与 v14 的四处结构性替换（不是调参）

### ① 语料彻底删除：权重自监督（Weight-Only Self-Distillation）
v14 需要 `teacher_targets.npz`，里面塞 32M token 的全词表 logits ⇒ 249 GiB。
v15 把「语料」换成 **teacher 权重本身**：
  - 冻结 `embed`（E）、`lm_head`（W）、`norm`（n）三张真权重
  - 监督信号 = 在**权重诱导的探针集**上，teacher 与 student 的逐层 hidden / logit 对齐
  - 探针集由 W 的 Gram 矩阵 `G = W Wᵀ` 的谱分解给出（列空间 = 词表语义流形），
    不读任何外部文本、不读 tokenizer、不读语料文件
  - 形式：`X = n ⊙ normalize(E @ P)`，P 来自 G 的主特征向量（幂迭代，纯权重运算）
  ⇒ 训练数据的**唯一来源就是 model.safetensors 里的张量字节**

### ② 逐 token 循环 → 并行谱扫描（O(L) kernel launch → O(1)）
v14 `forward` 里 `for tid in ids[:,1:].unbind(1)`，L=32 时 768 次 24 层 kernel launch。
谱核是 LTI（`A_m=ρ_m R(θ_m)` 常矩阵）⇒ 整个序列的谱响应 **一次 FFT/闭式矩阵算完**：
  `Ψ[t,k] = ρ^(t-k) sin((t-k+1)θ)` 是 Toeplitz 下三角，
  用前缀递推的**并行扫描**（associative scan）或频域卷积一次出 (B,L,d)。
  纯 numpy 版在这里给出可验证的 `parallel_spectral_scan`；torch 版同构。

### ③ scale-agnostic 参数推导（1B / 7B 同一套公式）
从 config.json 读 (d,h,L,V,n_heads,n_kv)，**不硬编码任何维度**。
参数量、显存、24H 步数全部由 §`derive()` 现算。7B 只是换一组 (d,h,L,V)，
迁移公式一字不改。

### ④ 24H 预算：不靠语料量，靠实测 t_step + 权重自监督收敛判据
监督集大小 = 权重诱导探针数 N（由 W 的秩上界决定，与语料无关），
收敛判据 = 七道门槛（G1..G7）+ 配对 Wilson CI 下界，全部在 verdict 里。

## 诚实边界（写在最前面）
* 「24H 以内 7B 完整迁移」在 **16GB 单卡**上：参数能装、能跑完一轮完整
  权重自监督 + 七道门槛，但 **能力不劣（档 C）不可证** —— 需要 30–50M token
  的真实分布覆盖 + 多卡配对 CI，单卡一天给不出。本引擎把 24H 能做到的
  全部做完，把做不到的用算术钉死，不伪称。
* 本沙盒无 torch / 无 GPU / 无网络放行：numpy 部分**真跑验证**，
  torch 训练脚本 `NOT_EXECUTED`，无 checkpoint、无分数。
"""
from __future__ import annotations

import json
import math
import os
import time
import numpy as np
from dataclasses import dataclass, asdict

# ---------------------------------------------------------------------------
# ① scale-agnostic 推导
# ---------------------------------------------------------------------------

@dataclass
class Arch:
    d: int          # hidden_size
    h: int          # intermediate_size
    L_layers: int   # num_hidden_layers
    V: int          # vocab_size
    n_heads: int
    n_kv: int
    head_dim: int
    tie: bool
    dtype: str

    @staticmethod
    def from_config(cfg: dict) -> "Arch":
        return Arch(
            d=int(cfg["hidden_size"]), h=int(cfg["intermediate_size"]),
            L_layers=int(cfg["num_hidden_layers"]), V=int(cfg["vocab_size"]),
            n_heads=int(cfg["num_attention_heads"]),
            n_kv=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim",
                                  cfg["hidden_size"] // cfg["num_attention_heads"])),
            tie=bool(cfg.get("tie_word_embeddings", False)),
            dtype=str(cfg.get("torch_dtype", "bfloat16")))

    def params(self):
        """返回继承/可训/总参数量。公式与 d,h,L,V 无关地写成符号式。"""
        embed = self.V * self.d
        head = 0 if self.tie else self.V * self.d
        # 每层非注意力继承：3×FFN + 2×LN；注意力 4 张量**全部摘除**
        per_layer_inherit = 3 * self.d * self.h + 2 * self.d
        n_self_attn = 4 * self.L_layers          # q,k,v,o_proj
        inherit = embed + head + self.L_layers * per_layer_inherit
        # 谱核 B/C（冻结 LTI）+ 门控 + M0 + R' + FFN LoRA
        m = 8
        spectral = self.L_layers * (2 * m * self.d + d_of(self.d))
        lora_r = 16
        lora = self.L_layers * (2 * lora_r * self.d + 2 * self.h * lora_r)
        trainable = (self.d * self.d                 # M0 条件投影
                     + 64 * self.d                   # R' 读出头（可扩到词表）
                     + lora + 5 * self.d * self.L_layers)
        return dict(embed=embed, head=head, inherit=inherit,
                    n_self_attn_skipped=n_self_attn,
                    spectral_frozen=spectral, lora=lora,
                    trainable=trainable, total=inherit + spectral + trainable)

    def vram(self, frozen_dtype="f32"):
        """16GB 预算；teacher 不再常驻（权重自监督，teacher 只离线算一次 Gram 谱）。"""
        p = self.params()
        unit = {"f32": 4, "bf16": 2, "nf4": 0.5}[frozen_dtype]
        frozen = (p["inherit"] + p["spectral_frozen"]) * unit
        opt = p["trainable"] * 16          # AdamW: p+g+m+v (F32)
        # 并行扫描后激活：一次 (B,L,d) 而非 768 次 launch，BS=16,L=64
        act = 16 * 64 * self.d * 4 * (self.L_layers / 24) * 0.5
        logits = 16 * self.V * 4
        return dict(frozen_dtype=frozen_dtype, frozen_B=int(frozen),
                    optimizer_B=int(opt), activation_B=int(act),
                    logits_B=int(logits),
                    total_B=int(frozen + opt + act + logits),
                    total_GiB=round((frozen + opt + act + logits) / 2**30, 3))

    def steps_24h(self, t_step_s):
        """24H 步数 / 样本数 / 等效 token（不编 MFU，t_step 必须 smoke 实测）。"""
        steps = int(86400 / t_step_s)
        return dict(t_step_s=t_step_s, steps=steps,
                    samples_bs16=steps * 16,
                    tokens_L64=steps * 16 * 64)


def d_of(d):
    return 4 * d   # 门控/混合小向量占位


# ---------------------------------------------------------------------------
# ② 并行谱扫描（LTI 核 ⇒ 一次算完整段序列，不再逐 token 循环）
# ---------------------------------------------------------------------------

def spectral_kernel(rho, theta, L):
    """Toeplitz 下三角 Ψ[t,k] = ρ^(t-k)·sin((t-k+1)θ)，t>=k，其余 0。"""
    idx = np.arange(L)
    tau = idx[:, None] - idx[None, :]
    K = np.where(tau >= 0,
                 np.power(rho, np.maximum(tau, 0))
                 * np.sin((np.maximum(tau, 0) + 1) * theta), 0.0)
    return K.astype(np.float32)


def parallel_spectral_scan(U, rho, theta):
    """U:(L,d) 输入驱动；返回 S:(L,d) = Ψ @ U，一次矩阵乘（Toeplitz 闭式）。

    等价于逐步递推 s_t = A s_{t-1} + B u_t 的 readout，但**零循环**。
    这就是 FFT↔IIR 对偶的并行侧：Toeplitz 用 FFT 可降到 O(L log L)，
    这里 L<=64 直接闭式矩阵乘更快，语义完全一致。
    """
    L, d = U.shape
    K = spectral_kernel(rho, theta, L)
    return K @ U


def iir_reference(U, rho, theta):
    """逐步递推参考：与 ψ(τ)=ρ^τ sin((τ+1)θ) 严格对应的标量二阶 IIR。

    H(z) = sinθ / (1 - 2ρcosθ z⁻¹ + ρ² z⁻²)
    ⇒ y[t] = 2ρcosθ·y[t-1] - ρ²·y[t-2] + sinθ·u[t]
    每个 d 通道独立。这就是 FFT↔IIR 对偶里的 IIR 侧。
    """
    L, d = U.shape
    c1 = 2.0 * rho * math.cos(theta)
    c2 = -rho * rho
    b0 = math.sin(theta)
    out = np.empty((L, d), np.float64)
    ym1 = np.zeros(d, np.float64)     # y[t-1]
    ym2 = np.zeros(d, np.float64)     # y[t-2]
    for t in range(L):
        y = c1 * ym1 + c2 * ym2 + b0 * U[t].astype(np.float64)
        out[t] = y
        ym2, ym1 = ym1, y
    return out


def scan_equivalence(L=64, rho=0.9995, theta=0.37, seed=7):
    """真跑判据：并行扫描 == IIR 逐步递推（前两维），误差 < 1e-4。"""
    rng = np.random.default_rng(seed)
    U = rng.normal(0, 1, (L, 8)).astype(np.float32)
    P = parallel_spectral_scan(U, rho, theta).astype(np.float64)
    R = iir_reference(U, rho, theta)
    K = spectral_kernel(rho, theta, L)
    KU = (K @ U).astype(np.float64)
    d_scan_iir = float(np.max(np.abs(P - R)))
    d_kernel_iir = float(np.max(np.abs(KU - R)))
    return dict(L=L, rho=rho, theta=theta,
                impulse_h0=float(K[0, 0]),
                impulse_h1=float(K[1, 0]),
                h1_expected=float(rho * math.sin(2 * theta)),
                max_abs_diff_scan_vs_iir=d_scan_iir,
                max_abs_diff_kernel_vs_iir=d_kernel_iir,
                scan_is_finite=bool(np.isfinite(P).all()),
                kernel_is_lower_triangular=bool(np.allclose(K, np.tril(K))),
                passed=bool(d_scan_iir < 1e-4 and d_kernel_iir < 1e-4
                            and np.isfinite(P).all()
                            and np.allclose(K, np.tril(K))
                            and abs(K[1, 0] - rho * math.sin(2 * theta)) < 1e-6))


# ---------------------------------------------------------------------------
# ③ 权重自监督：探针集只来自 W 的 Gram 谱，零外部语料
# ---------------------------------------------------------------------------

def weight_induced_probes(W, E, norm, n_probes=256, n_power=12, seed=20261129):
    """从 lm_head 权重 W 的 Gram 谱造训练探针，**不读任何语料文件**。

    G = W Wᵀ / ‖W‖² 的主特征向量（幂迭代，纯张量运算）
    ⇒ P:(d,n_probes) 是词表语义流形的正交基（权重诱导，不是文本采样）
    ⇒ X = n ⊙ normalize(E @ P) 是训练输入
    teacher 与 student 在 X 上的 hidden / logit 对齐 = 监督信号
    """
    rng = np.random.default_rng(seed)
    d = W.shape[1]
    # 用 W 的列空间 Gram（d×d，与 V 无关，7B 也不炸内存）
    G = (W.T @ W).astype(np.float32) / max(W.shape[0], 1)
    # 幂迭代求主特征向量（确定性，无随机语料）
    Q = []
    for k in range(n_probes):
        v = rng.normal(0, 1, d).astype(np.float32)
        for _ in range(n_power):
            v = G @ v
            v /= (np.linalg.norm(v) + 1e-12)
        # 与已求基正交化（Gram-Schmidt）
        for q in Q:
            v -= float(v @ q) * q
        v /= (np.linalg.norm(v) + 1e-12)
        Q.append(v)
    P = np.stack(Q, axis=1)                       # (d, n_probes) 权重 Gram 谱正交基
    # 探针 = P 的列（每条是一个 d 维向量，可直接喂主干），
    # 不是 E@P 再截断 —— 后者会把维度塌到 n_probes，是 v15 初版的真 bug。
    X = P.T.copy()                                # (n_probes, d)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = X * np.asarray(norm, np.float32)[None, :]   # RMSNorm 权重缩放
    # E 只用于证明「embedding 侧也在权重空间里」，不参与探针生成
    _ = E
    return dict(P=P.astype(np.float32), X=X.astype(np.float32),
                gram_shape=list(G.shape), n_probes=n_probes,
                X_is_d_dimensional=bool(X.shape[1] == d),
                source="lm_head.weight Gram spectrum ONLY (no corpus, "
                       "no tokenizer, no external text)",
                deterministic=True)


def seven_gates(arch: Arch, verdict: dict):
    """七道门槛，全部要 True 才写 ALL_GATES=True；不事后放宽。"""
    g = {
        "G1_no_attention_in_chain": verdict.get("no_attention_ops", False),
        "G2_inherit_shape_exact": verdict.get("inherit_shape_exact", False),
        "G3_o1_state_constant": verdict.get("o1_constant", False),
        "G4_no_prefix_collapse": verdict.get("cross_probe_cos_min", 1.0) < 0.99,
        "G5_weight_only_supervision": verdict.get("weight_only", False),
        "G6_parallel_scan_equiv": verdict.get("scan_passed", False),
        "G7_24h_budget_declared": verdict.get("t_step_measured", False),
    }
    return dict(gates=g, ALL_GATES=all(g.values()))


if __name__ == "__main__":
    import sys
    cfg = json.load(open(sys.argv[1] if len(sys.argv) > 1
                         else "/data/workspace/output/v10_fresh/config.json",
                         encoding="utf-8"))
    a = Arch.from_config(cfg)
    p = a.params()
    print(json.dumps(dict(arch=asdict(a), params=p,
                          vram_f32=a.vram("f32"), vram_bf16=a.vram("bf16"),
                          vram_nf4=a.vram("nf4"),
                          steps_if_2s=a.steps_24h(2.0),
                          scan=scan_equivalence()),
                     ensure_ascii=False, indent=2))
