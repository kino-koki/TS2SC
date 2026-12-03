# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""TS2SC 的架构登记表：把「任意架构」拆成能核对的几个字段.

这张表的作用不是"支持某几个模型"，而是让迁移器在**没见过某个模型**的时候也能
工作：先用 :func:`ts2sc.arch_probe.probe` 从 safetensors 头读出真实形状，再来这里
找最接近的家族，用家族的 ``attn_keys`` 决定换哪几层、``keep_keys`` 决定哪些原样搬。

字段来源分三档，代码里绝不混：

``official``  —— 官方公开（H3 的 hidden/层数/FFN 来自 AMD ROCm Day-0 表）
``derived``   —— 由参数量反解并标注（U1.6 的 depth=40、latent=16ch）
``probed``    —— 从权重头实测（本机 9B：4096 / 32 层 / 248320 词表 / 333 视觉张量）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = ["ArchSpec", "REGISTRY", "match", "describe"]


@dataclass
class ArchSpec:
    key: str                      # 家族键：llama / qwen3 / h3 / u1_6 / loop9b …
    label: str
    modality: str                 # text / image-gen / video-gen / omni / vlm
    hidden: Optional[int] = None
    layers: Optional[int] = None
    ffn: Optional[int] = None
    vocab: Optional[int] = None
    heads: Optional[int] = None
    head_dim: Optional[int] = None
    params: Optional[float] = None          # 十亿参数
    attn_keys: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "linear_attn"])
    keep_keys: List[str] = field(default_factory=lambda: [
        "embed_tokens", "lm_head", "norm", "mlp", "gate", "up_proj", "down_proj",
        "adaLN", "ada_ln", "t_embedder", "patch_embed"])
    tower_prefixes: List[str] = field(default_factory=lambda: ["visual", "vision", "video"])
    provenance: Dict[str, str] = field(default_factory=dict)
    notes: str = ""


def _p(d: Dict[str, str]) -> Dict[str, str]:
    return d


REGISTRY: Dict[str, ArchSpec] = {
    # ---- 已在真权重上跑通过的（TS2SC A2.0 基线） ----
    "qwen3": ArchSpec(
        key="qwen3", label="Qwen3-0.6B / 4B / 8B（Llama 结构）", modality="text",
        hidden=1024, layers=28, ffn=3072, vocab=151936, heads=16, head_dim=128,
        params=0.6,
        provenance=_p({"hidden": "official", "layers": "official"}),
        notes="A2.0 逐位保留 99.84%；换 mixers 后余弦 0.6659（195 步蒸馏）"),
    "minicpm5": ArchSpec(
        key="minicpm5", label="MiniCPM5-1B", modality="text",
        hidden=1536, layers=24, params=1.0,
        provenance=_p({"hidden": "official"}),
        notes="SimplUnity v2：与 Qwen3-0.6B 融成 1.439B，逐位 81.8%"),
    "loop9b": ArchSpec(
        key="loop9b", label="SenseNova-Loop-9B（本次要恢复训练的）", modality="text",
        hidden=4096, layers=32, vocab=248320, params=9.0,
        provenance=_p({"hidden": "probed", "layers": "probed", "vocab": "probed"}),
        notes="本机 857 张量 / 333 视觉张量；每 token 训练 ≈0.42 s（120.6 GFLOPS 实测）"),

    # ---- 全模态生成 ----
    "h3": ArchSpec(
        key="h3", label="MiniMax-H3（33.1B 全模态生成 DiT）", modality="video-gen",
        hidden=5376, layers=50, ffn=14336, heads=56, head_dim=128, params=33.1,
        attn_keys=["qkv", "q_proj", "k_proj", "v_proj", "o_proj", "attn"],
        keep_keys=["adaLN", "ada_ln", "t_embedder", "patch_embed", "refiner",
                   "text_proj", "audio_proj", "norm", "ffn", "mlp"],
        tower_prefixes=["visual", "vision", "video", "audio"],
        provenance=_p({"hidden": "official", "layers": "official", "ffn": "official",
                       "heads": "official"}),
        notes="实算 33.04B vs 公开 33.1B（0.2%）；谱卷积版 29.54B；单卡 66GB"),
    "u1_6": ArchSpec(
        key="u1_6", label="SenseNova-U1.6（8B MoT 统一理解+生成）", modality="omni",
        hidden=4096, layers=40, ffn=11008, vocab=248320, params=17.53,
        attn_keys=["q_proj", "k_proj", "v_proj", "o_proj", "qkv", "attn"],
        keep_keys=["norm", "mlp", "gate", "up_proj", "down_proj", "adaLN",
                   "t_embedder", "patch_embed", "modality_embed"],
        provenance=_p({"hidden": "derived", "layers": "derived", "ffn": "derived",
                       "params": "official"}),
        notes="depth=40 与 latent 16ch 是反解值（官方未公开），代码与文档都标 derived；谱卷积版 15.88B"),
    "wan22": ArchSpec(
        key="wan22", label="Wan 2.2 TI2V-5B", modality="video-gen", params=5.0,
        provenance=_p({"params": "official"}),
        notes="Apache 2.0；24GB 可跑，蜂群视频生成主力候选"),
    "ltx25": ArchSpec(
        key="ltx25", label="LTX-2.5（原生音视频）", modality="video-gen",
        provenance=_p({}), notes="4K/50fps；音视频同出，适合做「说话人」类片段"),
    "helios": ArchSpec(
        key="helios", label="Helios（PKU，14B）", modality="video-gen", params=14.0,
        provenance=_p({"params": "official"}),
        notes="Apache 2.0；分钟级长视频，单 H100 可跑"),

    # ---- 图像生成 / 理解 ----
    "qwen_image": ArchSpec(
        key="qwen_image", label="Qwen-Image（20B MMDiT 系）", modality="image-gen",
        provenance=_p({}), notes="中文文字渲染强，做「梗图/字卡」首选"),
    "qwen3_vl": ArchSpec(
        key="qwen3_vl", label="Qwen3-VL（视频理解）", modality="vlm",
        provenance=_p({}), notes="H3 的文本条件编码器就是基于它（5120 维）"),
}

_ALIASES = {
    "llama": "qwen3", "qwen2": "qwen3", "qwen3vl": "qwen3_vl", "qwen3-vl": "qwen3_vl",
    "minimax": "h3", "minimax_h3": "h3", "minimax-h3": "h3",
    "u1.6": "u1_6", "u16": "u1_6", "sensenova-u1.6": "u1_6", "sensenova_u1_6": "u1_6",
    "loop": "loop9b", "loop-9b": "loop9b", "sensenova-loop-9b": "loop9b",
    "wan": "wan22", "wan2.2": "wan22", "ltx": "ltx25", "ltx-2.5": "ltx25",
}


def match(model_type: Optional[str] = None, hidden: Optional[int] = None,
          layers: Optional[int] = None) -> Optional[ArchSpec]:
    """按 model_type 优先、形状兜底匹配家族；匹配不到返回 None（不硬套）."""
    if model_type:
        k = _ALIASES.get(model_type.lower().strip(), model_type.lower().strip())
        if k in REGISTRY:
            return REGISTRY[k]
    best, best_score = None, 0.0
    for spec in REGISTRY.values():
        score = 0.0
        if hidden and spec.hidden:
            score += 1.0 if hidden == spec.hidden else -1.0
        if layers and spec.layers:
            score += 1.0 if layers == spec.layers else -0.5
        if score > best_score:
            best, best_score = spec, score
    return best if best_score >= 1.5 else None


def describe(spec: ArchSpec) -> str:
    prov = ", ".join(f"{k}={v}" for k, v in spec.provenance.items()) or "无公开字段"
    return (f"{spec.label}｜{spec.modality}｜"
            f"d={spec.hidden} L={spec.layers} ffn={spec.ffn} "
            f"params≈{spec.params}B｜来源: {prov}\n  {spec.notes}")
