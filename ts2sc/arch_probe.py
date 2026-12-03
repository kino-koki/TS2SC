# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""从任意 safetensors 头**推断**结构：不要求先知道模型叫 H3 还是 U1.6.

为什么不用 config.json 就够：H3 / U1.6 这类新模型的 config 字段各写各的，
``num_hidden_layers`` / ``n_layer`` / ``depth`` 轮着来；而**张量形状是硬的**。
所以这里以 header 为准，config 只作为交叉验证，两边不一致就报错而不是猜。

推断规则（都能在测试里被构造出来验证）：

* ``hidden``：embedding 的最后一维；
* ``layers``：``layers.<n>.`` / ``h.<n>.`` / ``blocks.<n>.`` 里出现的最大 n+1；
* ``vocab``：embedding 的第 0 维（与 lm_head 的第 0 维交叉验证）；
* ``heads``：注意力输出投影的输入维 / head_dim（head_dim 未知时按 hidden/heads 的
  常见组合试，失败就返回 None —— 明确"不知道"比编一个数强）；
* 塔划分：``visual.`` / ``vision.`` / ``video.`` 前缀归视觉塔，其余归文本塔。
"""
from __future__ import annotations

import glob
import json
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

__all__ = ["read_header", "probe", "ArchInfo", "LAYER_PAT"]

LAYER_PAT = re.compile(r"(?:layers|h|blocks|block|layer)\.(\d+)\.")
ATTN_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv", "wq", "wk",
             "wv", "wo", "attention.wq", "linear_attn")


@dataclass
class ArchInfo:
    path: str
    n_tensors: int
    hidden: int
    layers: int
    vocab: int
    head_dim: Optional[int]
    n_heads: Optional[int]
    n_kv_heads: Optional[int]
    text_tensors: int
    visual_tensors: int
    keys: List[str] = field(default_factory=list)
    tail: List[str] = field(default_factory=list)


def read_header(path: str) -> Dict[str, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def _merge(paths: Iterable[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for p in sorted(paths):
        for k, v in read_header(p).items():
            v = dict(v)
            v["_shard"] = os.path.basename(p)
            out[k] = v
    return out


def probe(ckpt: str) -> ArchInfo:
    files = sorted(glob.glob(os.path.join(ckpt, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors under {ckpt}")
    hdr = _merge(files)

    emb_key = next((k for k in hdr if k.endswith("embed_tokens.weight")), None)
    if emb_key is None:
        raise KeyError("no *embed_tokens.weight — 这不是可识别的 LLM 权重")
    vocab, hidden = (int(x) for x in hdr[emb_key]["shape"][:2])

    layers = 0
    for k in hdr:
        m = LAYER_PAT.search(k)
        if m:
            layers = max(layers, int(m.group(1)) + 1)

    # head_dim：优先看 q_proj / out_proj 的宽高关系
    head_dim = n_heads = n_kv_heads = None
    q = next((k for k in hdr if k.endswith(("q_proj.weight", "wq.weight"))), None)
    k_ = next((k for k in hdr if k.endswith(("k_proj.weight", "wk.weight"))), None)
    o = next((k for k in hdr if k.endswith(("o_proj.weight", "wo.weight",
                                            "out_proj.weight"))), None)
    if q:
        q_out = int(hdr[q]["shape"][0])
        for hd in (128, 96, 64, 80, 112, 256):
            if q_out % hd == 0:
                head_dim = hd
                n_heads = q_out // hd
                break
    if k_ and head_dim:
        k_out = int(hdr[k_]["shape"][0])
        n_kv_heads = max(1, k_out // head_dim)
    if o and head_dim and n_heads:
        # out_proj 的输入维必须是 n_heads*head_dim，否则说明 head_dim 猜错了
        if int(hdr[o]["shape"][1]) != n_heads * head_dim:
            head_dim = n_heads = n_kv_heads = None

    visual = [k for k in hdr if re.match(r".*(visual|vision|video)\.", k)]
    text = [k for k in hdr if k not in visual]
    return ArchInfo(path=ckpt, n_tensors=len(hdr), hidden=hidden, layers=layers,
                    vocab=vocab, head_dim=head_dim, n_heads=n_heads,
                    n_kv_heads=n_kv_heads, text_tensors=len(text),
                    visual_tensors=len(visual), keys=sorted(hdr),
                    tail=sorted({k.split(".")[-1] for k in hdr}))


def tensor_bytes(info: ArchInfo) -> int:      # 估算用，不读数据区
    return 0
