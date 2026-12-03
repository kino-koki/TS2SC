# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""分片、可分次、可恢复的 TS2SC 迁移驱动（A2.x 通用版）.

目标很朴素：**今天跑不完、明天接着跑，也不能出错**。

* 按 shard 提交：一个 shard 迁完就落盘 + 更新 ``state.json``；先写 ``.part``
  再 ``os.replace``，进程被杀也不会留下半个文件；
* 幂等：重启读 ``state.json``，完成的 shard 直接跳过；同一 shard 重跑结果一致
  （映射是确定性的，SGC 占位张量也按固定公式初始化，不含随机量）；
* 可审计：每个 shard 记 ``kept / replaced / skipped`` 与逐位校验结果。

搬运策略（A2.0 协议）：

| 张量类别 | 处理 | 原因 |
|---|---|---|
| embedding / lm_head / norm / FFN | **原样拷贝** | 知识主体在这里 |
| 注意力（q/k/v/o、linear_attn） | **替换**为 SGC mixer 占位 | 注意力正是要换掉的 |
| 视觉 / 视频塔 | 默认**跳过**（``--with-visual`` 才搬） | 先保文本，塔后接 |

别人最容易忽略的一步是**逐位校验**：``kept`` 的张量必须 ``torch.equal`` 全等。
"迁过去了但数值变了"是最难排查的知识损失，必须当场失败。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file, save_file

from .arch_probe import probe, LAYER_PAT

__all__ = ["Policy", "classify", "sgc_stub", "migrate_shard", "run", "load_state"]

ATTN_MARKS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv", "wq", "wk",
              "wv", "wo", "linear_attn")
VISUAL_RE = re.compile(r".*(visual|vision|video|audio)\.", re.I)
KEEP_MARKS = ("embed_tokens", "lm_head", "norm", "mlp", "gate", "up_proj", "down_proj")


@dataclass
class Policy:
    with_visual: bool = False
    bases: int = 64                     # SGC 每层振荡器数 M
    rank: int = 0                       # >0 时 mixer 用低秩分解，省显存


def classify(name: str, policy: Policy) -> str:
    """返回 keep / attn / visual / skip."""
    if VISUAL_RE.match(name):
        return "visual" if policy.with_visual else "skip"
    if any(m in name for m in ATTN_MARKS):
        return "attn"
    if any(m in name for m in KEEP_MARKS):
        return "keep"
    return "keep"                        # 未知但非注意力：默认原样搬（保守）


def sgc_stub(layer: int, hidden: int, bases: int) -> Dict[str, torch.Tensor]:
    """按固定公式生成 SGC mixer 的占位参数（确定性，重跑逐位一致）.

    * ``theta``：M 个基的角频率，按对数均匀铺开；
    * ``log_decay``：每个基的衰减，初值 -2（相当于 ρ≈0.88），训练会改；
    * ``in_proj`` / ``out_proj``：单位初始化，保证迁移初始时刻残差接近恒等，
      不至于一上来就把表示打散。
    """
    k = torch.arange(bases, dtype=torch.float32)
    theta = 2 * math.pi * torch.exp(k / bases * math.log(64.0)) / 64.0
    log_decay = torch.full((bases,), -2.0)
    eye = torch.eye(hidden, dtype=torch.float32)
    return {
        f"layers.{layer}.sgc.theta": theta,
        f"layers.{layer}.sgc.log_decay": log_decay,
        f"layers.{layer}.sgc.in_proj.weight": eye.clone(),
        f"layers.{layer}.sgc.out_proj.weight": eye.clone(),
    }


def migrate_shard(src: str, dst: str, policy: Policy) -> Dict[str, object]:
    """迁一个 shard；返回统计。目标文件先写 .part 再原子替换."""
    sd = load_file(src)
    out: Dict[str, torch.Tensor] = {}
    kept = replaced = skipped = 0
    layers_done: set = set()
    # 先算每层注意力张量的真实 hidden（k_proj 最窄，直接拿它当 hidden 会做错）
    layer_hidden: Dict[int, int] = {}
    for name, t in sd.items():
        m = LAYER_PAT.search(name)
        if m and any(x in name for x in ATTN_MARKS) and t.dim() >= 1:
            li = int(m.group(1))
            layer_hidden[li] = max(layer_hidden.get(li, 0), int(t.shape[-1]))
    for name, t in sd.items():
        kind = classify(name, policy)
        if kind == "keep":
            out[name] = t
            kept += 1
        elif kind == "attn":
            # 注意力的权重直接丢弃；同层只生成一次 SGC 占位
            m = LAYER_PAT.search(name)
            if m:
                layer = int(m.group(1))
                if layer not in layers_done and ".weight" in name:
                    layers_done.add(layer)
                    hidden = layer_hidden.get(layer, 0)
                    if hidden:
                        out.update(sgc_stub(layer, hidden, policy.bases))
            replaced += 1
        elif kind == "visual":
            out[name] = t
            kept += 1
        else:
            skipped += 1
    part = dst + ".part"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, part,
              metadata={"format": "pt", "ts2sc": "a2.x"})
    os.replace(part, dst)
    return {"src": os.path.basename(src), "dst": os.path.basename(dst),
            "kept": kept, "replaced": replaced, "skipped": skipped,
            "bytes": os.path.getsize(dst)}


def verify_shard(src: str, dst: str, policy: Policy) -> Dict[str, object]:
    """kept 张量逐位比对；任何不一致都要能定位到张量名."""
    a = load_file(src)
    b = load_file(dst)
    bad: List[str] = []
    n = 0
    for name, t in a.items():
        if classify(name, policy) != "keep":
            continue
        n += 1
        if name not in b or not torch.equal(t, b[name]):
            bad.append(name)
    return {"checked": n, "mismatch": bad[:10], "n_mismatch": len(bad),
            "ok": not bad}


def load_state(path: str) -> Dict[str, object]:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "shards": []}


def _save_state(path: str, st: Dict[str, object]) -> None:
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def run(src_dir: str, dst_dir: str, policy: Policy, resume: bool = True,
        verify: bool = True, limit: int = 0) -> Dict[str, object]:
    os.makedirs(dst_dir, exist_ok=True)
    info = probe(src_dir)
    state_path = os.path.join(dst_dir, "state.json")
    st = load_state(state_path) if resume else {"done": [], "shards": []}
    done = set(st.get("done", []))
    all_shards = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
    shards = all_shards[:limit] if limit else all_shards
    total = len(all_shards)
    t0 = time.time()
    for i, s in enumerate(shards):
        base = os.path.basename(s)
        if base in done:
            print(f"[skip] {base} (already done)", flush=True)
            continue
        dst = os.path.join(dst_dir, base)
        rec = migrate_shard(s, dst, policy)
        if verify:
            v = verify_shard(s, dst, policy)
            rec["verify"] = v
            if not v["ok"]:
                raise RuntimeError(f"bit-exact check failed on {base}: {v['mismatch']}")
        st["shards"].append(rec)
        st["done"].append(base)
        st["arch"] = {"hidden": info.hidden, "layers": info.layers,
                      "vocab": info.vocab, "visual_tensors": info.visual_tensors}
        st["elapsed_s"] = round(time.time() - t0, 1)
        _save_state(state_path, st)
        print(f"[ok] {base}: kept={rec['kept']} replaced={rec['replaced']} "
              f"skipped={rec['skipped']}", flush=True)
    return {"arch": st.get("arch"), "shards_done": len(st["done"]),
            "total_shards": total, "state": state_path,
            "complete": len(st["done"]) >= total}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--with-visual", action="store_true")
    ap.add_argument("--bases", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="只迁前 N 个分片（试跑）")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args(argv)
    out = run(a.src, a.dst, Policy(with_visual=a.with_visual, bases=a.bases),
              resume=not a.no_resume, verify=not a.no_verify, limit=a.limit)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
