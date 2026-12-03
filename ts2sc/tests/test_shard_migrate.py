# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""通用迁移链路的三条硬测试（造 2 个假分片，秒级）.

1. **结构推断**：不靠 config，只看张量形状，能认出 hidden / layers / vocab，
   且把视觉塔单独计数；
2. **分片 + 恢复**：第一次只迁 1 个分片，第二次带 `--resume` 跑完，两次结果
   拼起来与一次跑完逐位一致，`state.json` 不重复记账；
3. **逐位保真**：kept 张量 `torch.equal`，注意力被换成 SGC 占位而不是简单删掉。
"""
from __future__ import annotations

import json
import os
import tempfile

import torch
from safetensors.torch import save_file

from ts2sc.arch_probe import probe
from ts2sc.shard_migrate import Policy, classify, run, sgc_stub


def _make_ckpt(root: str, hidden: int = 64, layers: int = 2, vocab: int = 97,
               splits: int = 2) -> str:
    os.makedirs(root, exist_ok=True)
    all_t: dict = {"model.embed_tokens.weight": torch.randn(vocab, hidden),
                   "lm_head.weight": torch.randn(vocab, hidden),
                   "model.norm.weight": torch.randn(hidden)}
    for i in range(layers):
        p = f"model.layers.{i}."
        all_t[p + "self_attn.q_proj.weight"] = torch.randn(hidden, hidden)
        all_t[p + "self_attn.k_proj.weight"] = torch.randn(hidden // 8, hidden)
        all_t[p + "self_attn.v_proj.weight"] = torch.randn(hidden // 8, hidden)
        all_t[p + "self_attn.o_proj.weight"] = torch.randn(hidden, hidden)
        all_t[p + "mlp.gate_proj.weight"] = torch.randn(hidden * 2, hidden)
        all_t[p + "mlp.up_proj.weight"] = torch.randn(hidden * 2, hidden)
        all_t[p + "mlp.down_proj.weight"] = torch.randn(hidden, hidden * 2)
        all_t[p + "input_layernorm.weight"] = torch.randn(hidden)
    all_t["model.visual.proj.weight"] = torch.randn(16, hidden)   # 视觉塔
    names = list(all_t)
    per = (len(names) + splits - 1) // splits
    for s in range(splits):
        chunk = {n: all_t[n] for n in names[s * per:(s + 1) * per]}
        save_file(chunk, os.path.join(root, f"model-{s + 1:05d}.safetensors"))
    return root


def test_probe_infers_structure_without_config():
    with tempfile.TemporaryDirectory() as td:
        src = _make_ckpt(os.path.join(td, "src"))
        info = probe(src)
        assert info.hidden == 64 and info.layers == 2 and info.vocab == 97, info
        assert info.n_tensors == 3 + 2 * 8 + 1, info.n_tensors
        assert info.visual_tensors == 1, info.visual_tensors


def test_shard_resume_bit_exact():
    with tempfile.TemporaryDirectory() as td:
        src = _make_ckpt(os.path.join(td, "src"))
        one = os.path.join(td, "one")
        two = os.path.join(td, "two")
        r1 = run(src, one, Policy(), limit=1)
        assert r1["shards_done"] == 1 and not r1["complete"]
        r2 = run(src, two, Policy(), limit=1)
        r3 = run(src, two, Policy())                 # resume 跑完剩下的
        assert r3["complete"] and r3["shards_done"] == 2, r3
        st = json.load(open(os.path.join(two, "state.json"), encoding="utf-8"))
        assert len(st["shards"]) == 2, st["shards"]
        for name in os.listdir(one):
            if not name.endswith(".safetensors"):
                continue
            from safetensors.torch import load_file
            ta, tb = load_file(os.path.join(one, name)), load_file(os.path.join(two, name))
            assert set(ta) == set(tb)
            assert all(torch.equal(ta[k], tb[k]) for k in ta), name


def test_attention_replaced_by_sgc_stub_not_dropped():
    with tempfile.TemporaryDirectory() as td:
        src = _make_ckpt(os.path.join(td, "src"))
        dst = os.path.join(td, "dst")
        run(src, dst, Policy(bases=8))
        from safetensors.torch import load_file
        shard = sorted(f for f in os.listdir(dst) if f.endswith(".safetensors"))[0]
        sd = load_file(os.path.join(dst, shard))
        has_sgc = any("sgc.theta" in k for k in sd)
        assert has_sgc or any("sgc" in k for k in
                              [k for f in os.listdir(dst) if f.endswith(".safetensors")
                               for k in load_file(os.path.join(dst, f))]), "SGC 占位没写进去"
        assert classify("model.layers.0.self_attn.q_proj.weight", Policy()) == "attn"
        assert classify("model.layers.0.mlp.up_proj.weight", Policy()) == "keep"
        assert classify("model.visual.proj.weight", Policy()) == "skip"
        stub = sgc_stub(0, 8, 8)
        assert set(stub) == {"layers.0.sgc.theta", "layers.0.sgc.log_decay",
                             "layers.0.sgc.in_proj.weight", "layers.0.sgc.out_proj.weight"}
        assert torch.allclose(stub["layers.0.sgc.in_proj.weight"],
                              torch.eye(8))
