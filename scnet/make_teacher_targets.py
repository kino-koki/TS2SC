#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16GB 单卡 · 离线生成 teacher 序列级监督信号 → teacher_targets.npz

**teacher 只在这个脚本里跑，不进 student 推理链** ⇒ 训练仍是非 hybrid。
监督信号 = 最终 logits（软目标 KL）+ 最终 hidden（方向 cos），
不用 teacher 逐层 attention 的 (h,a) 配对（v12.1 已证该配对在分叉后不存在）。

输出 npz 三个数组（与 scnet_gpu_train.py 的读取契约完全一致）：
    ids     (N, L) int64    定长 token id（pad 到 L，attention_mask 由 pad_id 推断）
    logits  (N, V) float32  teacher 最终位置 logits，V=130560
    hidden  (N, d) float32  teacher 最终位置 hidden，d=1536

显存：teacher BF16 ≈ 2.0 GB；逐条 no_grad forward，峰值 < 3 GB。
磁盘：N=512 时 logits 512×130560×4 ≈ 267 MB（可用 --fp16-logits 减半）。

用法（E-Shell）：
    python3 make_teacher_targets.py --teacher ./teacher_hf \
        --corpus corpus.txt --out teacher_targets.npz --n 512
不带 --corpus 时用内置多语言探针语料（仅够 smoke，不足以谈能力不劣）。
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np

BUILTIN = [
    "中国的首都是北京。", "一加一等于二。", "太阳从东方升起。",
    "请把「你好」翻译成英文：Hello。", "What is 2+2? It is 4.",
    "The capital of France is Paris.", 'How do you say "thank you" in Chinese? 谢谢。',
    "日本の首都は東京です。", "水的化学式是 H2O。", "地球绕太阳公转。",
    "Le ciel est bleu.", "Bonjour, comment allez-vous?", "Ich heiße Yuanbao.",
    "Machine learning uses gradient descent.", "Transformers use self-attention.",
    "RMSNorm 归一化隐藏状态。", "SwiGLU 是门控前馈激活。", "RoPE 编码相对位置。",
    "GQA 共享键值头以降低显存。", "O(1) 状态意味着与序列长度无关。",
    "The user asks a short question; answer concisely.",
    "用户让我用一句话介绍自己，这个问题很简单直接。",
    "嗯，用户问的是中国的首都是哪个城市。", "We are asked: what is two plus two?",
    "首先，用户要求列出三个中国城市：北京、上海、广州。",
] * 24  # 内置 576 条，仅用于走通管线


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="HF 目录（assemble_teacher.py 产出）")
    ap.add_argument("--corpus", default=None, help="每行一条纯文本语料")
    ap.add_argument("--out", default="teacher_targets.npz")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--fp16-logits", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("GPU REQUIRED (16GB is plenty; CPU too slow for teacher forward)")
    print(f"[gpu] {torch.cuda.get_device_name(0)} "
          f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")

    tok = AutoTokenizer.from_pretrained(a.teacher, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.teacher, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, trust_remote_code=True).to(a.device).eval()
    V = model.config.vocab_size
    d = model.config.hidden_size
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"[teacher] V={V} d={d} dtype=BF16 pad={pad}")

    if a.corpus:
        lines = [l.strip() for l in open(a.corpus, encoding="utf-8") if l.strip()]
    else:
        lines = BUILTIN
        print("[corpus] BUILTIN probe corpus — smoke only, NOT ability claim")
    lines = (lines * (a.n // len(lines) + 1))[:a.n]

    ids = np.full((len(lines), a.L), pad, np.int64)
    lg = np.empty((len(lines), V), np.float16 if a.fp16_logits else np.float32)
    hd = np.empty((len(lines), d), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i, text in enumerate(lines):
            enc = tok(text, add_special_tokens=True, truncation=True,
                      max_length=a.L, return_tensors="pt")
            seq = enc["input_ids"][0]
            L = min(len(seq), a.L)
            ids[i, :L] = seq[:L].numpy()
            out = model(input_ids=seq.unsqueeze(0).to(a.device),
                        output_hidden_states=True, use_cache=False)
            lg[i] = out.logits[0, -1].float().cpu().numpy().astype(lg.dtype)
            hd[i] = out.hidden_states[-1][0, -1].float().cpu().numpy()
            if (i + 1) % 64 == 0:
                print(f"  [{i+1}/{len(lines)}] {time.time()-t0:.1f}s "
                      f"mem={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                      flush=True)
    np.savez(a.out, ids=ids, logits=lg, hidden=hd,
             pad_id=np.int64(pad), vocab=np.int64(V), d=np.int64(d),
             schema=np.array("TS2SC/v14-teacher-sequence-targets"))
    print(f"[done] {a.out} {os.path.getsize(a.out)/2**20:.1f} MiB "
          f"N={len(lines)} L={a.L} | {time.time()-t0:.1f}s")
    print("  teacher 已退出；后续 student 训练不再加载 teacher ⇒ 非 hybrid")


if __name__ == "__main__":
    main()
