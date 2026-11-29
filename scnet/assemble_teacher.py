#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把模型仓 teacher_shards/ 的 66 个 32MiB 子片拼回 22 个上游 safetensors 分片，
   产出标准 HF 目录（可被 AutoModelForCausalLM.from_pretrained 直接加载）。

用法（在 E-Shell 里，已 clone 仓之后）：
    python3 assemble_teacher.py --repo ./MiniCPM5-1B-TS2SC --out ./teacher_hf

只做拼接 + 逐片 git blob sha1 / 长度校验，不改一个字节。
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil


def git_blob_sha1(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="./teacher_hf")
    a = ap.parse_args()
    src = os.path.join(a.repo, "teacher_shards")
    man = json.load(open(os.path.join(src, "MANIFEST.json"), encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)

    # 小文件复制成 HF 目录
    for f in ("config.json", "generation_config.json",
              "model.safetensors.index.json",
              "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "chat_template.jinja"):
        p = os.path.join(a.repo, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(a.out, f))
            print(f"[copy] {f}")
        else:
            print(f"[WARN] {f} missing — tokenizer may be incomplete")

    idx = json.load(open(os.path.join(a.repo, "model.safetensors.index.json"),
                         encoding="utf-8"))
    shard_names = sorted(set(idx["weight_map"].values()))
    print(f"[index] {len(idx['weight_map'])} tensors / {len(shard_names)} shards")

    ok = 0
    for i, rec in enumerate(man["upstream_shards"]):
        parts = []
        j = 0
        while True:
            p = os.path.join(src, f"part_{i:02d}_{j:02d}.bin")
            if not os.path.exists(p):
                break
            parts.append(open(p, "rb").read())
            j += 1
        buf = b"".join(parts)
        if len(buf) != rec["bytes"]:
            raise SystemExit(f"shard {i}: length {len(buf)} != {rec['bytes']}")
        if git_blob_sha1(buf) != rec["git_blob_sha1"]:
            raise SystemExit(f"shard {i}: git blob sha1 MISMATCH")
        name = shard_names[i]
        open(os.path.join(a.out, name), "wb").write(buf)
        ok += 1
        print(f"[shard {i:02d}/{len(man['upstream_shards'])}] {name} "
              f"{len(buf)/2**20:.1f} MiB sha OK")

    print(f"[done] {ok}/{len(man['upstream_shards'])} shards -> {a.out}")
    print("  now: AutoModelForCausalLM.from_pretrained('./teacher_hf', "
          "torch_dtype=torch.bfloat16)")


if __name__ == "__main__":
    main()
