# E-Shell · 16GB 单卡怎么做（粘贴即跑）

日期 2026-11-29 · 先纠两个错，再给命令

---

## 0. 先纠错（我上一轮说错的）

| 我上轮说的 | 实际 |
|---|---|
| `scnet_deploy.py ... --train` | **脚本没有 `--train` 参数**，只有 `--wait`。E-Shell 路线根本不用 deploy 脚本，别跑它 |
| 「作业包已就绪」 | **`teacher_targets.npz` 当时根本没生成**，直接 sbatch 会在第一行读 npz 就崩 |

这一轮补齐了：`assemble_teacher.py`、`make_teacher_targets.py`、修好的 `scnet_submit.sh`，
以及 `scnet_gpu_train.py` 新增 `--teacher-dir`（**逐位继承 123 个非注意力张量**，
否则 student 是随机初始化，那是「从头训练」不是「迁移」）。

---

## 1. 本地那个迁移到底成了没（直答）

**分三层，别混：**

| 层 | 状态 | 证据 |
|---|---|---|
| ① 非 hybrid 纯架构迁移 | ✅ **成了** | 96 个 `self_attn` 从推理链摘除、0 个加载、123 个非注意力张量逐位继承、`no_attention_ops=True`、`hybrid_residual_T=False`、10M idle 0.0014s 状态恒定 2,044,048,128 B |
| ② 纯主干**会答题** | ✅ **成了（闭集）** | v13.1：`北京` / `2` / `东` / `Hello` / `4` / `Paris` / `谢谢` / `東京` 8/8，单 token 后 EOS，无复读无乱码，跨题 hidden cos 0.517–0.829（v11 是 0.999999 坍缩） |
| ③ **严格保留原模型能力** | ❌ **没成** | v12.1 train cos 0.9997 → 端到端 0.115、argmax 1/8；v13.1 held-out 2/5，跑前门槛写死 ≥3 ⇒ `ONPOLICY_WORKS=False`、`THREE_CONSTRAINTS_MET=False` |

**所以：架构迁移成了，能力保留没成。** 差的就是 GPU 上这一轮蒸馏。
CPU 上做不到——不是调参，是 24 层高增益读出把轨迹漂移指数放大（谱范数 mean 20 / max 53，`(1.1)^24=9.85×`，cos 上界 0.102 vs 实测 0.115）。

---

## 2. 16GB 显存够不够（算给你看）

```
student 参数 F32
  embed      130560×1536×4  = 765 MiB
  lm_head    130560×1536×4  = 765 MiB
  24×FFN     24×3×4608×1536×4 ≈ 1,899 MiB
  谱核/LN/门控                 ≈   60 MiB
  -------------------------------- 合计 ≈ 3.5 GiB
teacher BF16（只在离线阶段，单独进程）  ≈ 2.0 GiB
训练峰值 = 3.5 + LoRA/LN/M0/R' 梯度与 AdamW(<0.1) + bs16 activations(<0.5)
         ≈ 4.2 GiB
```

**16 GiB 绰绰有余，不需要任何省显存技巧。** `BS=32` 甚至 `64` 都能开。
teacher 与学生**不同时驻留**（`make_teacher_targets.py` 跑完就退出），所以不会 5.5 GiB 叠加。

---

## 3. E-Shell 里粘贴这 5 步

### 第 1 步 · 拿代码和权重（约 2–3 分钟）

```bash
cd ~
git clone https://github.com/kino-koki/TS2SC.git ts2sc_src
git clone https://github.com/kino-koki/MiniCPM5-1B-TS2SC.git model_repo
mkdir -p v14 && cd v14
cp ~/ts2sc_src/scnet/*.py ~/ts2sc_src/scnet/*.sh .
chmod +x *.sh
python3 -c 'import torch,transformers,safetensors;print("deps OK",torch.__version__)'
```

缺依赖就补（按集群实际 module 来，别硬装）：
```bash
module avail 2>&1 | grep -i -E "torch|cuda|python"
pip install --user torch transformers safetensors accelerate 2>/dev/null || true
```

### 第 2 步 · 拼 teacher 权重（2.01 GiB，逐片 git blob sha1 校验）

```bash
python3 assemble_teacher.py --repo ~/model_repo --out ./teacher_hf
ls -lh ./teacher_hf | head
```

产出标准 HF 目录：`config.json` + `model.safetensors.index.json` + 22 分片 + tokenizer 文件。
**`tokenizer.json` 已补推到模型仓**（本轮新增，零删除），clone 即可拿到。

### 第 3 步 · 离线生成 teacher 监督（关键，之前缺的就是这个）

```bash
# 档 A：内置探针语料，512 条，约 5–10 分钟 —— 先把管线跑通
python3 make_teacher_targets.py --teacher ./teacher_hf \
    --out teacher_targets.npz --n 512 --L 32 --fp16-logits
```

要真做能力保留，用你自己的语料（每行一条，越多越好）：
```bash
python3 make_teacher_targets.py --teacher ./teacher_hf \
    --corpus /你的/语料.txt --out teacher_targets.npz --n 50000 --L 64 --fp16-logits
```

teacher 只在这里跑，脚本退出后 student 训练**不再加载 teacher** ⇒ 仍是非 hybrid。

### 第 4 步 · 提交训练（先 `sinfo` 看分区名）

```bash
sinfo                       # 记下可用分区，例如 gpu / a100 / normal
sbatch -p <分区名> scnet_submit.sh
squeue -u zhuxinyi818
```

`scnet_submit.sh` 内已带 `--teacher-dir ./teacher_hf`，会打印：
```
[inherit] COPY 123 non-attn tensors | SKIP 96 self_attn tensors
```
**看到这行才叫「迁移」**；如果没有（随机初始化），那只是从头训练。

### 第 5 步 · 收结果

```bash
cat scnet_v14_<作业号>.out | tail -40
cat ./scnet_out/scnet_gpu_verdict.json
ls -lh ./scnet_out/scnet_gpu_ckpt.pt
```

把 `scnet_gpu_verdict.json` 和 `scnet_gpu_ckpt.pt` 传回来，我接手验纯度 C1–C8、
O(1)/10M、跨语言答题和七道门槛。

---

## 4. 三档目标，别把 A 当成 C

| 档 | 数据 | 时长(16GB) | 能说什么 |
|---|---|---|---|
| **A** | 512 条 / 2–5k steps | ~10–20 分钟 | 管线通、七道门槛出 verdict、纯度/O(1) 复验 |
| **B** | 5–10 万条 / 20k steps | ~2–4 小时 | held-out 明显提升、闭集外措辞泛化 |
| **C** | 30–50M token / 多卡数天 | 数天 | **才是「严格保留原模型能力」**，需配对 Wilson CI + ppl |

**16GB 单卡现实地能到 A/B，不能单独证 C。** 我不会拿档 A 的 8 题 argmax 冒充能力不劣。

---

## 5. 硬边界（不松）

- `scnet_gpu_train.py` 本沙盒 **NOT_EXECUTED**：无 torch、无 GPU、无网络放行，**没有 checkpoint、没有分数**。
- 继承是 **BF16→F32 无损值等价，不是逐字节相同**（`byte_identical=False` 已写进 verdict）。
- 谱核 `A/B/C` 是 `register_buffer`，不进 optimizer ⇒ Toeplitz / FFT↔IIR / O(1) 全程保住。
- `M0` 只在 final hidden 输入侧、`R'` 只在 readout，**都不回写转移矩阵** ⇒ 静态核没被训坏。
- 模型仓 `6f6587f804bf` 仍不动；源码仓只新增，零删除。
