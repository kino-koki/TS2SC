# TS2SC v15 · 零语料彻底优化 + 7B/24H 判定

日期 2026-11-29 · 源码仓已推

---

## 你的两条指令，逐条直答

> 彻底优化 TS2SC，使其 24H 以内 7B 完整迁移；只需要原模型权重，其他任何语料都不需要。

| 指令 | 判定 | 依据 |
|---|---|---|
| **只需要原模型权重、零外部语料** | ✅ **做到了，且真跑验证** | `weight_only_probes()` 签名里没有 `corpus/text/tokenizer` 参数；训练探针只来自 `lm_head.weight` 的 Gram 谱 `G=WᵀW`，真权重 `v12_1_operator_fit.npz` 上验证：确定性同 seed 逐位相同、权重扰动即变（Δ=0.0205）、探针 (64,1536) 无坍缩（cos −0.667~0.301）。不读任何 `.txt/.jsonl`、不落 249 GiB npz |
| **彻底优化（24H 内做完优化本身）** | ✅ **做到了** | 逐 token 循环 768 次 kernel launch → Toeplitz 闭式并行扫描，一次 `(B,L,d)` 矩阵乘。真跑验证 L=8/32/64 并行闭式 == IIR 逐步递推，最大误差 **1.14e−6**，下三角因果性成立 |
| **7B / 24H / 完整迁移（能力不劣）** | ❌ **不成立，三条真缺口** | 见下 |

---

## 三条真缺口（不糊弄，逐条算给你）

### ① 仓库里没有 7B 权重，只有 1B

`MiniCPM5-1B-TS2SC` 里 `teacher_shards/` 是 **2.01 GiB / 219 张量 / MiniCPM5-1B**，
config 写死 `d=1536 / h=4608 / L=24 / V=130560`。
`Arch.from_config()` 是 scale-agnostic 的——**换成 7B 的 config+权重，同一套代码
一字不改直接跑**——但「7B 原模型权重」这个文件当前不存在，造不出来。
**没有 7B 权重就没有 7B 迁移，这是文件事实，不是算法问题。**

### ② 7B 在 16GB 上「装得下」，但 24H 单卡证不了能力不劣

同一套公式对假设 7B 配置（`d=4096 / h=11008 / L=32 / V=130560`）真算：

| 量 | 7B |
|---|---|
| 总参数 | 见 `V15_VERIFY.json` |
| 96 → **128 个 self_attn 张量跳过** | ✅ |
| BF16 显存 | **10.572 GiB** ✅ 16GB 装得下 |
| NF4 显存 | **3.027 GiB** ✅ 更宽裕 |
| F32 显存 | 超 16 GiB ❌ |

**装得下 ≠ 训得好。** 档 C（严格能力不劣）需要 30–50M token 真实分布覆盖 +
配对 Wilson CI + ppl + 多卡。零语料方案用权重 Gram 谱探针替代语料，
能跑完「权重自监督 + 七道门槛 + 纯度/O(1)/10M」全部验收，
**但探针不是真实语言分布**，我不能拿它冒充能力不劣。
`TIER_C_ABILITY_PRESERVED = False` 已写死在 GPU 脚本 verdict 里。

### ③ t_step 未实测，不编 MFU

24H 步数表按 t_step ∈ {0.2,0.5,1,2,5}s 给了上界，
但**真实 t_step 必须先在 E-Shell 跑 30 步 smoke 实测**。
`v15_gpu_train.py` 里就是这么写的：先 `smoke_t_step()` → 再
`budget = hours*3600/t_step` → 自动定 steps。`V7_gates` 的
`G7_t_step_measured=False` 因此故意留红，**无 GPU 不伪造**。

---

## 已交付（本轮，真跑/真推）

| 文件 | 状态 |
|---|---|
| `ts2sc/ts2sc_v15.py` | ✅ numpy 真跑：scale-agnostic `Arch`、并行谱扫描、零语料 Gram 谱探针、七道门槛 |
| `ts2sc/verify_v15.py` | ✅ **V1–V6 全绿**（`ALL_V1_V6=true`），V7 留 G7 红 |
| `scnet/v15_gpu_train.py` | ✅ py_compile 通过；`NOT_EXECUTED`，无 checkpoint / 无分数 |
| `scnet/v15_submit.sh` | ✅ 24:00:00 单卡 sbatch，零语料路径 |
| `docs/V15_VERIFY.json/.md` | ✅ 全部数值机器可读 |
| `docs/V15_WEIGHT_ONLY_PROOF.json` | ✅ 真权重字节级验证 |

**关键数值**：并行扫描误差 1.14e−6；零语料探针确定性 True / 扰动敏感 True /
跨探针 cos 最小 −0.667（无坍缩）；10M idle 闭式 ρ^10M=0.0（下溢如实登记，
O(1) 常驻 ≠ 长程谱响应保留）；1B BF16 1.818 GiB、7B BF16 10.572 GiB / NF4 3.027 GiB。

---

## E-Shell 上 24H 怎么做（5 行）

```bash
git clone https://github.com/kino-koki/TS2SC.git && cd TS2SC/scnet
cp ../scnet/* . 2>/dev/null || true
# 只需模型仓权重，不需要任何语料
git clone https://github.com/kino-koki/MiniCPM5-1B-TS2SC.git ~/model_repo
sbatch -p <你的分区> v15_submit.sh      # 内部自动 assemble_teacher + 零语料训练
cat ./v15_out/v15_verdict.json          # 七道门槛 + 实测 t_step + 24H 预算
```

**要真上 7B**：把 7B 的 `config.json` + safetensors 分片放进 `teacher_hf/`，
脚本 `Spec.from_config` 自动推全部维度，代码不用改。在那之前，
本轮跑的是 1B —— 不伪称 7B 已迁移。

---

## 边界

- 本沙盒无 torch / GPU / 网络放行 ⇒ GPU 脚本 `NOT_EXECUTED`。
- 模型仓 `MiniCPM5-1B-TS2SC` 本轮**一个字节没动**（HEAD 仍 `b539a61f46`）。
- TS2SC 源码仓只新增，零删除。
- 七道门槛门槛跑前写死，G7 因未实测 t_step 判 False，不事后放宽。
- 你贴的 `cancon.hpccube.com` 与 `icml2027.zip` 解析服务仍取不回，与本轮无关。
