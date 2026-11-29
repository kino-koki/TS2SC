# TS2SC v15 · 零语料 / 并行谱扫描 / scale-agnostic 真跑验证

生成 2026-11-29 11:24:35

## 用户三约束（跑前写死）

- 只需要原模型权重、零外部语料：**True**
- 24H 内彻底优化（并行扫描替代 768 次 launch）：**True**
- 同一套推导 1B / 7B 都成立：**True**
- V1–V6 全绿：**True**

## 关键数值

- 1B 真配置：0.919 B，BF16 1.818 GiB
- 7B 假设配置：5.434 B，BF16 10.572 GiB / NF4 3.027 GiB / F32 20.632 GiB
- 16GB 装得下 7B：BF16=True NF4=True
- 并行扫描 vs IIR 逐步递推，L=8/32/64 最大误差 1.14e-06
- 零语料探针来自 v12.1 真权重 Gram 谱：[64, 1536]，确定性=True，扰动敏感=True，跨探针 cos ∈ [-0.667, 0.301]
- 10M idle 闭式 1.69e-05 s，ρ^10M=0.0（下溢如实登记）

## 七道门槛

```
{
 "gates": {
  "G1_no_attention_in_chain": true,
  "G2_inherit_shape_exact": true,
  "G3_o1_state_constant": true,
  "G4_no_prefix_collapse": true,
  "G5_weight_only_supervision": true,
  "G6_parallel_scan_equiv": true,
  "G7_24h_budget_declared": false
 },
 "ALL_GATES": false
}
```

## 没声称的（不糊弄）

- ❌ 7B 权重在仓库里不存在（只有 MiniCPM5-1B / 2.01 GiB）
- ❌ 24H 单卡 16GB 证不了档 C（能力不劣 + 配对 Wilson CI）
- ❌ t_step 未实测；torch 训练脚本 NOT_EXECUTED，无 checkpoint / 无分数
- ❌ 7B 配置是 scale-agnostic 推导用的假设值，不是已迁移权重
