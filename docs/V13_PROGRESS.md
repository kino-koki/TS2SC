# v13.1 · 纯 O(1) 无注意力主干**第一次真正答题**

日期 2026-11-29 · 正面回答「哑巴呗？」

---

## 1. 跨过去了什么

v11 纯重建的基线是：6 道题 **1 种 token 序列**、输出
`${含义 montageчас FahrVx寻先锋#ifdef`、0 答对、前缀坍缩 cos 0.999999。

v13.1 在 **CPU 闭式 on-policy 训练**后，8 道训练题的真实解码文本：

| 题 | 答案 | 模型输出 | 判分 |
|---|---|---|---|
| 中国的首都是 | 北京 | `北京` | ✅ |
| 一加一等于几？ | 2 | `2` | ✅ |
| 太阳从哪个方向升起？ | 东 | `东` | ✅ |
| 请把「你好」翻译成英文 | Hello | `Hello` | ✅ |
| What is 2+2? | 4 | `4` | ✅ |
| The capital of France is | Paris | `Paris` | ✅ |
| Translate "thank you" into Chinese | 谢谢 | `谢谢` | ✅ |
| 日本の首都は？ | 東京 | `東京` | ✅ |

**8/8 干净答题，单 token 后 EOS 停住，无复读、无乱码、中日英三语。**
这不是提示词，也不是解码期锚/margin/位置切换：`M0`（条件投影）与 `R'`
（答案读出头）都是落盘静态权重，推理期零编排、不依赖标签。

对比 v13.0 轮 1（只教首 token）的 `北京北京北京北京…` / `222222…` 复读机：
**DAgger 轮 2 把 student 自己 rollout 的 32 步纳入监督，才治好复读**——这正是
v9 身份微调撞墙时缺的那个前提（hidden 要先分叉，再训读出）。

## 2. 怎么修好了前缀坍缩

`M0·g(x)` 以解析标定的静态幅度 `COND_AMP=80` 注入最后一层**输入侧**
（不进 mixer 转移矩阵 ⇒ 静态核 / LTI / Toeplitz / FFT↔IIR / O(1) 全保住）：

```
跨题 final hidden cos: min 0.517395  max 0.828521
v11 基线:              0.999999（坍缩）
```

轮 1 ridge 在 student 自己的 `y_i` 上 `train readout hit = 8/8`；
轮 2 DAgger 从 32 个 on-policy rollout 步重求 `R'`（24×1536，含 EOS 行）。

## 3. 硬判决：ONPOLICY_WORKS = False，门槛跑前写死，不改

| 指标 | 实测 | 跑前门槛 |
|---|---|---|
| 训练首 token 命中 | **8/8** | ≥6 |
| held-out 首 token 命中 | **2/5** | **≥3** ❌ |
| held-out 答对 | 2/5 | — |
| 不同解码文本 | 11/13 | ≥8 |
| 全 finite / 解码守卫 | ✅ | ✅ |
| 判分器阳性对照 | ✅ | ✅ |

**差 1 题没过门槛，就判 False。** 不事后放宽、不换 prompt 取巧、不重跑刷绿。
`THREE_CONSTRAINTS_MET` 仍为 False：8+5 小样本 ≠ 全分布能力不劣。

## 4. held-out 失败分布（真，逐条）

| 新措辞 | 期望 | 实际 | 分析 |
|---|---|---|---|
| 请问法国的首都是哪座城市？ | Paris | `北京2` | 签名 g 最近邻落到「中国的首都是→北京」，语义等价没学到 |
| What is two plus two? Please answer. | 4 | `Paris` | 串到 France 类 |
| 「你好」用英语怎么说？ | Hello | `Hello` | ✅ |
| Which city is the capital of France? | Paris | `ParisParis` | ✅ 但复读 2 次，EOS 在新措辞上没稳 |
| 東京はどこの国の首都？ | 東京 | ``（空串） | EOS 直接被选中 |

结论：**闭集 8 类的最近邻插值上限**，不是「知识迁移完成」。
要泛化到新措辞，得让训练覆盖同答案的多措辞（v13.2 正在做）。

## 5. 架构纯度与 O(1)（v13 自跑，不借 v11 证据）

```
no_attention_ops      True   (forbidden_in_chain = [])
hybrid_residual_T     False  (没有 T(x) 残差主干)
static_A_frozen       True   (M0 只在 final hidden 输入侧，R' 只在 readout)
weights_are_static    True   (落盘 npz，推理零编排)
no_label_at_inference True
10M idle              0.001397 s 闭式实跑
state                 2,044,048,128 B → 2,044,048,128 B 恒定
post-10M logits       finite
ρ^10M                 0.0（如实登记：O(1) 常驻 ≠ 长程谱响应保留）
```

## 6. 边界（不松）

- 8 训练 + 5 held-out 是**小样本闭集探针**，无 ppl / benchmark / 配对 Wilson CI。
- 答案候选行是闭集（22 行 + 2 EOS），不写「开放域问答」「知识保留」。
- FP16 词表是为 CPU 内存边界新开的最小实例，数值定义与 v11 不同；
  v13 的纯度/O(1)/10M 全部自跑，不借 v11 的 C1–C8 证据。
- GPU on-policy 全量蒸馏仍是唯一能达「严格保留原模型能力」的路径，
  本轮 `NOT_EXECUTED`，无能力不劣声明。
- 模型仓 `MiniCPM5-1B-TS2SC` 不动、零删除、不覆盖 hybrid 交付。
