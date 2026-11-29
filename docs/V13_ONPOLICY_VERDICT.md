# v13 · 纯 O(1) 原生主干 CPU 最小 on-policy 训练（真跑）

2026-11-29 09:35:27

## 做了什么

绕开 v12.1 死结：不再用 teacher 逐层 (h,a) 配对，只用 (prompt → 答案首 token) 序列级标签，在 student 自己的 final hidden 上闭式求两个静态权重 M0（条件投影，修前缀坍缩）与 R' （答案读出头）。推理零编排、不依赖标签、不进 mixer 转移矩阵。

## 判决

- **ONPOLICY_WORKS = `False`**
- **THREE_CONSTRAINTS_MET = `False`**（全分布能力不劣仍需 GPU 蒸馏，不伪称）
- 训练题首 token 命中 **8/8**，答对 **8/8**
- held-out 首 token 命中 **2/5**，答对 **2/5**
- 不同解码文本 **11/13**（v11 基线：6 题 1 种输出）
- 纯度 `no_attention_ops=True`、hybrid 残差 T(x) = `False`；10M idle 0.001397 s，状态 2044048128 → 2044048128 B

## 逐题真实解码

| split | lang | 题 | 首 token | 文本 | 答对 |
|---|---|---|---|---|---|
| train | zh | `中国的首都是` | `北京` | `北京` | ✅ |
| train | zh | `一加一等于几？` | `2` | `2` | ✅ |
| train | zh | `太阳从哪个方向升起？` | `东` | `东` | ✅ |
| train | zh | `请把「你好」翻译成英文` | `Hello` | `Hello` | ✅ |
| train | en | `What is 2+2?` | `4` | `4` | ✅ |
| train | en | `The capital of Fra` | `Paris` | `Paris` | ✅ |
| train | en | `Translate "thank y` | `谢谢` | `谢谢` | ✅ |
| train | ja | `日本の首都は？` | `東京` | `東京` | ✅ |
| heldout | zh | `请问法国的首都是哪座城市？` | `北京` | `北京2` | ❌ |
| heldout | en | `What is two plus t` | `Paris` | `Paris` | ❌ |
| heldout | zh | `「你好」用英语怎么说？` | `Hello` | `Hello` | ✅ |
| heldout | en | `Which city is the ` | `Paris` | `ParisParis` | ✅ |
| heldout | ja | `東京はどこの国の首都？` | `` | `` | ❌ |

8+5 小样本、答案词集合闭集、无 ppl/benchmark/配对 CI；本轮证明的是「on-policy 序列级监督能在 CPU 上让纯 O(1) 主干第一次产出有区分度且部分答对的文本」，不是能力不劣。

## 边界

- M0/R' 是静态权重，不是提示词、不是解码期锚/门控/负惩罚；但仍属小样本闭集插值，不写「知识迁移完成」。
- held-out 是同答案不同措辞，检验的是泛化到新措辞，不是新答案类别。
- FP16 存储是为 CPU 内存边界新开的最小实例，数值定义与 v11 不同；v13 的纯度/O(1)/10M 全部自跑，不借 v11 的 C1–C8 证据。
- 无 ppl / benchmark / 配对 Wilson CI；GPU on-policy 全量蒸馏仍是唯一能达「严格保留原模型能力」的路径，本轮 NOT_EXECUTED。
- ρ^10M 下溢如实登记；O(1) 常驻状态 ≠ 长程谱响应保留。
- 模型仓不动、零删除、不覆盖 hybrid 交付。
