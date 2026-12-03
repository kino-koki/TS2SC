# 07 · TS2SC 兼容矩阵：H3 / U1.6 / 文本与全模态，可分片、可分次、可恢复

状态时间：2026-12-03。代码：`ts2sc/arch_probe.py`、`ts2sc/arch_registry.py`、
`ts2sc/shard_migrate.py`、`ts2sc/tests/test_shard_migrate.py`。

## 一句话

**迁移器不再要求"先认识这个模型"**：它从 safetensors 头里读真实形状，再去登记表里
找最像的家族，决定哪些张量原样搬、哪些换成 SGC。所以 H3、U1.6、Loop-9B，以及以后
新出的文本/全模态模型，走的是同一条链路；断在第 6 个分片就第 6 个分片接着跑。

## 三步

1. **读形状** `probe(ckpt)`：`embed_tokens` 定 hidden 与 vocab，`layers./h./blocks.` 的
   最大序号 +1 定层数，`q_proj` 输出维除 `head_dim` 得头数、再用 `o_proj` 输入维交叉
   校验，对不上就整组置 `None`（"不知道"比编一个数好）。`visual/vision/video` 前缀归塔。
2. **找家族** `match(model_type, hidden, layers)`：别名优先（`minimax-h3`、`u1.6`、
   `sensenova-loop-9b`…），否则按形状打分，低于阈值返回 `None`——**匹配不到就不硬套**。
3. **搬** `shard_migrate.run(src, dst, policy)`：embedding / lm_head / norm / FFN / adaLN
   原样拷；注意力（q/k/v/o、qkv、linear_attn）换成 SGC mixer 占位；视觉塔默认跳过。

## 实测（都是本机今天跑出来的）

| 项 | 结果 |
|---|---|
| 结构推断（本机 9B） | 857 张量 / hidden 4096 / 32 层 / vocab 248320 / 文本 524 / 视觉 333；`head_dim=None`（SGC 权重本来没有 q_proj，如实置空） |
| 形状→家族 | `probe` 结果直接匹配到 `loop9b`；`(5376, 50)` 匹配 `h3`；别名 `sensenova-u1.6` 匹配 `u1_6` |
| 真权重端到端（`tiny`，39 张量） | kept 23 / replaced 16 / skipped 0，`complete=true`，`state.json` 落盘 |
| 三条硬测试 | 全部通过：结构推断、**分片+恢复两次结果逐位一致**、注意力被换成 SGC 占位而非丢弃 |
| 逐位校验 | `kept` 张量 `torch.equal`，任何不一致立刻抛错并给出张量名 |

## 家族登记与字段来源

| 家族 | hidden | 层 | FFN | 参数 | 来源 |
|---|---:|---:|---:|---:|---|
| MiniMax-H3 | 5376 | 50 | 14336 | 33.1B | official（AMD ROCm Day-0 表） |
| SenseNova-U1.6 | 4096 | 40 | 11008 | 17.53B | **derived**（depth 与 latent 16ch 是反解值） |
| SenseNova-Loop-9B | 4096 | 32 | — | 9B | probed（本机权重头） |
| Qwen3-0.6B | 1024 | 28 | 3072 | 0.6B | official（A2.0 基线，逐位 99.84%） |

U1.6 那一行的 `derived` 不能写成 `official`：官方没公开层数与 latent 通道，反解出 40 层
才能把单专家对到 8B。这条在 `arch_registry.py` 的 `provenance` 里是硬字段，谁改都看得见。

## 分片/恢复的四个实现细节

1. **原子替换**：先写 `<shard>.part` 再 `os.replace`，进程被杀不会留半个文件；
2. **`state.json`**：记 `done[]` 与每片的 `kept/replaced/skipped/verify`，重启跳过已完成；
3. **确定性**：SGC 占位张量按固定公式生成（对数铺开的 θ、初始衰减 −2、单位初始化），
   重跑逐位一致，`--resume` 与一次跑完的结果相同（这条有测试）；
4. **`--limit N`**：先迁一片看显存与耗时，再决定要不要一次跑完 9 片。

## 还没做的（如实列）

- H3 / U1.6 的**真权重没在本机**，所以只有结构侧与假分片验证，没有真实迁移产物；
- 换掉的注意力需要 `fit_response` 逐层辨识 + 小步 flow-matching 才能补回容量，
  这一步要等 GPU 机器开机；
- 视觉塔的搬运（`--with-visual`）只做了开关与分类，塔内张量名还没做逐层对齐。

## 命令

```bash
# 看形状
PYTHONPATH=. python3 -c "from ts2sc.arch_probe import probe; print(probe('/path/to/ckpt'))"
# 先迁一片试水（不写 .part 残留、可断）
PYTHONPATH=. python3 -m ts2sc.shard_migrate --src CKPT --dst OUT --limit 1
# 接着跑完
PYTHONPATH=. python3 -m ts2sc.shard_migrate --src CKPT --dst OUT
# 三条测试
python3 -c "import ts2sc.tests.test_shard_migrate as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]"
```
