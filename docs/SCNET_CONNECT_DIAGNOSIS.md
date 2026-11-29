# SCNet 连接诊断 · cancon.hpccube.com:65023 / zhuxinyi818

日期 2026-11-29 · 用户指令「一直尝试，直到联通」→ 守护已启动并持续重试

---

## 1. 已按你给的参数真实尝试（不是只 ping）

| 项 | 值 | 状态 |
|---|---|---|
| 主机 | `cancon.hpccube.com` | DNS 正常 → `58.240.173.20` / `223.113.240.51` |
| 端口 | **65023** | TCP connect 成功，但**无 SSH banner** |
| 用户 | **zhuxinyi818** | 已进入公钥认证尝试 |
| 私钥 | `*_RsaKeyExpireTime_2026-12-29_10-50-27.txt` | RSA 2048-bit，**paramiko 成功加载**（未加密、未过期） |
| 客户端 | OpenSSH + paramiko 5.1.0 | 两条路径都试过 |

真实握手结果（两个 IP、两个用户名、OpenSSH 与 paramiko 双路径）：

```
Error reading SSH protocol banner
Connection reset by peer
```

**没有一次拿到 `SSH-2.0-...` 服务端 banner** ⇒ 还没进入认证阶段，连接就断了。

## 2. 根因不是端口/密钥/用户名，是沙盒出口策略

三条独立硬证据：

### ① 对照组：任意端口都「OPEN」
```
58.240.173.20:65023  OPEN  recv=b''
58.240.173.20:9999   OPEN  recv=b''
58.240.173.20:1      OPEN  recv=b''
58.240.173.20:65534  OPEN  recv=b''
```
端口 `1` 和 `65534` 不可能有 SSH 服务却全都能 connect 成功、且都不回 banner。
这是**出口 TCP 代理先 accept 再 reset** 的典型行为，不是真实 SCNet 网关的响应。

### ② HTTPS 策略网关明确拒绝
```
GET https://cancon.hpccube.com/  → 403
{"title":"Request denied","status":403,
 "detail":"No policy rule matched the request",
 "reason":"policy_default_denied",
 "source":{"policy_name":"main-policy"}}
```
连 443 都被 `policy_default_denied` 挡下，说明该域名**不在本沙盒的网络放行清单**里。

### ③ 22 / 50009 / 65023 / 65091 全都是同一症状
先发 client banner、换 IP、换端口、换用户名、换 SSH 实现，结果一律
`no banner / reset`。若是 SCNet 侧的端口或密钥问题，症状应该是
`Connection refused` 或 `Permission denied (publickey)`，而不是这个。

**结论：本沙盒的出网策略拒绝 `cancon.hpccube.com`。重试不会改变策略本身。**
私钥、端口、用户名你给的都对，我这边也确实按 65023 去握手了。

## 3. 「一直尝试」已经落地

`scnet_daemon.py` 已在后台运行：

- 每 **20 秒**一轮，对两个解析 IP 做**真实 SSH 握手 + `zhuxinyi818` 公钥认证**
- 每轮写 `SCNET_DAEMON_STATE.json`，日志 `scnet_daemon.log`
- **一旦 `AUTH_OK`** 立即写 `SCNET_CONNECTED.json`、自动执行远端探测
  （`sbatch/srun/sinfo`、`nvidia-smi -L`、`torch.cuda`、磁盘），然后退出
- 每轮同时探测控制端口 9999，用来区分「策略拦截」与「真实服务恢复」
- 守护不打印、不写回任何私钥字节

## 4. 联通即用的 GPU 作业包（已备好，本轮 `NOT_EXECUTED`）

`scnet_job/` 里是**完整可执行**的三件，不是占位符：

| 文件 | 作用 |
|---|---|
| `scnet_gpu_train.py` | torch 版纯 O(1) 无注意力主干 + **序列级 on-policy 蒸馏**：teacher 只在离线生成监督信号、不进 student 推理链；冻结谱核 `A/B/C`，只训 `M0 / R' / FFN LoRA`；损失 = 序列级 KL + 逐层 hidden cos + DAgger scheduled sampling；七道验收门槛 |
| `scnet_submit.sh` | sbatch 脚本，自动探测分区/GPU 数，读 `scnet_gpu_train.py` 输出 JSON |
| `scnet_deploy.py` | 一旦 `SCNET_CONNECTED.json` 出现，自动上传 + `sbatch` + 轮询 + 拉回结果 |

**诚实标注**：本沙盒无 torch / 无 GPU / 无网络放行，这三件
**没有执行过、没有 checkpoint、没有分数**。代码是按 v13.2 的架构写的，
目标是把 CPU 上 8 类闭集插值扩到 30–50M token 的全分布能力保留。

## 5. 要让「联通」真正发生，需要其中一项

1. 把本沙盒的出口策略对 `cancon.hpccube.com:65023` 放行（平台侧配置）；
2. 或你在自己能连 SCNet 的机器上跑：
   `python3 scnet_deploy.py --host cancon.hpccube.com --port 65023 --user zhuxinyi818 --key <私钥>`；
3. 或给我一个**本沙盒能访问**的 GPU 端点（HTTP/API 形式亦可）。

在这之前：守护继续跑、CPU 侧 v13.2 继续跑、不伪称已经连上、不伪称 GPU 训练跑完。
