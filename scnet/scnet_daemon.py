#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SCNet cancon.hpccube.com:65023 / zhuxinyi818 持久重连守护。

用户指令：「一直尝试，直到联通」。
每轮做**真实 SSH 协议握手 + 公钥认证**，不是只 ping 端口。
一旦 AUTH_OK 立即落盘 SCNET_CONNECTED.json 并执行远端环境探测后退出。

绝不输出/写回私钥字节；只记录结果状态。
"""
from __future__ import annotations

import json
import os
import socket
import time
import warnings

warnings.filterwarnings("ignore")

KF = "/data/workspace/.scnet_key"
HOST = "cancon.hpccube.com"
PORT = 65023
USER = "zhuxinyi818"
IPS = ["58.240.173.20", "223.113.240.51"]
LOG = "/data/workspace/output/scnet_daemon.log"
STATE = "/data/workspace/output/SCNET_DAEMON_STATE.json"
OKF = "/data/workspace/output/SCNET_CONNECTED.json"
CMD = (
    "echo SC_OK; hostname; whoami; pwd; "
    "(which sbatch srun sinfo squeue 2>/dev/null || true); "
    "(nvidia-smi -L 2>/dev/null | head -8 || echo NO_GPU); "
    "python3 -c 'import torch;print(\"TORCH\",torch.__version__,"
    "torch.cuda.is_available(),torch.cuda.device_count())' 2>&1 | tail -2; "
    "df -h . | tail -1"
)


def w(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def try_once(ip):
    """真实 SSH 握手；返回 (status, detail)。"""
    try:
        import paramiko
        key = paramiko.RSAKey.from_private_key_file(KF)
        s = socket.socket()
        s.settimeout(8)
        s.connect((ip, PORT))
        tr = paramiko.Transport(s)
        tr.start_client(timeout=10)
        banner = tr.remote_version
        tr.auth_publickey(USER, key)
        ch = tr.open_session(timeout=10)
        ch.exec_command(CMD)
        out = b""
        t0 = time.time()
        while time.time() - t0 < 20:
            if ch.recv_ready():
                d = ch.recv(4096)
                if not d:
                    break
                out += d
            elif ch.exit_status_ready():
                break
            else:
                time.sleep(0.2)
        tr.close()
        return "AUTH_OK", f"banner={banner} out={out.decode(errors='replace')[:800]}"
    except Exception as e:
        # 只记录异常类型与简短信息，不含密钥内容
        return "FAIL", f"{type(e).__name__}: {str(e)[:100]}"


def main():
    w("=== daemon START host=%s port=%d user=%s ===" % (HOST, PORT, USER))
    rnd = 0
    while True:
        rnd += 1
        results = []
        for ip in IPS:
            st, det = try_once(ip)
            results.append(dict(ip=ip, status=st, detail=det))
            w(f"round {rnd} {ip}:{PORT} {st} {det[:140]}")
            if st == "AUTH_OK":
                res = dict(
                    connected=True, round=rnd, host=HOST, port=PORT,
                    user=USER, ip=ip, detail=det,
                    ts=time.strftime("%Y-%m-%d %H:%M:%S"))
                json.dump(res, open(OKF, "w", encoding="utf-8"), indent=2)
                w("=== CONNECTED — daemon STOP ===")
                return
        # 对照组：探测一个绝不可能有 SSH 的端口，用来证明是不是出口代理假放行
        ctl = "n/a"
        try:
            s = socket.socket()
            s.settimeout(2)
            s.connect((IPS[0], 9999))
            s.settimeout(2)
            try:
                b = s.recv(40)
            except Exception:
                b = b""
            ctl = "OPEN_NO_BANNER" if not b else b[:30].decode("latin1", "replace")
            s.close()
        except Exception as e:
            ctl = type(e).__name__
        json.dump(dict(round=rnd,
                       ts=time.strftime("%Y-%m-%d %H:%M:%S"),
                       results=results,
                       control_port_9999=ctl,
                       status="still_no_ssh_session"),
                  open(STATE, "w", encoding="utf-8"), indent=2)
        if rnd % 15 == 0:
            w(f"round {rnd} heartbeat: control(9999)={ctl} — "
              "all-TCP-accept indicates egress policy gateway, retrying")
        time.sleep(20)


if __name__ == "__main__":
    main()
