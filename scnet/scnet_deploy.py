#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一旦 SCNET_CONNECTED.json 出现，自动上传作业包 + sbatch + 轮询拉回结果。
   也可在有网络的机器上直接命令行运行（不需沙盒守护）。
   私钥只作为文件路径传给 paramiko，绝不打印/写回字节。
"""
from __future__ import annotations
import argparse, json, os, sys, time
import paramiko

JOB = os.path.dirname(os.path.abspath(__file__))
FILES = ["scnet_gpu_train.py", "scnet_submit.sh", "teacher_targets.npz"]


def connect(host, port, user, key_path):
    k = paramiko.RSAKey.from_private_key_file(key_path)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, port=port, username=user, pkey=k, timeout=20,
              allow_agent=False, look_for_keys=False)
    return c


def run(c, cmd, t=120):
    _, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode(errors="replace")
    err = e.read().decode(errors="replace")
    rc = o.channel.recv_exit_status()
    return rc, out, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="cancon.hpccube.com")
    ap.add_argument("--port", type=int, default=65023)
    ap.add_argument("--user", default="zhuxinyi818")
    ap.add_argument("--key", required=True)
    ap.add_argument("--remote", default="~/ts2sc_v14")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    c = connect(a.host, a.port, a.user, a.key)
    print("[connect] OK")
    rc, out, err = run(c, f"mkdir -p {a.remote} && echo READY && hostname")
    print("[remote]", rc, out.strip()[:200], err.strip()[:200])
    sftp = c.open_sftp()
    for f in FILES:
        p = os.path.join(JOB, f)
        if not os.path.exists(p):
            print(f"[skip] {f} not present locally (generate teacher_targets.npz first)")
            continue
        sftp.put(p, f"{a.remote}/{f}")
        print(f"[upload] {f} {os.path.getsize(p)/2**20:.1f} MiB")
    sftp.close()
    rc, out, err = run(c, f"cd {a.remote} && chmod +x scnet_submit.sh && "
                          "sinfo -h -o '%P' | head -3")
    print("[sinfo]", rc, out.strip()[:200])
    rc, out, err = run(c, f"cd {a.remote} && sbatch scnet_submit.sh")
    print("[sbatch]", rc, out.strip()[:300], err.strip()[:300])
    if "Submitted batch job" not in out:
        print("[abort] sbatch did not return a job id; NOT claiming training ran")
        c.close(); return
    jid = out.strip().split()[-1]
    print(f"[jobid] {jid}")
    if a.wait:
        for i in range(240):
            time.sleep(30)
            rc, o, e = run(c, f"squeue -j {jid} -h -o '%T'")
            st = o.strip()
            print(f"[poll {i}] {st}", flush=True)
            if not st or st in ("COMPLETED", "FAILED", "CANCELLED"):
                break
        rc, o, e = run(c, f"cat {a.remote}/scnet_v14_{jid}.out | tail -40")
        print("[job out]", o[-2000:])
        sftp = c.open_sftp()
        for f in ("scnet_gpu_verdict.json", "scnet_gpu_ckpt.pt"):
            try:
                sftp.get(f"{a.remote}/scnet_out/{f}",
                         os.path.join(JOB, "..", "output", f))
                print("[pull]", f)
            except Exception as ex:
                print("[pull skip]", f, type(ex).__name__)
        sftp.close()
    c.close()


if __name__ == "__main__":
    main()
