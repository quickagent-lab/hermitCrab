#!/usr/bin/env python3
"""Cross-Platform (Windows/Linux) Remote A100 PPO + Local Pure-CPU Rollout/Eval Sprint (`HCOM1-Cluster`).

ZERO Local GPU Usage!
- Local CPU: Rust pure-CPU 16-way rollout (`HRLD3002`), strict `0-BIT PASS` verification, 5-zone & Stage-1 clear evals.
- Remote 201 A100 (`CUDA_VISIBLE_DEVICES=1`): PyTorch PPO training + FP16 `HBRN0003` export via `paramiko` SSH/SFTP.
- Password is NEVER hardcoded; set `HC_201_PASS` environment variable before running.
"""
import argparse
import os
import re
import subprocess
import time
from pathlib import Path
import paramiko


class RemoteA100:
    def __init__(self, host: str, port: int, user: str, password: str, remote_dir: str):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.remote_dir = remote_dir.rstrip("/")
        self.ssh = None
        self.sftp = None
        self._connect()

    def _connect(self):
        self.close()
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        c.connect(self.host, port=self.port, username=self.user, password=self.password, timeout=20)
        c.get_transport().set_keepalive(20)
        self.ssh = c
        self.sftp = c.open_sftp()

    def ensure(self):
        if self.ssh is None or self.ssh.get_transport() is None or not self.ssh.get_transport().is_active():
            self._connect()

    def put(self, local_path: str, rel_remote: str):
        self.ensure()
        rpath = f"{self.remote_dir}/{rel_remote.lstrip('/')}"
        self.sftp.put(local_path, rpath)

    def get(self, rel_remote: str, local_path: str):
        self.ensure()
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        rpath = f"{self.remote_dir}/{rel_remote.lstrip('/')}"
        self.sftp.get(rpath, local_path)

    def run(self, cmd: str, timeout: int = 300) -> str:
        self.ensure()
        _, stdout, stderr = self.ssh.exec_command(cmd, timeout=timeout)
        out_chunks = []
        for line in iter(stdout.readline, ""):
            print(line, end="", flush=True)
            out_chunks.append(line)
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        if err.strip():
            print(err, flush=True)
        if rc != 0:
            raise RuntimeError(f"Remote command failed (rc={rc}): {cmd}")
        return "".join(out_chunks)

    def close(self):
        for obj in (self.sftp, self.ssh):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self.sftp = None
        self.ssh = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.10.201")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="root")
    ap.add_argument("--remote-dir", default="/root/hermitCrab_v2")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--vbin", default=r"target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe")
    ap.add_argument("--rom", default=r"D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)")
    ap.add_argument("--qarec", default=r"data\nes_traces\double_dragon_full_02.qarec")
    ap.add_argument("--hseq2", default=r"checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq")
    ap.add_argument("--start-round", type=int, default=141)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--init-hbrn", default=r"checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.hbrn")
    ap.add_argument("--init-pt", default=r"checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.pt")
    ap.add_argument("--ref-pt", default=r"checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.pt")
    ap.add_argument("--parity-ref", default="checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_v0.parity.bin")
    ap.add_argument("--temp", type=float, default=0.44)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--kl-coef", type=float, default=0.07)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--max-eval-clauses", type=int, default=2400)
    ap.add_argument("--ref-uses-a16", action="store_true")
    ap.add_argument("--cs-bin", default=r"data\stage1_master_v12_eyev3_cs.bin")
    ap.add_argument("--reuse-cs", action="store_true", help="Use cs-bin already present on remote 201 without re-uploading")
    ap.add_argument("--cs-weight", type=float, default=0.04)
    ap.add_argument("--cs-decay", type=float, default=0.68)
    args = ap.parse_args()

    pw = os.environ.get("HC_201_PASS", "")
    if not pw:
        raise RuntimeError("Missing HC_201_PASS environment variable")

    rem = RemoteA100(args.host, args.port, args.user, pw, args.remote_dir)
    try:
        print(f"[SYNC] Uploading updated training scripts & init weights to {args.host}:{args.remote_dir} (GPU {args.gpu})...", flush=True)
        rem.put("scripts/ppo_hcom1_dual30_a100.py", "scripts/ppo_hcom1_dual30_a100.py")
        rem.put("scripts/train_hcom1_cluster_a100.py", "scripts/train_hcom1_cluster_a100.py")

        init_pt_rel = f"checkpoints/nes_dd2_hermitcrab/{Path(args.init_pt).name}"
        ref_pt_rel = f"checkpoints/nes_dd2_hermitcrab/{Path(args.ref_pt).name}"
        rem.put(args.init_pt, init_pt_rel)
        if Path(args.ref_pt).resolve() != Path(args.init_pt).resolve():
            rem.put(args.ref_pt, ref_pt_rel)

        cs_rel = ""
        if args.cs_bin and args.cs_weight > 0.0:
            cs_rel = f"data/{Path(args.cs_bin).name}"
            if not args.reuse_cs and Path(args.cs_bin).exists():
                print(f"[SYNC] Uploading {args.cs_bin} -> {cs_rel}...", flush=True)
                rem.put(args.cs_bin, cs_rel)
            elif args.reuse_cs:
                print(f"[SYNC] Reusing remote {cs_rel} on {args.host}", flush=True)

        cur_hbrn = args.init_hbrn
        cur_pt_rel = init_pt_rel
        cs_w = args.cs_weight

        for idx, it in enumerate(range(args.start_round, args.start_round + args.rounds)):
            t0 = time.time()
            # Final 2 rounds drop cs_w to 0.0 so final convergence is 100% pure unsupervised self-play!
            eff_cs_w = 0.0 if (args.rounds >= 4 and idx >= args.rounds - 2) else cs_w
            print(f"\n==================== REMOTE-A100 STAGE-1 PPO ROUND CL{it} (cs_w={eff_cs_w:.3f}) ====================", flush=True)
            tp_local = f"data/cluster30_s1_it{it}.bin"
            tp_rel = f"data/cluster30_s1_it{it}.bin"
            subprocess.run([args.vbin, "--rollout-cluster30-rl", args.rom, args.qarec, args.hseq2, cur_hbrn, tp_local, str(500 + it), str(args.temp)], check=True)
            rem.put(tp_local, tp_rel)

            next_pt_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.pt"
            next_hbrn_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.hbrn"
            next_par_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.parity.bin"
            cs_flag = f"--cs-traj {cs_rel} --cs-weight {eff_cs_w:.4f}" if (cs_rel and eff_cs_w > 0.0) else ""
            ref_a16_flag = "--ref-uses-a16" if args.ref_uses_a16 else ""
            rcmd = (
                f"cd {args.remote_dir} && CUDA_VISIBLE_DEVICES={args.gpu} python3 -u scripts/train_hcom1_cluster_a100.py "
                f"--mode ppo --init-pt {cur_pt_rel} --ref-pt {ref_pt_rel} {ref_a16_flag} --traj {tp_rel} {cs_flag} "
                f"--temp {args.temp} --epochs 4 --lr {args.lr} --kl-coef {args.kl_coef} --ent-coef {args.ent_coef} "
                f"--parity-ref {args.parity_ref} --out-pt {next_pt_rel} --out-hbrn {next_hbrn_rel} --seed {42 + it}"
            )
            rem.run(rcmd, timeout=240)

            rem.get(next_hbrn_rel, next_hbrn_rel)
            rem.get(next_par_rel, next_par_rel)
            rem.get(next_pt_rel, next_pt_rel)
            subprocess.run([args.vbin, "--verify-hbrn3", next_hbrn_rel, next_par_rel], check=True)

            ev_dir = f"checkpoints/nes_dd2_hermitcrab/cluster30_eval_it{it}"
            subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, next_hbrn_rel, ev_dir, "long"], check=True)

            if it % 2 == 0 or it == args.start_round + args.rounds - 1:
                s1_dir = f"checkpoints/nes_dd2_hermitcrab/s1_clear_cl{it}"
                res = subprocess.run([args.vbin, "--eval-stage1-clear", args.rom, args.qarec, args.hseq2, next_hbrn_rel, s1_dir, str(args.max_eval_clauses)], capture_output=True, text=True, check=True)
                print(res.stdout, flush=True)
                m = re.search(r"perturbation_resistant_clears=(\d+)/3", res.stdout)
                if m and int(m.group(1)) >= 3:
                    print(f"\nACHIEVED 3/3 PERTURBATION-RESISTANT FULL STAGE-1 CLEAR AT CL{it}!! STOPPING EARLY!", flush=True)
                    break
            print(f"[CL{it} FINISHED in {time.time()-t0:.1f}s] -> {next_hbrn_rel}", flush=True)
            cur_hbrn = next_hbrn_rel
            cur_pt_rel = next_pt_rel
            cs_w *= args.cs_decay
    finally:
        rem.close()


if __name__ == "__main__":
    main()
