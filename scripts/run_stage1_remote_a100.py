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
        last_err = None
        for attempt in range(2):
            try:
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
            except Exception as e:
                last_err = e
                if attempt == 0 and ("10054" in str(e) or "rc=-1" in str(e) or "Socket" in str(e) or "SSH" in str(e)):
                    print(f"[SSH-RETRY] Transient drop ({e}); reconnecting in 3s...", flush=True)
                    time.sleep(3)
                    self._connect()
                    continue
                raise
        raise last_err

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
    ap.add_argument("--goal-seed-traj", nargs="*", default=[], help="Initial remote long-memory bins for Stage-1 Slow-Thinking GoalOp")
    ap.add_argument("--goal-blind-traj", nargs="*", default=[], help="Strictly held-out remote blind bins for read-only GoalOp audit")
    ap.add_argument("--goal-window", type=int, default=6, help="Rolling window of long-memory bins fed to Stage-1 GoalOp")
    ap.add_argument("--goal-epochs", type=int, default=10)
    ap.add_argument("--goal-lr", type=float, default=1.8e-3)
    ap.add_argument("--goal-warmup-first", action="store_true", help="Run Stage-1 frozen-CL138 GoalOp warmup + 0-BIT PASS before PPO loop")
    ap.add_argument("--kv-warmup-first", action="store_true", help="Run Stage-K Relational KV Cache warmup + 0-BIT PASS before PPO loop")
    ap.add_argument("--cliff-bin", default="", help="Optional pure-pixel 2F cliff counterfactual HRLD3004 bin")
    ap.add_argument("--ladder-bin", default="", help="Optional pure-visual locked-ladder futility/breakout counterfactual HRLD3004 bin")
    ap.add_argument("--cf-bin", nargs="*", default=[], help="Optional Same-S0 Save-State Counterfactual Replay HRLD3004 bins")
    ap.add_argument("--reuse-cf", action="store_true", help="Reuse cf-bin files already present on remote 201 without re-uploading")
    ap.add_argument("--k-clusters", type=int, default=16, help="Number of O(1) sparse ReLU^2 nested operator clusters")
    ap.add_argument("--unattenuate-goal-slots", action="store_true", help="Release act_layer.decays[14:17] -> 1.0 in Stage-1.5 warmup")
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

        cliff_rel = ""
        if args.cliff_bin and Path(args.cliff_bin).exists():
            cliff_rel = f"data/{Path(args.cliff_bin).name}"
            print(f"[SYNC] Uploading 2F cliff counterfactual lesson {args.cliff_bin} -> {cliff_rel}...", flush=True)
            rem.put(args.cliff_bin, cliff_rel)

        ladder_rel = ""
        if args.ladder_bin and Path(args.ladder_bin).exists():
            ladder_rel = f"data/{Path(args.ladder_bin).name}"
            print(f"[SYNC] Uploading locked-ladder counterfactual lesson {args.ladder_bin} -> {ladder_rel}...", flush=True)
            rem.put(args.ladder_bin, ladder_rel)

        cf_replay_rels = []
        for cfb in args.cf_bin:
            rel_p = f"data/{Path(cfb).name}"
            if not args.reuse_cf and Path(cfb).exists():
                print(f"[SYNC] Uploading Same-S0 counterfactual replay pack {cfb} -> {rel_p}...", flush=True)
                rem.put(cfb, rel_p)
            elif args.reuse_cf:
                print(f"[SYNC] Reusing remote Same-S0 counterfactual pack {rel_p} on {args.host}", flush=True)
            cf_replay_rels.append(rel_p)

        cur_hbrn = args.init_hbrn
        cur_pt_rel = init_pt_rel
        cs_w = args.cs_weight
        goal_buf = list(args.goal_seed_traj)
        blind_flag = ("--goal-blind-traj " + " ".join(args.goal_blind_traj)) if args.goal_blind_traj else ""

        if args.goal_warmup_first and goal_buf:
            print(f"\n==================== STAGE-1 & 1.5 SLOW-THINKING GOALOP + BRIDGE ALIGN (FROZEN INIT) ====================", flush=True)
            w_pt_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_goal1.pt"
            w_hbrn_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_goal1.hbrn"
            w_par_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_goal1.parity.bin"
            g_flag = "--goal-traj " + " ".join(goal_buf)
            cs_w_flag = f"--cs-traj {cs_rel}" if cs_rel else ""
            unatt_flag = "--unattenuate-goal-slots" if args.unattenuate_goal_slots else ""
            wcmd = (
                f"cd {args.remote_dir} && CUDA_VISIBLE_DEVICES={args.gpu} python3 -u scripts/train_hcom1_cluster_a100.py "
                f"--mode goal_warmup --init-pt {cur_pt_rel} --ref-pt {ref_pt_rel} --traj {goal_buf[-1]} {cs_w_flag} {g_flag} {blind_flag} {unatt_flag} "
                f"--temp {args.temp} --epochs 16 --goal-lr 1.8e-3 --parity-ref {args.parity_ref} "
                f"--out-pt {w_pt_rel} --out-hbrn {w_hbrn_rel} --seed 42"
            )
            rem.run(wcmd, timeout=240)
            rem.get(w_hbrn_rel, w_hbrn_rel)
            rem.get(w_par_rel, w_par_rel)
            rem.get(w_pt_rel, w_pt_rel)
            subprocess.run([args.vbin, "--verify-hbrn3", w_hbrn_rel, w_par_rel], check=True)
            ev0_dir = f"checkpoints/nes_dd2_hermitcrab/cluster30_eval_goal1"
            subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, w_hbrn_rel, ev0_dir, "long"], check=True)
            cur_hbrn = w_hbrn_rel
            cur_pt_rel = w_pt_rel
            # CRITICAL: anchor PPO KL to the Stage-1.5 aligned checkpoint (with Slow-Thinking bridge OPEN!) rather than closed-gate CL138!
            ref_pt_rel = w_pt_rel

        if args.kv_warmup_first and goal_buf:
            print(f"\n==================== STAGE-K RELATIONAL KV CACHE WARMUP (HBRN0008, FROZEN TRUNK) ====================", flush=True)
            k_pt_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_kv0.pt"
            k_hbrn_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_kv0.hbrn"
            k_par_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{args.start_round - 1}_kv0.parity.bin"
            g_flag = "--goal-traj " + " ".join(goal_buf)
            cs_w_flag = f"--cs-traj {cs_rel}" if cs_rel else ""
            cf_flag = f"--cliff-traj {cliff_rel}" if cliff_rel else ""
            ld_flag = f"--ladder-traj {ladder_rel}" if ladder_rel else ""
            cfr_flag = ("--cf-traj " + " ".join(cf_replay_rels)) if cf_replay_rels else ""
            kcmd = (
                f"cd {args.remote_dir} && CUDA_VISIBLE_DEVICES={args.gpu} python3 -u scripts/train_hcom1_cluster_a100.py "
                f"--mode kv_warmup --k-clusters {args.k_clusters} --init-pt {cur_pt_rel} --ref-pt {ref_pt_rel} --traj {goal_buf[-1]} {cs_w_flag} {g_flag} {cf_flag} {ld_flag} {cfr_flag} {blind_flag} "
                f"--temp {args.temp} --epochs 12 --parity-ref {args.parity_ref} "
                f"--out-pt {k_pt_rel} --out-hbrn {k_hbrn_rel} --seed 42"
            )
            rem.run(kcmd, timeout=900)
            rem.get(k_hbrn_rel, k_hbrn_rel)
            rem.get(k_par_rel, k_par_rel)
            rem.get(k_pt_rel, k_pt_rel)
            subprocess.run([args.vbin, "--verify-hbrn3", k_hbrn_rel, k_par_rel], check=True)
            evk_dir = f"checkpoints/nes_dd2_hermitcrab/cluster30_eval_kv0"
            subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, k_hbrn_rel, evk_dir, "long"], check=True)
            cur_hbrn = k_hbrn_rel
            cur_pt_rel = k_pt_rel
            ref_pt_rel = k_pt_rel

        for idx, it in enumerate(range(args.start_round, args.start_round + args.rounds)):
            t0 = time.time()
            # Final 2 rounds drop cs_w to 0.0 so final convergence is 100% pure unsupervised self-play!
            eff_cs_w = 0.0 if (args.rounds >= 4 and idx >= args.rounds - 2) else cs_w
            print(f"\n==================== REMOTE-A100 STAGE-1 PPO ROUND CL{it} (cs_w={eff_cs_w:.3f}) ====================", flush=True)
            tp_local = f"data/cluster30_s1_it{it}.bin"
            tp_rel = f"data/cluster30_s1_it{it}.bin"
            subprocess.run([args.vbin, "--rollout-cluster30-rl", args.rom, args.qarec, args.hseq2, cur_hbrn, tp_local, str(500 + it), str(args.temp)], check=True)
            rem.put(tp_local, tp_rel)

            # Append Fast Thinking's brand-new exploration trajectory into rolling Slow-Thinking long-memory buffer!
            if goal_buf or args.goal_warmup_first:
                goal_buf.append(tp_rel)
                if len(goal_buf) > args.goal_window:
                    goal_buf = goal_buf[-args.goal_window:]

            next_pt_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.pt"
            next_hbrn_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.hbrn"
            next_par_rel = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.parity.bin"
            cs_flag = f"--cs-traj {cs_rel} --cs-weight {eff_cs_w:.4f}" if cs_rel else ""
            ref_a16_flag = "--ref-uses-a16" if args.ref_uses_a16 else ""
            goal_flag = (f"--goal-traj {' '.join(goal_buf)} --goal-epochs {args.goal_epochs} --goal-lr {args.goal_lr} {blind_flag}") if goal_buf else ""
            cf_flag = f"--cliff-traj {cliff_rel}" if (cliff_rel and eff_cs_w > 0.0) else ""
            ld_flag = f"--ladder-traj {ladder_rel}" if (ladder_rel and eff_cs_w > 0.0) else ""
            cfr_flag = ("--cf-traj " + " ".join(cf_replay_rels)) if cf_replay_rels else ""
            rcmd = (
                f"cd {args.remote_dir} && CUDA_VISIBLE_DEVICES={args.gpu} python3 -u scripts/train_hcom1_cluster_a100.py "
                f"--mode ppo --k-clusters {args.k_clusters} --init-pt {cur_pt_rel} --ref-pt {ref_pt_rel} {ref_a16_flag} --traj {tp_rel} {cs_flag} {cf_flag} {ld_flag} {cfr_flag} {goal_flag} "
                f"--temp {args.temp} --epochs 4 --lr {args.lr} --kl-coef {args.kl_coef} --ent-coef {args.ent_coef} "
                f"--parity-ref {args.parity_ref} --out-pt {next_pt_rel} --out-hbrn {next_hbrn_rel} --seed {42 + it}"
            )
            rem.run(rcmd, timeout=600)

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
