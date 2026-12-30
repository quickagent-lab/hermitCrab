#!/usr/bin/env python3
"""End-to-End Pure-Visual Dual-30FPS Self-Play PPO Loop (ZERO Qwen4, ZERO WRAM, ZERO Cheats!).

Runs `N` rounds of:
  1. Local 12-core pure-CPU 30-FPS zero-cheat rollouts (`24` episodes / `~5,200` clauses per round!)
  2. Compact feature-trajectory upload to 201 A100 + KL-anchored PPO update on `358 KB` `HCOM1` (`~5s`!)
  3. Download FP16 `.hbrn` + strict local `--verify-hbrn2` `0-BIT PASS` + live zero-cheat 5-zone eval!
"""
import argparse
import os
import pty
import select
import subprocess
import time
from pathlib import Path


def run_pty(argv, timeout=180):
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(argv[0], argv)
    out, sent = b"", False
    while True:
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            break
        try:
            d = os.read(fd, 4096)
        except OSError:
            break
        if not d:
            break
        out += d
        if not sent and b"password:" in out.lower():
            pw = os.environ.get("HC_201_PASS", "")
            if not pw:
                raise RuntimeError("Missing HC_201_PASS env var for remote SSH/SCP")
            os.write(fd, (pw + "\n").encode("utf-8"))
            sent = True
    os.waitpid(pid, 0)
    txt = out.decode("utf-8", errors="replace")
    print(txt, flush=True)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vbin", default="./target_nes_train/release/examples/hermitcrab_dd2_visual_brain")
    ap.add_argument("--rom", default="/home/goodtime/Downloads/QuickAgent-Retro-Games-FC-GBA/FC-NES/双截龙2 - 复仇 (简)")
    ap.add_argument("--qarec", default="data/nes_traces/double_dragon_full_02.qarec")
    ap.add_argument("--hseq2", default="checkpoints/nes_dd2_hermitcrab/hcw_clause30_dual.hseq")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--init-hbrn", default="checkpoints/nes_dd2_hermitcrab/hcom1_dual30_pure.hbrn")
    ap.add_argument("--init-pt", default="checkpoints/nes_dd2_hermitcrab/hcom1_dual30_pure.pt")
    ap.add_argument("--ref-pt", default="checkpoints/nes_dd2_hermitcrab/hcom1_dual30_pure.pt")
    ap.add_argument("--seeds-per-round", type=int, default=2)
    ap.add_argument("--long-eval", action="store_true")
    ap.add_argument("--temp", type=float, default=0.72)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--kl-coef", type=float, default=0.14)
    args = ap.parse_args()

    cur_hbrn = args.init_hbrn
    cur_remote_pt = args.init_pt
    ref_remote_pt = args.ref_pt

    # First verify updated low-HP calibrated HSEQW002!
    subprocess.run([args.vbin, "--verify-hseq2", args.hseq2, "checkpoints/nes_dd2_hermitcrab/hcw_clause30_dual.parity.bin"], check=True)

    for it in range(args.start_round, args.start_round + args.rounds):
        t_it = time.time()
        print(f"\n==================== PURE-VISUAL DUAL-30FPS PPO ROUND {it} ====================", flush=True)
        trajs = []
        for s_i in range(args.seeds_per_round):
            tp = f"data/dual30_rl_it{it}_{chr(97 + s_i)}.bin"
            subprocess.run([args.vbin, "--rollout-dual30-rl", args.rom, args.qarec, args.hseq2, cur_hbrn, tp, str(it * 10 + 1 + s_i), str(args.temp)], check=True)
            trajs.append(tp)

        run_pty(["scp", "-o", "StrictHostKeyChecking=no"] + trajs + ["root@10.10.10.201:/root/hermitCrab_v2/data/"])
        next_pt = f"checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it{it}.pt"
        next_hbrn = f"checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it{it}.hbrn"
        cmd = (
            f"cd /root/hermitCrab_v2 && CUDA_VISIBLE_DEVICES=1 python3 -u scripts/ppo_hcom1_dual30_a100.py "
            f"--init-pt {cur_remote_pt} --ref-pt {ref_remote_pt} "
            f"--traj {' '.join(trajs)} --temp {args.temp} --ppo-epochs 4 --lr {args.lr} --kl-coef {args.kl_coef} "
            f"--out-pt {next_pt} --out-hbrn {next_hbrn}"
        )
        run_pty(["ssh", "-o", "StrictHostKeyChecking=no", "root@10.10.10.201", cmd], timeout=180)
        run_pty([
            "scp", "-o", "StrictHostKeyChecking=no",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn}",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn.replace('.hbrn', '.parity.bin')}",
            "checkpoints/nes_dd2_hermitcrab/",
        ])
        subprocess.run([args.vbin, "--verify-hbrn2", next_hbrn, next_hbrn.replace(".hbrn", ".parity.bin")], check=True)
        eval_dir = f"checkpoints/nes_dd2_hermitcrab/dual30_rl_eval_it{it}"
        ev_cmd = [args.vbin, "--play-pure-dual30", args.rom, args.qarec, args.hseq2, next_hbrn, eval_dir]
        if args.long_eval:
            ev_cmd.append("long")
        subprocess.run(ev_cmd, check=True)
        print(f"[ROUND {it} FINISHED in {time.time()-t_it:.1f}s] -> {next_hbrn} | eval={eval_dir}", flush=True)
        cur_hbrn = next_hbrn
        cur_remote_pt = next_pt


if __name__ == "__main__":
    main()
