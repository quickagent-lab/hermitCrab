#!/usr/bin/env python3
"""End-to-End Emergent Weight-Cluster (`HBRN0003`) Warm-up + Balanced Pure-Visual PPO Loop.

ZERO Qwen4, ZERO WRAM, ZERO Hardcoded Scene/Boss Labels to Router, ZERO Manual Cliff/Ladder Cheats!
"""
import argparse
import os
import pty
import select
import subprocess
import time


def run_pty(argv, timeout=240):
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
    ap.add_argument("--temp", type=float, default=0.62)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--kl-coef", type=float, default=0.10)
    args = ap.parse_args()

    # Upload trainer to 201
    run_pty(["scp", "-o", "StrictHostKeyChecking=no", "scripts/train_hcom1_cluster_a100.py", "root@10.10.10.201:/root/hermitCrab_v2/scripts/"])

    # Phase 1: Unsupervised Emergent Weight-Cluster Warm-up (ZERO zone labels to router!)
    print("\n==================== PHASE 1: EMERGENT WEIGHT-CLUSTER WARM-UP (ZERO ROUTER LABELS!) ====================", flush=True)
    w_pt = "checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_v0.pt"
    w_hbrn = "checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_v0.hbrn"
    w_cmd = (
        "cd /root/hermitCrab_v2 && CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_hcom1_cluster_a100.py "
        "--mode warmup --init-pt checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it8.pt "
        "--ref-pt checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it8.pt "
        "--traj data/dual30_rl_it8_a.bin data/dual30_rl_it8_b.bin data/dual30_rl_it11_a.bin data/dual30_rl_it9_a.bin "
        "--epochs 18 --lr 1.2e-3 "
        f"--out-pt {w_pt} --out-hbrn {w_hbrn}"
    )
    run_pty(["ssh", "-o", "StrictHostKeyChecking=no", "root@10.10.10.201", w_cmd], timeout=240)
    run_pty([
        "scp", "-o", "StrictHostKeyChecking=no",
        f"root@10.10.10.201:/root/hermitCrab_v2/{w_hbrn}",
        f"root@10.10.10.201:/root/hermitCrab_v2/{w_hbrn.replace('.hbrn', '.parity.bin')}",
        "checkpoints/nes_dd2_hermitcrab/",
    ])
    subprocess.run([args.vbin, "--verify-hbrn3", w_hbrn, w_hbrn.replace(".hbrn", ".parity.bin")], check=True)
    subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, w_hbrn, "checkpoints/nes_dd2_hermitcrab/cluster30_eval_v0", "long"], check=True)

    cur_hbrn = w_hbrn
    cur_pt = w_pt
    ref_pt = w_pt

    # Phase 2: Balanced Pure-Visual PPO Rounds (ZERO Qwen4, ZERO WRAM, ZERO cheats!)
    for it in range(1, args.rounds + 1):
        t0 = time.time()
        print(f"\n==================== PHASE 2: HCOM1-CLUSTER BALANCED PPO ROUND {it}/{args.rounds} ====================", flush=True)
        tp = f"data/cluster30_rl_it{it}.bin"
        subprocess.run([args.vbin, "--rollout-cluster30-rl", args.rom, args.qarec, args.hseq2, cur_hbrn, tp, str(200 + it), str(args.temp)], check=True)
        run_pty(["scp", "-o", "StrictHostKeyChecking=no", tp, "root@10.10.10.201:/root/hermitCrab_v2/data/"])
        next_pt = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.pt"
        next_hbrn = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.hbrn"
        cmd = (
            f"cd /root/hermitCrab_v2 && CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_hcom1_cluster_a100.py "
            f"--mode ppo --init-pt {cur_pt} --ref-pt {ref_pt} --traj {tp} "
            f"--temp {args.temp} --epochs 4 --lr {args.lr} --kl-coef {args.kl_coef} "
            f"--parity-ref {w_hbrn.replace('.hbrn', '.parity.bin')} "
            f"--out-pt {next_pt} --out-hbrn {next_hbrn}"
        )
        run_pty(["ssh", "-o", "StrictHostKeyChecking=no", "root@10.10.10.201", cmd], timeout=240)
        run_pty([
            "scp", "-o", "StrictHostKeyChecking=no",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn}",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn.replace('.hbrn', '.parity.bin')}",
            "checkpoints/nes_dd2_hermitcrab/",
        ])
        subprocess.run([args.vbin, "--verify-hbrn3", next_hbrn, next_hbrn.replace(".hbrn", ".parity.bin")], check=True)
        ev_dir = f"checkpoints/nes_dd2_hermitcrab/cluster30_eval_it{it}"
        subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, next_hbrn, ev_dir, "long"], check=True)
        print(f"[CLUSTER ROUND {it} FINISHED in {time.time()-t0:.1f}s] -> {next_hbrn} | eval={ev_dir}", flush=True)
        cur_hbrn = next_hbrn
        cur_pt = next_pt


if __name__ == "__main__":
    main()
