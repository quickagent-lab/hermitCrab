#!/usr/bin/env python3
"""Unsupervised Perturbation-Resistant Stage-1 Full Clear Training Loop (`HCOM1-Cluster` `CL5 -> CL12`).

ZERO Qwen4, ZERO WRAM, ZERO Router Labels, ZERO Manual Cheats!
Uses:
  - Episodic `z_static[128]` Pure-Pixel Frontier Curiosity (`+3.5` once per novel room/floor!)
  - Fixed Pure-Pixel Stage-2 Green Skyline Detector (`G>120, G>R+60, G>B+60` -> exact `+30.0` victory!)
  - Per-Episode Brightness/Contrast + Time-Jitter Perturbations ("抗干扰"!)
  - 8x LR on `cluster_slot_focus` so each emergent cluster sharpens its own visual attention focus!
  - Tests 3 perturbation trials from `start` (`000000` -> Stage 2 `PH·1`) every 2 rounds and stops early if 3/3 CLEAR!
"""
import argparse
import os
import pty
import re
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
    ap.add_argument("--start-round", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--init-hbrn", default="checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.hbrn")
    ap.add_argument("--init-pt", default="checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.pt")
    ap.add_argument("--ref-pt", default="checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.pt")
    ap.add_argument("--temp", type=float, default=0.60)
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--kl-coef", type=float, default=0.09)
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--ref-uses-a16", action="store_true")
    ap.add_argument("--cs-bin", default="")
    ap.add_argument("--reuse-cs", action="store_true")
    ap.add_argument("--boss-anchor-hbrn", default="")
    ap.add_argument("--cs-weight", type=float, default=0.0)
    ap.add_argument("--cs-decay", type=float, default=0.72)
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()

    run_pty(["scp", "-o", "StrictHostKeyChecking=no", "scripts/ppo_hcom1_dual30_a100.py", "scripts/train_hcom1_cluster_a100.py", "root@10.10.10.201:/root/hermitCrab_v2/scripts/"])
    run_pty(["scp", "-o", "StrictHostKeyChecking=no", args.init_pt, "root@10.10.10.201:/root/hermitCrab_v2/checkpoints/nes_dd2_hermitcrab/"])
    if os.path.abspath(args.ref_pt) != os.path.abspath(args.init_pt):
        run_pty(["scp", "-o", "StrictHostKeyChecking=no", args.ref_pt, "root@10.10.10.201:/root/hermitCrab_v2/checkpoints/nes_dd2_hermitcrab/"])

    cur_hbrn = args.init_hbrn
    cur_pt = f"checkpoints/nes_dd2_hermitcrab/{os.path.basename(args.init_pt)}"
    ref_pt = f"checkpoints/nes_dd2_hermitcrab/{os.path.basename(args.ref_pt)}"

    if args.cs_bin and args.cs_weight > 0.0 and not args.reuse_cs:
        print(f"\n=== EXPORTING VERIFIED LADDER-RECOVERY + SELFPLAY-BOSS PACK -> {args.cs_bin} ===", flush=True)
        ecmd = [args.vbin, "--export-ladder-cs", args.rom, args.qarec, args.hseq2, cur_hbrn, args.cs_bin]
        if args.boss_anchor_hbrn:
            ecmd.append(args.boss_anchor_hbrn)
        subprocess.run(ecmd, check=True)
        run_pty(["scp", "-o", "StrictHostKeyChecking=no", args.cs_bin, "root@10.10.10.201:/root/hermitCrab_v2/data/"])

    if not args.skip_baseline:
        print("\n=== BASELINE STAGE-1 PERTURBATION-RESISTANT CHECK ===", flush=True)
        subprocess.run([args.vbin, "--eval-stage1-clear", args.rom, args.qarec, args.hseq2, cur_hbrn, f"checkpoints/nes_dd2_hermitcrab/s1_clear_base_cl{args.start_round-1}"], check=True)

    cs_w = args.cs_weight
    for idx, it in enumerate(range(args.start_round, args.start_round + args.rounds)):
        t0 = time.time()
        # Final 2 rounds drop cs_w to 0.0 so final convergence is 100% pure unsupervised self-play!
        eff_cs_w = 0.0 if (args.rounds >= 4 and idx >= args.rounds - 2) else cs_w
        print(f"\n==================== STAGE-1 CLEAR PPO ROUND CL{it} (cs_w={eff_cs_w:.3f}) ====================", flush=True)
        tp = f"data/cluster30_s1_it{it}.bin"
        subprocess.run([args.vbin, "--rollout-cluster30-rl", args.rom, args.qarec, args.hseq2, cur_hbrn, tp, str(500 + it), str(args.temp)], check=True)
        run_pty(["scp", "-o", "StrictHostKeyChecking=no", tp, "root@10.10.10.201:/root/hermitCrab_v2/data/"])
        next_pt = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.pt"
        next_hbrn = f"checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it{it}.hbrn"
        cs_flag = f"--cs-traj data/{os.path.basename(args.cs_bin)} --cs-weight {eff_cs_w:.4f}" if (args.cs_bin and eff_cs_w > 0.0) else ""
        ref_a16_flag = "--ref-uses-a16" if args.ref_uses_a16 else ""
        cmd = (
            f"cd /root/hermitCrab_v2 && CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_hcom1_cluster_a100.py "
            f"--mode ppo --init-pt {cur_pt} --ref-pt {ref_pt} {ref_a16_flag} --traj {tp} {cs_flag} "
            f"--temp {args.temp} --epochs 4 --lr {args.lr} --kl-coef {args.kl_coef} --ent-coef {args.ent_coef} "
            f"--parity-ref checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_v0.parity.bin "
            f"--out-pt {next_pt} --out-hbrn {next_hbrn} --seed {42 + it}"
        )
        run_pty(["ssh", "-o", "StrictHostKeyChecking=no", "root@10.10.10.201", cmd], timeout=240)
        run_pty([
            "scp", "-o", "StrictHostKeyChecking=no",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn}",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_hbrn.replace('.hbrn', '.parity.bin')}",
            f"root@10.10.10.201:/root/hermitCrab_v2/{next_pt}",
            "checkpoints/nes_dd2_hermitcrab/",
        ])
        subprocess.run([args.vbin, "--verify-hbrn3", next_hbrn, next_hbrn.replace(".hbrn", ".parity.bin")], check=True)

        # Every round: 5-zone eval + every 2 rounds (or last): full Stage-1 3-perturbation clear test!
        ev_dir = f"checkpoints/nes_dd2_hermitcrab/cluster30_eval_it{it}"
        subprocess.run([args.vbin, "--play-pure-cluster30", args.rom, args.qarec, args.hseq2, next_hbrn, ev_dir, "long"], check=True)

        if it % 2 == 0 or it == args.start_round + args.rounds - 1:
            s1_dir = f"checkpoints/nes_dd2_hermitcrab/s1_clear_cl{it}"
            res = subprocess.run([args.vbin, "--eval-stage1-clear", args.rom, args.qarec, args.hseq2, next_hbrn, s1_dir, "2400"], capture_output=True, text=True, check=True)
            print(res.stdout, flush=True)
            m = re.search(r"perturbation_resistant_clears=(\d+)/3", res.stdout)
            if m and int(m.group(1)) >= 3:
                print(f"\n🏆🏆🏆 ACHIEVED 3/3 PERTURBATION-RESISTANT FULL STAGE-1 CLEAR AT CL{it}!! STOPPING EARLY!", flush=True)
                break
        print(f"[CL{it} FINISHED in {time.time()-t0:.1f}s] -> {next_hbrn}", flush=True)
        cur_hbrn = next_hbrn
        cur_pt = next_pt
        cs_w *= args.cs_decay


if __name__ == "__main__":
    main()
