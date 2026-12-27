#!/usr/bin/env python3
"""Hot-start fine-tuner for HermitCrab V2 Storyteller (`说书人`, 8L×512D, ~1.5 min on A100)."""
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hippo_chinese_realizer_v3_a100 import export_hcr3_fp16
from train_hippo_chinese_realizer_v45_a100 import generate_no_repeat
from train_pure_writer_a100 import batch_sft, encode_chars, eval_loss, load_hcb5_char2id
from train_spine_grounded_512d_a100 import load_hcr3_to_model


def main():
    seed = 20261225
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda:1")

    hcb = Path("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    init_hcr = Path("checkpoints/exp_pure_writer_human_512d_8l/pure_writer_512d_8l.hcr")
    cdir = Path("checkpoints/storyteller_corpus")
    out_dir = Path("checkpoints/exp_storyteller_512d_8l")
    out_dir.mkdir(parents=True, exist_ok=True)

    c2i = load_hcb5_char2id(hcb)
    i2c = {v: k for k, v in c2i.items()}
    model = load_hcr3_to_model(init_hcr, device)

    tr, va = [], []
    with gzip.open(cdir / "story_sft_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            tr.append((r["src"], r["tgt"]))
    with gzip.open(cdir / "story_sft_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            va.append((r["src"], r["tgt"]))
    print(f"Storyteller SFT: train={len(tr)} | valid={len(va)} | init={init_hcr}")

    tr_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in tr]
    va_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in va]

    epochs, bs, lr = 4, 64, 1.8e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(tr_p) / bs), eta_min=lr * 0.08)

    best_val, best_sd = float("inf"), None
    hist = []
    t_all = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ls, nb = 0.0, 0
        for inp, lab in batch_sft(tr_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, bs, device, True, rng):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lab.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ls += float(loss.item())
            nb += 1
        tr_l = ls / max(1, nb)
        va_l = eval_loss(model, va_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, bs, device, rng)
        hist.append({"ep": ep, "tr": round(tr_l, 4), "val": round(va_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Storyteller] ep={ep}/{epochs} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    out_hcr = out_dir / "storyteller_512d_8l.hcr"
    nb_bytes = export_hcr3_fp16(model, out_hcr)
    print(f"Exported {out_hcr} ({nb_bytes/1e6:.2f} MB FP16) in {time.time()-t_all:.1f}s")

    probes = [
        "[对话转述] 主题:曹仁南郡决策 | 对话:曹洪：彝陵失守后我军无法据守南郡，那我们是不是弃城撤退。 / 曹仁：失了南郡连荆州都难保，不，我宁死不弃南郡。 / 曹仁：守是守不住了，我估计丞相也发不出救兵来。 / 曹仁：弃城。",
        "[对话转述] 主题:项目上线决策 | 对话:小李：核心支付接口还在报错，我们不如推迟一周上线。 / 老张：错过这次大促损失太大，我们绝不推迟上线。 / 老张：测试组说今晚肯定修不完报错，强上会出事故。 / 老张：推迟一周上线。",
        "[对话转述] 主题:借伞 | 对话:阿明：外面下这么大的雨，你没带伞怎么回家？ / 小华：我以为下午就会放晴，谁知道越来越大了。 / 阿明：我包里有把备用的折叠伞，你先拿去用吧。 / 小华：太谢谢你了，明天一早我还给你。",
        "[关系成文] 主干:他明知前方山路险峻且天色已晚 → 依然背着药品坚持赶往村里 | 关系:1→2[转折]",
    ]
    samples = []
    for p in probes:
        out = generate_no_repeat(model, encode_chars(p, c2i), i2c, device, max_new_tokens=160, repetition_penalty=1.08, no_repeat_ngram=6)
        print(f"  PROBE: {p[:55]}...\n    => {out}", flush=True)
        samples.append({"prompt": p, "output": out})

    (out_dir / "report.json").write_text(
        json.dumps({"hist": hist, "best_val": round(best_val, 4), "samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
