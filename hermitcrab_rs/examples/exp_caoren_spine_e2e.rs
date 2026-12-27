//! Zero-Hand-Label End-to-End Closed-Loop Test:
//! Raw Multi-Turn Dialogue -> Semantic Eye (`nli_cross`) + `8×8` Logic Check
//! -> Auto-Built Spine+Relation Packet -> `spine_grounded` Mouth Weaving -> NLI Self-Audit!
//!
//! Strictly ZERO hand-written relation tags inside the dialogue input.
//! Every `i→j[REL]` tag fed to the mouth is computed LIVE by `nli_cross_512d.hnli`!

use hermitcrab_rs::hippocampus_v2::nli_cross::NliVerdict;
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;
use std::time::Instant;

struct DialogueCase {
    title: &'static str,
    theme: &'static str,
    turns: &'static [(&'static str, &'static str)],
}

fn run_case(eng: &HermitCrabV2, case: &DialogueCase, mouth_label: &str) {
    let t0 = Instant::now();
    let h5 = eng.hippo_512.as_ref().expect("hcb5 mounted");
    let writer = eng
        .writing_realizer
        .as_ref()
        .or(h5.realizer.as_ref())
        .expect("mouth mounted");

    println!("\n--------------------------------------------------------------------------------");
    println!("[案例] {} | 主题: {} | 嘴: {}", case.title, case.theme, mouth_label);
    println!("  原始输入 (零手工标签):");
    for (i, (spk, txt)) in case.turns.iter().enumerate() {
        println!("    t{} · {}: {}", i, spk, txt);
    }

    // Step 1: Semantic Eye computes live pairwise relations across ALL adjacent turns + origin->end + conflicts!
    let n = case.turns.len();
    let mut adj_rel_tags: Vec<String> = Vec::new();
    let mut long_range_notes: Vec<String> = Vec::new();
    println!("  [Step 1] 语义眼 nli_cross 自动计算的关系矩阵:");
    for i in 0..n {
        for j in (i + 1)..n {
            let (v, sc) = eng
                .score_nli_pair(case.turns[i].1, case.turns[j].1)
                .expect("nli mounted");
            let is_adj = j == i + 1;
            let is_endpoint = i == 0 && j == n - 1;
            if is_adj || is_endpoint || (i == 1 && j == n - 1) || v == NliVerdict::Contradict {
                println!(
                    "    t{}→t{}: {} [N={:+.2} E={:+.2} C={:+.2}]",
                    i,
                    j,
                    v.as_zh(),
                    sc[0],
                    sc[1],
                    sc[2]
                );
            }
            if is_adj {
                match v {
                    NliVerdict::Contradict => adj_rel_tags.push(format!("{}→{}[转折]", i + 1, j + 1)),
                    NliVerdict::Entail => adj_rel_tags.push(format!("{}→{}[因果]", i + 1, j + 1)),
                    NliVerdict::Neutral => {}
                }
            } else if v == NliVerdict::Contradict {
                let spk_i = case.turns[i].0;
                let spk_j = case.turns[j].0;
                if spk_i == spk_j {
                    long_range_notes.push(format!("{}后面的决定与自己先前所言前后矛盾", spk_j));
                } else {
                    long_range_notes.push(format!("{}与{}的表态前后矛盾", spk_j, spk_i));
                }
            } else if is_endpoint && v == NliVerdict::Entail {
                let spk_i = case.turns[i].0;
                let spk_j = case.turns[j].0;
                if spk_i == spk_j {
                    long_range_notes.push(format!("{}最终又兜回了自己最初的提议", spk_j));
                } else {
                    long_range_notes.push(format!("{}最终又兜回了{}最初的提议", spk_j, spk_i));
                }
            }
        }
    }

    // Step 2: Dynamically construct the `[关系成文]` packet strictly from LIVE semantic-eye outputs!
    let mut spine_parts: Vec<String> = case
        .turns
        .iter()
        .map(|(spk, txt)| format!("{}说：“{}”", spk, txt.trim_end_matches('。')))
        .collect();
    if !long_range_notes.is_empty() {
        let idx_prev = spine_parts.len();
        spine_parts.push(long_range_notes.join("，"));
        adj_rel_tags.push(format!("{}→{}[总结]", idx_prev, idx_prev + 1));
    }

    let prompt = if adj_rel_tags.is_empty() {
        format!(
            "[事实成文] 主题:{} | 事实:{}",
            case.theme,
            spine_parts.join("；")
        )
    } else {
        format!(
            "[关系成文] 主题:{} | 主干:{} | 关系:{}",
            case.theme,
            spine_parts.join(" → "),
            adj_rel_tags.join("，")
        )
    };
    println!("  [Step 2] 自动生成的动态主干+关系包:");
    println!("    {}", prompt);

    // Step 3: Mouth weaves the packet into fluent Chinese (zero hidden vector leak!)
    // Faithful spine weaving: default `repetition_penalty=1.0, no_repeat_ngram=0` so quotes `“`
    // and mandatory source keywords (e.g. `推迟一周上线`, `弃城`) are NEVER corrupted!
    let rep_p: f32 = std::env::var("REP_P")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let ng: usize = std::env::var("NO_REPEAT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let t_gen = Instant::now();
    let draft = writer.generate_with_guard(
        &prompt,
        &h5.char_to_id,
        &h5.id_to_char,
        240,
        rep_p,
        ng,
    );
    let gen_ms = t_gen.elapsed().as_millis();
    println!("  [Step 3] 小嘴成文 ({}ms):", gen_ms);
    println!("    => {}", draft);

    // Step 4: Honest Turn-Coverage & Semantic-Eye Self-Audit!
    let mut cov_hits = 0usize;
    let mut missing = Vec::new();
    for (i, (spk, txt)) in case.turns.iter().enumerate() {
        let probe_chars: String = txt
            .chars()
            .filter(|c| !matches!(*c, '，' | '。' | '？' | '！' | '、' | ' '))
            .take(4)
            .collect();
        if draft.contains(spk) || (!probe_chars.is_empty() && draft.contains(&probe_chars)) {
            cov_hits += 1;
        } else {
            missing.push(format!("t{}({})", i, spk));
        }
    }
    let source_all = case
        .turns
        .iter()
        .map(|(s, t)| format!("{}说{}", s, t))
        .chain(long_range_notes.iter().cloned())
        .collect::<Vec<_>>()
        .join("");
    let sents: Vec<&str> = draft
        .split(&['。', '！', '？', '\n'][..])
        .map(|s| s.trim())
        .filter(|s| s.chars().count() >= 6)
        .collect();
    let mut n_contra = 0usize;
    let mut n_neut = 0usize;
    let mut n_ent = 0usize;
    for s in &sents {
        let (v, sc) = eng.score_nli_pair(&source_all, s).unwrap();
        match v {
            NliVerdict::Contradict => n_contra += 1,
            NliVerdict::Neutral => n_neut += 1,
            NliVerdict::Entail => n_ent += 1,
        }
        println!(
            "    [自检] {} [N={:+.2} E={:+.2} C={:+.2}] «{}»",
            v.as_zh(),
            sc[0],
            sc[1],
            sc[2],
            s
        );
    }
    println!(
        "  [Step 4] 诚实总账: 轮次覆盖={}/{} (漏={:?}) | 蕴含={} 中性={} 矛盾={} | 总耗时={}ms",
        cov_hits,
        n,
        missing,
        n_ent,
        n_neut,
        n_contra,
        t0.elapsed().as_millis()
    );
}

fn main() {
    let writer_path = std::env::var("WRITER_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_spine_grounded_512d_8l/spine_grounded_512d_8l.hcr".to_string()
    });
    let label = std::env::var("MOUTH_LABEL").unwrap_or_else(|_| writer_path.clone());

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_formal/run_a_100k/v2_formal_a100k.hcv2",
    ))
    .expect("load hcv2");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    eng.load_nli_cross_512(Path::new("checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli"))
        .expect("load hnli");
    eng.load_writing_realizer_hcr3(Path::new(&writer_path))
        .expect("load spine writer");

    let cases = [
        DialogueCase {
            title: "《新三国》曹仁曹洪弃城决策（零手工标签）",
            theme: "曹仁南郡决策",
            turns: &[
                ("曹洪", "彝陵失守后我军无法据守南郡，那我们是不是弃城撤退。"),
                ("曹仁", "失了南郡连荆州都难保，不，我宁死不弃南郡。"),
                ("曹仁", "守是守不住了，我估计丞相也发不出救兵来。"),
                ("曹仁", "弃城。"),
            ],
        },
        DialogueCase {
            title: "零样本迁移·现代团队是否推迟上线（零手工标签）",
            theme: "项目上线决策",
            turns: &[
                ("小李", "核心支付接口还在报错，我们不如推迟一周上线。"),
                ("老张", "错过这次大促损失太大，我们绝不推迟上线。"),
                ("老张", "测试组说今晚肯定修不完报错，强上会出事故。"),
                ("老张", "推迟一周上线。"),
            ],
        },
    ];

    for c in &cases {
        run_case(&eng, c, &label);
    }
    println!("\n全器官 0-bit 完整性: {:?}", eng.audit_0bit_integrity());
}
