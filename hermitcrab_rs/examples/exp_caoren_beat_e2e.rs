//! Zero-Hand-Label End-to-End CPU Test · Beat-by-Beat Storyteller v4 (`逐拍说书人`)
//! ===============================================================================
//! Pipeline:
//!   1. Raw multi-turn dialogue (zero hand labels!)
//!   2. Live `nli_cross_512d.hnli` + speaker equality assigns each beat's `关系` tag:
//!      `开场 / 继续补充 / 自转矛盾 / 反驳对方 / 回应赞同 / 回应接话 / 回扣开场`
//!   3. Beat-by-beat storyteller mouth (`BEAT_HCR`, 1 single speaker per beat -> zero swaps!)
//!      with safe long-window anti-repeat (`NO_REPEAT_N`, default `9`, `REP_P=1.0`).
//!   4. Strict Proposition-Level Self-Audit:
//!      - Exact speaker binding (`sent.contains(spk)`)
//!      - Zero verbatim quotes (`“”`)
//!      - Intra-beat literal duplicate sub-clause detection & folding (`重复子式子`)
//!      - Intra-beat bidirectional `nli_cross` semantic-equivalence check (never collapses cross-turn `回扣开场`!)
//!      - Reverse core-content bigram recall (`漏信息` audit)
//!      - Forward `nli_cross` contradiction check against its own source utterance
//!      - Cross-beat opening-phrase repetition warning
//!      - `0-bit` integrity check

use hermitcrab_rs::hippocampus_v2::nli_cross::NliVerdict;
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

struct DialogueCase {
    title: &'static str,
    theme: &'static str,
    turns: &'static [(&'static str, &'static str)],
}

fn assign_rel(
    turn_idx: usize,
    n_turns: usize,
    same_spk: bool,
    prev_sc: [f32; 3],
    t0_sc: [f32; 3],
) -> &'static str {
    if turn_idx == 0 {
        return "开场";
    }
    let [_pn, pe, pc] = prev_sc;
    let [t0n, t0e, t0c] = t0_sc;
    if n_turns >= 3
        && turn_idx == n_turns - 1
        && t0e > 0.35
        && t0e > t0c + 0.25
        && t0e > t0n + 0.15
    {
        return "回扣开场";
    }
    if same_spk {
        if pc > 0.35 && pc > pe + 0.15 {
            "自转矛盾"
        } else {
            "继续补充"
        }
    } else if pc > 0.35 && pc > pe + 0.15 {
        "反驳对方"
    } else if pe > 0.35 && pe > pc + 0.15 {
        "回应赞同"
    } else {
        "回应接话"
    }
}

fn split_clauses(s: &str) -> Vec<&str> {
    s.split(&['，', '。', '！', '？', '；'][..])
        .map(|x| x.trim())
        .filter(|x| !x.is_empty())
        .collect()
}

/// Remove exact or substring-contained duplicate sub-clauses inside a single beat
/// (keeps first occurrence; e.g. `不过他宁死不弃南郡，宁死不弃南郡` -> `不过他宁死不弃南郡。`).
fn dedup_literal_clauses(s: &str) -> (String, Vec<String>) {
    let clauses = split_clauses(s);
    let mut kept: Vec<&str> = Vec::new();
    let mut dups: Vec<String> = Vec::new();
    for c in clauses {
        let clen = c.chars().count();
        let is_dup = kept.iter().any(|prev| *prev == c || (clen >= 4 && prev.contains(c)));
        if is_dup {
            dups.push(c.to_string());
        } else {
            kept.push(c);
        }
    }
    if dups.is_empty() {
        return (s.to_string(), dups);
    }
    let mut out = kept.join("，");
    if !out.is_empty() && !out.ends_with('。') && !out.ends_with('！') && !out.ends_with('？') {
        out.push('。');
    }
    (out, dups)
}

/// Check semantic equivalence ONLY between distinct sub-clauses inside the SAME beat
/// (`E(a, b) > 0.35 && E(b, a) > 0.35`). Never touches cross-turn `回扣开场`!
fn find_semantic_dup_clauses(eng: &HermitCrabV2, s: &str) -> Vec<(String, String, f32, f32)> {
    let clauses: Vec<&str> = split_clauses(s)
        .into_iter()
        .filter(|c| c.chars().count() >= 5)
        .collect();
    let mut out = Vec::new();
    for i in 0..clauses.len() {
        for j in (i + 1)..clauses.len() {
            let a = clauses[i];
            let b = clauses[j];
            if a == b {
                continue;
            }
            let (_, sab) = eng.score_nli_pair(a, b).expect("nli mounted");
            if sab[1] > 0.35 && sab[1] > sab[2] + 0.25 {
                let (_, sba) = eng.score_nli_pair(b, a).expect("nli mounted");
                if sba[1] > 0.35 && sba[1] > sba[2] + 0.25 {
                    out.push((a.to_string(), b.to_string(), sab[1], sba[1]));
                }
            }
        }
    }
    out
}

fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// Pure character-level content bigram recall from source utterance into generated beat.
/// Zero hardcoded domain word lists — skips only punctuation and pronouns (`我/你/他/这/那/的/了`).
fn bigram_recall(utt: &str, sent: &str) -> (f32, usize, usize, Vec<String>) {
    let skip = ['我', '你', '他', '她', '它', '们', '这', '那', '的', '了', '吗', '呢', '吧', '啊', '呀', '就', '都', '也', '在', '是', '有'];
    let mut bgs: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let chars: Vec<char> = utt.chars().collect();
    for w in chars.windows(2) {
        if is_cjk(w[0]) && is_cjk(w[1]) && !skip.contains(&w[0]) && !skip.contains(&w[1]) {
            let bg: String = w.iter().collect();
            if seen.insert(bg.clone()) {
                bgs.push(bg);
            }
        }
    }
    if bgs.is_empty() {
        // Ultra-short 1-2 char turn (e.g. "弃城。") -> exact CJK char check
        let core: String = utt.chars().filter(|c| is_cjk(*c)).collect();
        if core.is_empty() {
            return (1.0, 0, 0, Vec::new());
        }
        let hit = if sent.contains(&core) { 1 } else { 0 };
        let miss = if hit == 1 { Vec::new() } else { vec![core] };
        return (hit as f32, hit, 1, miss);
    }
    let mut hit = 0usize;
    let mut missing = Vec::new();
    for bg in &bgs {
        if sent.contains(bg) {
            hit += 1;
        } else {
            missing.push(bg.clone());
        }
    }
    let ratio = hit as f32 / bgs.len() as f32;
    missing.truncate(5);
    (ratio, hit, bgs.len(), missing)
}

fn run_case(eng: &HermitCrabV2, case: &DialogueCase, mouth_label: &str, rep_p: f32, ng: usize) {
    let t_case = Instant::now();
    let h5 = eng.hippo_512.as_ref().expect("hcb5 mounted");
    let writer = eng
        .writing_realizer
        .as_ref()
        .or(h5.realizer.as_ref())
        .expect("mouth mounted");

    let n = case.turns.len();
    let mut story_sents: Vec<String> = Vec::with_capacity(n);
    let mut spk_ok = 0usize;
    let mut quote_clean = 0usize;
    let mut nli_ok = 0usize;
    let mut dup_fixed_total = 0usize;
    let mut sem_dup_total = 0usize;
    let mut recall_ok = 0usize;
    let mut open_repeat_notes: Vec<String> = Vec::new();
    let mut prev_opener = String::new();

    let (_, t0_utt) = case.turns[0];
    println!("\n--------------------------------------------------------------------------------");
    println!(
        "[案例] {} | 主题: {} | 嘴: {} (rep_p={}, nr={})",
        case.title, case.theme, mouth_label, rep_p, ng
    );
    for i in 0..n {
        let (spk, utt) = case.turns[i];
        let prev_sc = if i > 0 {
            eng.score_nli_pair(case.turns[i - 1].1, utt)
                .expect("nli mounted")
                .1
        } else {
            [0.0, 0.0, 0.0]
        };
        let t0_sc = if i > 0 {
            eng.score_nli_pair(t0_utt, utt).expect("nli mounted").1
        } else {
            [0.0, 0.0, 0.0]
        };
        let same_spk = i > 0 && spk == case.turns[i - 1].0;
        let rel = assign_rel(i, n, same_spk, prev_sc, t0_sc);

        let prompt = format!("[转述拍] 关系:{} | 说话人:{} | 原话:{}", rel, spk, utt);
        let t_g = Instant::now();
        let raw_sent = writer.generate_with_guard(&prompt, &h5.char_to_id, &h5.id_to_char, 96, rep_p, ng);
        let ms = t_g.elapsed().as_millis();

        // Intra-beat literal sub-clause dedup (same speaker + same beat => true duplicate!)
        let (sent, lit_dups) = dedup_literal_clauses(&raw_sent);
        if !lit_dups.is_empty() {
            dup_fixed_total += lit_dups.len();
        }
        // Intra-beat bidirectional semantic equivalence check
        let sem_dups = find_semantic_dup_clauses(eng, &sent);
        sem_dup_total += sem_dups.len();

        // Extract transition opener (after speaker name) to flag cross-beat monotony
        let after_spk = sent.strip_prefix(spk).unwrap_or(&sent);
        let opener: String = after_spk.chars().take(4).collect();
        if !prev_opener.is_empty() && opener == prev_opener {
            open_repeat_notes.push(format!("t{}→t{} 重复起手「{}」", i - 1, i, opener));
        }
        prev_opener = opener;

        let has_spk = sent.contains(spk);
        let no_quote = !sent.contains('“') && !sent.contains('”');
        let (verdict, sc) = eng.score_nli_pair(utt, &sent).expect("nli mounted");
        let not_contra = !(verdict == NliVerdict::Contradict && sc[2] > 0.6);
        let (rec, r_hit, r_tot, r_miss) = bigram_recall(utt, &sent);
        let rec_pass = rec >= 0.50;

        if has_spk {
            spk_ok += 1;
        }
        if no_quote {
            quote_clean += 1;
        }
        if not_contra {
            nli_ok += 1;
        }
        if rec_pass {
            recall_ok += 1;
        }

        println!(
            "  t{} [{}|{}|{}ms] spk={} quote={} nli={}(C={:+.2}) rec={}/{}({:.0}%){}",
            i,
            rel,
            spk,
            ms,
            if has_spk { "OK" } else { "MISS" },
            if no_quote { "OK" } else { "QUOTE" },
            verdict.as_zh(),
            sc[2],
            r_hit,
            r_tot,
            rec * 100.0,
            if !lit_dups.is_empty() {
                format!(" | 折叠重复子式子={:?}", lit_dups)
            } else {
                String::new()
            }
        );
        if !sem_dups.is_empty() {
            println!("    [语义等价子式子预警]: {:?}", sem_dups);
        }
        if !rec_pass {
            println!("    [漏信息预警]: 缺失二字锚 {:?}", r_miss);
        }
        println!("    => {}", sent);
        story_sents.push(sent);
    }

    println!("\n  [拼接成文 ({}ms)]:", t_case.elapsed().as_millis());
    println!("    {}", story_sents.join(""));
    println!(
        "  [自审]: 说话人 {}/{} | 零引语 {}/{} | 无矛盾 {}/{} | 锚点召回≥50% {}/{} | 折叠重复 {} | 语义等价预警 {}",
        spk_ok, n, quote_clean, n, nli_ok, n, recall_ok, n, dup_fixed_total, sem_dup_total
    );
    if !open_repeat_notes.is_empty() {
        println!("  [跨拍起手雷同]: {}", open_repeat_notes.join("，"));
    }
}

fn main() {
    let beat_path = std::env::var("BEAT_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_beat_v4_512d_8l/beat_v4_512d_8l.hcr".to_string()
    });
    let ckpt_path = std::env::var("HCV2_CKPT").unwrap_or_else(|_| {
        "checkpoints/v2_formal/run_a_100k/v2_formal_a100k.hcv2".to_string()
    });
    let rep_p: f32 = std::env::var("REP_P")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let ng: usize = std::env::var("NO_REPEAT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);

    println!("================================================================================");
    println!("  HermitCrab V2 · 逐拍说书人 + 子式子判重 + 漏信息回检 (零手工标签)");
    println!("  BEAT_HCR: {} | rep_p={} | no_repeat_ngram={}", beat_path, rep_p, ng);
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&ckpt_path))
        .unwrap_or_else(|e| panic!("load {}: {}", ckpt_path, e));
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    eng.load_nli_cross_512(Path::new("checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli"))
        .expect("load hnli");
    eng.load_writing_realizer_hcr3(Path::new(&beat_path))
        .expect("load beat realizer");

    let cases = [
        DialogueCase {
            title: "曹仁曹洪南郡决策",
            theme: "曹仁南郡决策",
            turns: &[
                ("曹洪", "彝陵失守后我军无法据守南郡，那我们是不是弃城撤退。"),
                ("曹仁", "失了南郡连荆州都难保，不，我宁死不弃南郡。"),
                ("曹仁", "守是守不住了，我估计丞相也发不出救兵来。"),
                ("曹仁", "弃城。"),
            ],
        },
        DialogueCase {
            title: "小李老张上线决策",
            theme: "项目上线决策",
            turns: &[
                ("小李", "核心支付接口还在报错，我们不如推迟一周上线。"),
                ("老张", "错过这次大促损失太大，我们绝不推迟上线。"),
                ("老张", "测试组说今晚肯定修不完报错，强上会出事故。"),
                ("老张", "推迟一周上线。"),
            ],
        },
        DialogueCase {
            title: "阿明小华借伞",
            theme: "借伞",
            turns: &[
                ("阿明", "外面下这么大的雨，你没带伞怎么回家？"),
                ("小华", "我以为下午就会放晴，谁知道越来越大了。"),
                ("阿明", "我包里有把备用的折叠伞，你先拿去用吧。"),
                ("小华", "太谢谢你了，明天一早我还给你。"),
            ],
        },
    ];

    for c in &cases {
        run_case(&eng, c, &beat_path, rep_p, ng);
    }

    println!("\n  全器官 0-bit 完整性: {:?}", eng.audit_0bit_integrity());
    println!("================================================================================");
}
