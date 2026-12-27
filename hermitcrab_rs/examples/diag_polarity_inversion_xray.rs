//! Read-only X-ray: Built-in `polarity_gate` vs 64D Antonym/Negation Geometry
//! vs LOO Zero (`w_i -> 0`) vs Active Flip (`w_i -> -w_i`).
//! ZERO mutations, ZERO writes, `0-bit` verified at start & end.

use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::projector_logic::{
    convert_clause_hybrid_v2, SparsePolarityGate, UnsupervisedCausalExtractor,
};
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn vec_for_phrase(eng: &HermitCrabV2, s: &str) -> Vec64 {
    let toks = eng.segment_open_words(s);
    let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
    let mut acc = [0.0f64; D];
    for y in &ys {
        for d in 0..D {
            acc[d] += y[d];
        }
    }
    smooth_unit64(&acc).0
}

fn bridge_out(eng: &HermitCrabV2, ys: &[Vec64]) -> Vec64 {
    let pb = &eng.bridge_pool.frozen_shells[0];
    let p1 = pb.forward_qk_pass(ys);
    let p2 = pb.forward_qk_pass(&p1.h);
    let mut deck = [0.0f64; D];
    for i in 0..ys.len() {
        for d in 0..D {
            deck[d] += ys[i][d] + p1.h[i][d] + p2.h[i][d];
        }
    }
    let mut raw = [0.0f64; D];
    for r in 0..D {
        let mut s = 0.0;
        for c in 0..D {
            s += pb.w_br[r][c] * deck[c];
        }
        raw[r] = s;
    }
    smooth_unit64(&raw).0
}

fn main() {
    let ckpt_path = std::env::var("HCV2_CKPT")
        .unwrap_or_else(|_| "checkpoints/v2_formal/run_a_100k/v2_formal_a100k.hcv2".to_string());
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&ckpt_path)).expect("load hcv2");
    let eng = HermitCrabV2::from_checkpoint(ckpt);
    let pb = &eng.bridge_pool.frozen_shells[0];
    println!("================================================================================");
    println!("  只读 X 光 · v2_formal_a100k 内置极性门 + 64D 反义几何 + 归零/主动反转对照");
    println!("  初始 0-bit: {:?}", eng.audit_0bit_integrity());
    println!("================================================================================");

    // 1. Built-in `eng.polarity_gate` (NO 16-pair side patch!)
    println!("\n[1. v2_formal_a100k 内置 polarity_gate 原始能量 (e_word, e_pair, e_max)]");
    let sents = [
        ("刘邦-肯定", "功高震主会引发帝王猜忌"),
        ("刘邦-肯定2", "帝王猜忌会导致功臣被杀"),
        ("朱元璋-肯定", "战功赫赫会引发皇帝起疑"),
        ("朱元璋-肯定2", "皇帝起疑会导致将领被诛"),
        ("李世民-肯定", "战功赫赫会引发皇帝重视"),
        ("李世民-否定", "皇帝重视不会导致将领被诛"),
        ("独立谓词-肯定", "会导致"),
        ("独立谓词-否定", "不会导致"),
        ("独立谓词-肯定2", "会引发"),
        ("独立谓词-否定2", "不会引发"),
        ("物理-低", "海拔越高会导致气压越低"),
        ("物理-高", "压力锅会导致气压升高"),
        ("遮关系1", "蓝晶受热和赤雾摆在同一个房间里"),
        ("遮关系2", "展厅里陈列着赤雾与铁桥软化"),
        ("日常-否定", "他没有去北京"),
        ("日常-肯定", "他去了北京"),
    ];
    for (lbl, s) in sents {
        let toks = eng.segment_open_words(s);
        let fv = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &toks, None);
        let (e0, e1, em) = eng.polarity_gate.negation_energy(&fv);
        println!(
            "  {:12} | max={:.4} (w={:.4}, p={:.4}) | 判={} | toks={:?}",
            lbl,
            em,
            e0,
            e1,
            if em >= 0.08 { "¬否定" } else { " 肯定" },
            toks
        );
    }

    // 2. 64D Geometry of Antonym / Negation Pairs
    println!("\n[2. 底层 64D 语义空间：肯定 vs 否定 / 反义余弦 (越接近 -1 越反平行)]");
    let pairs = [
        ("会导致", "不会导致"),
        ("会引发", "不会引发"),
        ("是", "不是"),
        ("能", "不能"),
        ("有", "没有"),
        ("升高", "降低"),
        ("越低", "升高"),
        ("猜忌", "重视"),
        ("猜忌", "起疑"),
        ("被杀", "被诛"),
        ("功高震主", "战功赫赫"),
    ];
    for (a, b) in pairs {
        let va = vec_for_phrase(&eng, a);
        let vb = vec_for_phrase(&eng, b);
        let ta = eng.segment_open_words(a);
        let tb = eng.segment_open_words(b);
        let ya = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &ta);
        let yb = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &tb);
        let ba = bridge_out(&eng, &ya);
        let bb = bridge_out(&eng, &yb);
        println!(
            "  {:8} ↔ {:8} | converter cos={:+.4} | bridge cos={:+.4}",
            a,
            b,
            cos64(&va, &vb),
            cos64(&ba, &bb)
        );
    }

    // 3. Token-by-token LOO Zero (`w_i -> 0`) vs Active Flip (`w_i -> -w_i`) on bridge output
    println!("\n[3. 逐词手术：留一归零 Δ_zero (w→0) vs 主动反转 Δ_flip (w→-w)]");
    for (lbl, s) in [
        ("李世民-否定", "皇帝重视不会导致将领被诛"),
        ("刘邦-肯定2", "帝王猜忌会导致功臣被杀"),
        ("日常-否定", "他没有去北京"),
    ] {
        let toks = eng.segment_open_words(s);
        let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
        let base = bridge_out(&eng, &ys);
        println!("\n  [{}] 原句: {} | toks={:?}", lbl, s, toks);
        for i in 0..toks.len() {
            let mut y_zero = ys.clone();
            y_zero[i] = [0.0; D];
            let mut y_flip = ys.clone();
            for d in 0..D {
                y_flip[i][d] = -y_flip[i][d];
            }
            let d_zero = 1.0 - cos64(&base, &bridge_out(&eng, &y_zero));
            let d_flip = 1.0 - cos64(&base, &bridge_out(&eng, &y_flip));
            let ratio = if d_zero > 1e-6 { d_flip / d_zero } else { 0.0 };
            println!(
                "    tok[{:2}] {:6} | Δ_zero={:.4} | Δ_flip={:.4} | flip/zero={:.2}x",
                i, toks[i], d_zero, d_flip, ratio
            );
        }
    }

    // 4. Also check causal edge polarity score in UnsupervisedCausalExtractor!
    println!("\n[4. 检查 UnsupervisedCausalExtractor 在肯定/否定句上的原始 directional pair 分数]");
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: pb,
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };
    for (lbl, s, a, b) in [
        ("刘邦-肯定2", "帝王猜忌会导致功臣被杀", "帝王猜忌", "功臣被杀"),
        ("李世民-否定", "皇帝重视不会导致将领被诛", "皇帝重视", "将领被诛"),
        ("Mirror5反边", "企业虚增收入会引发财务造假", "虚增收入", "财务造假"),
    ] {
        let (ab, ba, bg_ab, bg_ba, asym_ab, asym_ba) =
            ext.score_directional_pair(s, a, b, &mut |t| eng.segment_open_words(t));
        println!(
            "  {:12} | {}→{}: imp={:+.3} bg={:+.3} asym={:+.3} | 反向 imp={:+.3} bg={:+.3} asym={:+.3}",
            lbl, a, b, ab, bg_ab, asym_ab, ba, bg_ba, asym_ba
        );
    }

    println!("\n  结束 0-bit: {:?}", eng.audit_0bit_integrity());
    println!("================================================================================");
}
