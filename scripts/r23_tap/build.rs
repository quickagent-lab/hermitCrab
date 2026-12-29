// Instrument a build-directory copy only. Do not alter the R20/R21 pinned tree.
use std::{env, fs, path::PathBuf};
fn main() {
    let path = "../../hermitcrab_rs/src/hcom1_operator.rs";
    println!("cargo:rerun-if-changed={path}");
    let mut text = fs::read_to_string(path).unwrap();
    for (anchor, replacement) in [
        (
            "pub struct Hcom1Output {",
            "pub struct Hcom1Output {\n    pub r23_slots: [[f32; 64]; 2],",
        ),
        (
            "Hcom1Output {\n            decision_id,",
            "Hcom1Output {\n            r23_slots: [*h_goal, x.get(1).copied().unwrap_or([0.;64])],\n            decision_id,",
        ),
    ] {
        assert_eq!(text.matches(anchor).count(), 1);
        text = text.replace(anchor, replacement);
    }
    let dest = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("tap.rs");
    fs::write(&dest, text).unwrap();
    let wrapper = dest.with_file_name("wrapper.rs");
    fs::write(
        wrapper,
        format!("#[allow(dead_code)] #[path = {:?}] mod tapped;", dest),
    )
    .unwrap();
}
