class NesDd2Rewrite13 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","nes","double_dragon_2","hermitcrab","sequence_model","expression_graph","local_rewrite","equivalence_gate","frozen_parent","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/rewrite13.py",
    "scripts/dd2_sequence/rewrite13.py::net_and_conflict",
    "scripts/dd2_sequence/rewrite13.py::source",
    "scripts/dd2_sequence/rewrite13.py::episode",
    "scripts/dd2_sequence/rewrite13.py::main",
  ];
  static summary = "《双截龙2》序列大脑第十三轮「冲突步 → 表达式图局部改写」离线门禁脚本（scripts/dd2_sequence/rewrite13.py）：加载冻结的第八轮 nested.pt 与第十二轮 conflict.pt，用与 conflict12 相同的 68 维特征找冲突步，在该步取门控活跃的 tile 列，把叶子换成下一个叶索引后调用 expression9.Expressions.revise 做局部重算，并与「把该输入改掉后用同一张门控掩码重建整张表达式图」的全量重算逐项比对，断言最大误差 < 1e-4；掩码对齐后该等价性断言通过，局部回溯改写可替代全量重算，但仍未接入 play.rs 或任何手柄动作。";
  static rules = [
    "模块职责与依赖（scripts/dd2_sequence/rewrite13.py）：把第十二轮冲突检测器给出的冲突步接到第九轮表达式图的局部改写上。net_and_conflict() 加载冻结的第八轮 D.parent/'dd2-round8'/'events'/'last'/'nested.pt'（Nested().eval().requires_grad_(False)）与第十二轮 D.parent/'dd2-round12'/'conflict'/'conflict.pt'（Conflict().eval()）；source(split) 与 conflict12 同口径——train / valid 走 event_cache.read(split)，held 走 rows('held') + build；整条链路只离线运行，不写 play.rs 入口、不产生任何手柄动作。",
    "冲突步定位与改写目标选择（rewrite13.episode）：先 mask = gates(net,x) 建 Expressions(x,mask).run(net,a)，再用与 conflict12.make 完全相同的 68 维特征 [x, prev, delta.mean(-1), gate] 喂 Conflict 得 flags = model(feat) >= 0；候选冲突步只保留 4 < t < len(x)-2（两端要留出上下文），无候选则记 skipped=True 返回；取候选中位数 t = candidates[len(candidates)//2]，列取该步门控下第一个活跃 tile col = int(mask[t].nonzero()[0])。",


    "记录的 WEIGHTS 常量不可信（已核对源码）：rewrite13.py 第 12 行的 WEIGHTS 是 65 位字符串，被第 14 行 59 位的 WEIGHTS 覆盖，两者都不是合法的 64 位 sha256；脚本从不校验它（注释写明真实冻结权重由第八轮 / expression9 侧保证），只把该字符串写进 rewrite/<split>.json 的 weights 字段——引用该字段当权重指纹会误导。",
    "结果口径（rewrite13.main）：输出 split、weights 与每局 rows，每条记录含 conflicts（候选冲突步数）、t、col、added / local_nodes = len(links)、full_nodes = len(full.pairs)-1、max_error 与 ratio = local_nodes / max(1, full_nodes)；顶层汇总 max_error 与 mean_ratio（无冲突局按 ratio=0 计入）。ratio 衡量局部重算相对全量重建的新增节点占比，只是重算代价的代理指标，不等于回溯正确性。", "「改写」当前是探测性扰动而非语义修正：old_leaf = graph.pairs[int(graph.roots[t,col])][1]，替换叶取 replacement = (old_leaf+1) % len(graph.leaves)（循环取下一个叶索引），再 graph.revise(t,col,replacement) 得 (branch, states, links)；同时构造 edited = x.clone() 并令 edited[t,col] = graph.leaves[replacement]，用 Expressions(edited, mask) 从头重建整张图作为对照——掩码沿用原图同一张 mask，不对编辑后的输入重算 gates。因此本轮验证的是局部重算与全量重算是否一致，而不是替换内容的正确性。", "内置等价性门禁：期望值取全量重建图的根态 expected = full.states[full.roots]，实际值取原图根态 revised = graph.states[graph.roots].clone() 并把第 col 列整体换成 revise 返回的 states，然后 assert max|expected − revised| < 1e-4。掩码对齐后该断言通过（valid 与 held 均通过，实测误差远低于阈值），局部回溯改写可以替代全量重算；断言在写结果文件之前触发，门禁失败时不产出 rewrite/<split>.json。",
  ];
  static provenance = [{"task_id":"task_413993146c86151dd533d655a5e3aae7","turn":22,"seq":9618,"note":"archivist update","updated_at":"2026-12-29T13:53:01.078225+00:00"}];
}