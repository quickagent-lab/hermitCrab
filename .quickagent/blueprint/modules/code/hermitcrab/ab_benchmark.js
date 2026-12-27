class HermitcrabAbBenchmark {
  static kind = "module";
  static tags = ["python","benchmark","ab_test","hermitcrab","rag_prerecall","tool_mode","quickagent","latency","token_savings"];
  static anchors = ["scripts/bench_hermitcrab_ab.py","data/quickagent_bench/ab_benchmark_result.json"];
  static rules = [
    "scripts/bench_hermitcrab_ab.py 是同题对照基准：固定同一模型与同一组口语化工程题，在 temperature=0.0、关闭 thinking 下比较「无寄居蟹（仅 list_dir/search_text/read_file）」与「有寄居蟹」两条链路，逐题记录 wall_s、LLM 轮次、工具调用数、prompt/completion token 与事实命中数，结果写入 data/quickagent_bench/ab_benchmark_result.json。",
    "对照组不做任何文件隐藏（.quickagent/blueprint 也对 search_text 开放），差异只在系统提示与是否挂 smart_search：无寄居蟹组引导用 search_text/list_dir/read_file 自行定位，有寄居蟹组引导先调一次 smart_search、证据足够就直接作答、仅在需要源码细节时补一次 read_file；改基准时须保持这份对等性，否则提速会被基线削弱污染。",
    "寄居蟹侧通过常驻子进程协议调用：启动一次 release 版 examples/ab_bench_helper（参数为工作区根、临时 sqlite 大脑库、HCE1 256d 权重、HCOM1 权重），stdin 按行写 {\"query\",\"top_k\"}，stdout 按行读回含 latency_ms 的 JSON；正式测量前先发一次 warmup recall 抵消首次调用偏差。",
    "判分为关键词组 must_any：每题若干等价关键词组，答案文本小写子串命中任一组内词得 1 分，输出 hit=命中组数/总组数 与缺失组；这是粗粒度事实覆盖判据，不评估推理过程正确性，也不衡量答案冗余或幻觉。",
    "三种测法：main() 跑 A（无寄居蟹）与 B（把 smart_search 作为普通工具挂给模型）；--mode-c 跑 C（先 recall(question, 3)，把最多 2800 字符的召回 JSON 注入 user 消息，且不给任何工具、单轮作答）。C 组用于量化「预召回注入」而非「工具形态」的收益。",
    "对比观察（依赖模型与提示词，换模型需重测）：工具形态下模型在 smart_search 命中后仍倾向追加 read_file/search_text 核实，抵消了轮次与 token 收益；预召回单轮形态才直接反映检索本身带来的提速。",
    "复跑前提：ab_bench_helper 与 HCE1/HCOM1 权重来自 codex-workspace-mcp 仓库的 release 构建；LLM_URL 与 MODEL 是脚本内硬编码常量，换端点或模型必须改常量，否则对照结果不可比。"
  ];
  static summary = "寄居蟹 A/B/C 同题对照基准脚本：同一模型与同一组口语化工程题下，分别测无寄居蟹基线、smart_search 工具形态（B）与发送前自动预召回注入 Top-3 卡片的单轮形态（C），逐题统计耗时、LLM 轮次、工具调用与 token，用 must_any 关键词组判事实命中；寄居蟹侧走 release ab_bench_helper 常驻子进程按行 JSON 协议并先 warmup。";
}