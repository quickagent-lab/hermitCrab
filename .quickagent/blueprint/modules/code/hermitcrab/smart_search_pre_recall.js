class SmartSearchPreRecallInjection {
  static kind = "module";
  static tags = ["hermitcrab","smart_search","pre_recall","context_engine","kv_cache","warmup","quickagent","plugin"];
  static anchors = ["src/server/builtin_plugins/smart_search/mod.rs","src/runtime/single_agent/context_engine.rs","src/runtime/single_agent/model_call.rs", "scripts/bench_hermitcrab_ab.py", "hermitcrab_rs/src/memory_engine.rs::HermitCrabMemoryEngine::recall"];
  static rules = [
    "模式 C（发送前自动预召回）的接线点在单代理每轮入窗前：context_engine 在标准工作会话里调用 smart_search 的 pre_recall_for_turn，把预召回块以严格 append-only 方式追加到本轮用户消息尾部，不改写已有前缀，因此不破坏 KV-Cache。",
    "预召回块以 [HermitCrab Smart-RAG Pre-Recall (HCE1 v7 + HCOM1 R5c, <耗时>ms)] 作为标题行，正文是受限字数的紧凑卡片：蓝图规则、精确的 file:Lstart-Lend 行号、HCOM1 给出的冲突与前置条件裁决、以及二跳 q_gap 补捞提醒。",
    "门控在召回之前：短寒暄与低信噪比输入直接跳过预召回，只有命中才注入，因此闲聊轮零 Token 开销。",
    "大仓库的代码符号表面由 spawn_background_code_surface_warmup 的去重后台 worker 分批静默写入 SQLite 的 code_symbol_surface_cache；热路径只读缓存并毫秒级返回，绝不在本轮内同步建索引。",
    "空工作区的冷启动会自动在后台同步蓝图，不阻塞首轮回答；需要冷启自同步时不要在前台等待蓝图同步完成。",
    "context_engine 需要读取会话角色来区分工作会话：model_call.rs 中的 SessionRole 与 session_role 必须保持对单代理运行时可见，收紧为私有会导致编译期 E0603（function session_role is private）。"
  ];
  static summary = "模式 C 自动预召回的宿主侧接线与开销边界：smart_search 的 pre_recall_for_turn 在每轮入窗前生成 append-only 的紧凑召回卡片（门控跳过寒暄，保住 KV-Cache），大仓库代码符号表面由去重后台 worker 预热进 SQLite 的 code_symbol_surface_cache，热路径毫秒级返回。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":18,"seq":2964,"note":"archivist update","updated_at":"2026-12-27T04:52:21.494772500+00:00"}];
}