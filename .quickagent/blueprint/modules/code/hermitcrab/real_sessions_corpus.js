class RealSessionsCorpusExtractor {
  static kind = "module";
  static tags = ["python","data_hygiene","redaction","privacy","corpus","holdout_split","hermitcrab"];
  static anchors = ["scripts/extract_real_sessions.py"];
  static rules = [
    "scripts/extract_real_sessions.py 是只读抽取脚本：以 sqlite3 的 file:...?mode=ro uri 打开各工作区 codex_state.db，并只读读取 Antigravity transcript，抽取 symbol_business_contexts、memories、agent_tasks 等记录写入 --out-dir（默认 data/real_sessions_corpus），不修改任何源库或会话文件。",
    "脱敏是强制的：REDACT_PATTERNS 对每条抽取字符串统一执行，覆盖 password/密码/api_key/token/bearer/cookie、sk-、ghp_、AIza、私钥块、内网 10.x 与 192.168.x 地址以及 sshpass -p 等模式；clean_and_redact 还会剥离代码块与内部 XML 包裹并按 max_chars 截断。",
    "额外敏感字面量不写进源码，而是从环境变量 REDACT_EXTRA_SECRETS（逗号分隔）读取：同一份列表既用于在 REDACT_PATTERNS 追加脱敏规则，也用于写盘后的残漏检查；维护真实凭据黑名单时只改该环境变量，不要在源码回填硬编码密码字面量。",
    "训练/冻结集按整会话/整任务确定性切分：is_holdout_group(group_id) 取 md5(group_id) 前 8 位十六进制对 100 取模、小于 15 判为 holdout，保证同一 group 的轮次不会同时落入 train 与 holdout（整组隔离）。",
    "抽取完成后对四个输出 jsonl 做残漏检查：命中 REDACT_EXTRA_SECRETS、内网 10.x、sk- 前缀或 RSA 私钥块则计入 residual_secret_leak_files，统计写入 extract_stats.json。"
  ];
  static summary = "真实会话语料抽取脚本：只读打开 QuickAgent SQLite 与 Antigravity transcript，对每条字符串强制正则脱敏，额外敏感字面量由环境变量 REDACT_EXTRA_SECRETS 提供而非硬编码在源码，按 group_id 做整会话 15% 确定性 holdout 切分，并在写盘后做残漏检查。";
}