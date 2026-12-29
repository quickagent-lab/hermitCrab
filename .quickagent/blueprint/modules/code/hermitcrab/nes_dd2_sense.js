class NesDd2SenseOrgan {
  static kind = "module";
  static domain = "code";
  static tags = ["hermitcrab","nes","double_dragon_2","dd2_sequence","neuro_sense","affect","hsen","world_model_forecast","counterfactual","pure_pixel_vision","rust","python"];
  static anchors = ["scripts/dd2_sequence/sense.py","scripts/dd2_sequence/sense.rs","scripts/dd2_sequence/train_sense.py","scripts/dd2_sequence/sense_cache.py","scripts/dd2_sequence/audit_sense.py","scripts/dd2_sequence/test_sense.py","scripts/dd2_sequence/play.rs","docs/HERMITCRAB_DD2_SEQUENCE_TRAINING.md"];
  static rules = [
    "感受模块（HSEN0001，scripts/dd2_sequence/sense.py 的 Sense 与 sense.rs 的 Sense）与视觉大脑解耦：大脑参数全程 requires_grad_(False) 冻结，感受只通过 Act 目标态的有界偏移参与决策——offset = 0.055 × gate × project(4·h 拼 30D memory)，gate = clamp(2×(memory[29] − 0.40), 0, 1)，即只在持续画面重复时生效、离开重复后偏移自然归零；不直接改按键、不硬编码逃生方向、不读游戏内存。",
    "30D 感受记忆的构成与因果性：每步用上一步动作 one-hot(16) 拼预测头输出(12) 的 28 维做 0.125 速率的 EMA，并整体前移一步（当前步只能看到 j−1 的历史，当前动作与未来观测不能进入今天的状态），再拼重复感知的两路 EMA（速率 0.25 与 0.0625，落在索引 28/29）；project 为 Linear(94→64)+Tanh+Linear(64→64)+Tanh 且末层零初始化，因此初始感受偏移为零。",
    "预测头 forecast 为 Linear(80→48)+Tanh+Linear(48→12)+Sigmoid，12 个输出 = 3 个时间尺度（HORIZONS 以帧计为 56/224/896，通过 trace 第 82 列驻留帧数累计成真实时间）× 3 个目标（得分收益 gain、受损 harm、持续重复 loop 占比）；训练目标有三段：反事实干预效应（forks.bin 三臂在 16/56/128 帧缩略图上相对「什么都不做」的绝对差，取 log1p(effect)/log(256)）、以及 trace 目标在多时间尺度窗口内的事件计数（按 HUD 可见与掉命处截断，不完整窗口加 mask 屏蔽，前 32 步不计）。",
    "感受训练（train_sense.py）的两段优化：先固定随机种子训练 forecast 14 轮（AdamW lr 0.003，loss = 事件风险 MSE + 干预效应 MSE，只用 event 目标 3 列与 forks 分支），再冻结 forecast 只训 project 6 轮（AdamW lr 0.002，loss = ranking + 0.45×anchor），anchor 是注入偏移前后的策略输出 MSE，ranking 用 0.22 间隔的带符号 margin 损失对 mv9(9) 与 sk7(7) 两头分别求和多时间尺度 values，避免把冲突的多尺度结果先求和成标量奖励；梯度裁剪 1.0。",
    "intent（意图价值）口径：gain×(1−harm) − max(harm, (1−gain)×relu(loop−0.5)×2)，即不给常数速度/新奇奖励，只在同一时间尺度内偏好安全成功，并仅在持续重复且无得分事件时惩罚；无事件但有持续重复时仍给出负值，因此事件真空段并非零梯度。",
    "训练数据只来自冻结大脑的前向缓存（sense_cache.py）：representation 用 data.features 得到 x 与 trace 后跑一次冻结大脑，取 x_think / act_goal / slots；q 链用 prior_memory 按 h[j−1] 递推 0.7/0.3 重建，recompute=True 时把循环贡献整体清空从零状态重跑并断言与原 think.f32 最大差 <1e-4；train 局额外缓存 aug 视图并共用同一份冻结历史。",
    "权重文件 sense.bin 为 HSEN0001 魔数 + 顺序 f32 参数（forecast 80×48/48→12、project 94×64/64→64，共约 14.7K 参数）；export 用独占写（存在即失败）并断言全有限，restore 按参数总数校验后 vector_to_parameters；Rust 侧 load 用固定形状读入并拒绝尾部多余权重与非有限值。",
    "推理期行为与验证口径：play.rs 在 mode=sense 时每步先 observe(thumbnail) 更新重复感知、再 forward 带 sense 读预测与投影、决策后 remember(x_think, mv, sk) 更新 28 维 EMA 并记录 30D 到 sense.f32；mode=zero_sense 完全不调用 observe/remember 以做消融，且必须与 base 的 trace.f32 逐字节一致。audit_sense.py 的 parity 检查 Python 与 Rust 的 30D 记忆最大误差 <1e-5、logits 差 <1e-4、argmax 动作零差异，并统计激活步数与清空整个感受槽 / 只清空预测记忆（mem[:,16:28]=0）时发生改变的决策数（teacher-forced 口径，只隔离槽位影响，不代表闭环轨迹）。",
    "留出评估口径（train_sense.evaluate）：held 局的样本按相邻帧对 blake2b 签名剔除在 train/valid 出现过的画面，fork 效应比较正确臂与交换两臂（swap）的 MSE，outcome 预测与把动作循环平移 37 步的零对照比较；测试脚本 test_sense.py 覆盖因果前缀（当前动作与未来帧不能影响今天的状态）、窗口截断与无效掩码、以及无得分重复必须被 intent 判负三项。"
  ];
  static summary = "《双截龙2》序列大脑第四轮落地的独立神经感官器官（HSEN0001）：30D 可积累可衰减的感受槽（动作 one-hot 16 + 预测头 12 的 EMA 前移，加重复感知双速率 EMA），冻结视觉大脑后在推理期以 0.055×gate 有界偏移注入 Act 目标态；预测头在 56/224/896 帧三时间尺度上预测得分收益 / 受损 / 持续重复，训练结合 forks.bin 的反事实干预效应与带符号 margin 多尺度 intent 排序，Python（sense.py / train_sense.py / sense_cache.py / audit_sense.py）与 Rust（sense.rs）双实现并对齐 parity。";
}