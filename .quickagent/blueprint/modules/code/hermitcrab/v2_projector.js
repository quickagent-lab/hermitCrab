class ProjectorLogic {
  static kind = "module";
  static tags = ["rust", "v2", "projector", "cayley_gram", "soft_projection", "gram_matrix", "differentiable_parameterization", "eigenvalue_bound", "analytic_gradient"];
  static anchors = ["hermitcrab_rs/src/v2/projector_logic.rs"];
  static rules = ["定位投影参数化查 hermitcrab_rs/src/v2/projector_logic.rs 的 build_projector 与 projector_bwd。","概念集合的投影矩阵不直接训练矩阵本身，而由无约束矩阵 B 经 Cayley–Gram 软投影生成：Π(B) = I − (I + B Bᵀ)⁻¹；该名称是工程与文档叫法，数学上它与阻尼（Tikhonov）型投影核同构。","这套构造的性质由结构保证：BBᵀ 天然对称且特征值非负；加单位阵 I 后严格正定、必然可逆；被 I 相减后得到对称投影，特征值 μ_i = λ_i/(1+λ_i) 落在 [0,1)，因此不需要手工约束特征值，也不必每步做 SVD 硬裁。","因为映射把无界特征值平滑压进 [0,1)，B 的分量可以自由增大而不越界：激活维度只无限逼近 1，未激活维度特征值严格为 0，概念覆盖范围（迹 tr(Π)）随 B 增大自发增长，取反由 I − Π 直接得到。","反向传播使用解析梯度：projector_bwd 直接给出形如 2 K sym(G_Π) K B 的 B 梯度（K 为 (I + B Bᵀ)⁻¹ 项），不依赖自动微分或奇异值分解，可在纯 CPU 上训练。"];
  static summary = "Cayley–Gram 软投影参数化：用无约束矩阵 B 经 Π(B) = I − (I + B Bᵀ)⁻¹ 生成对称、特征值落在 [0,1) 且必然可逆的投影矩阵，配合 projector_bwd 解析梯度，免去特征值硬裁剪与每步 SVD。";
}
