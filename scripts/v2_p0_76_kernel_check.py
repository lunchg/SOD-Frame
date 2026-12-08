# -*- coding: utf-8 -*-
"""
P0.76 G0c 独立验证核（脱离主模型，≈30 行，30 秒）

价值：过去六轮的根因都埋在 852 行的 sod_layer.py 里，靠「逐元素严格相等」这种事后诊断才找到。
这个核先过，则「结构对不对」在写主模型之前就是已知的。

判据（写死，不事后改）：
  rank(M) == min(T, ds)           结构正确（不是秩 1 退化）
  cos(V_hat[0], v[0]) > 0.99      能取回第 0 项（不是只剩末位）
  ‖S_last - v_lastxk_last‖/‖S_last‖ > 0.3   末尾状态不等于末 token 自写
"""
import torch

torch.manual_seed(0)
T, ds, a = 16, 64, 0.5

V = torch.randn(T, ds); V = V / V.norm(dim=1, keepdim=True)      # 内容
K = torch.randn(T, ds); K = K / K.norm(dim=1, keepdim=True)      # 键

# 因果衰减写入（正确方向）：S_t = Σ_{s<=t} a^(t-s) · v_s x k_s
S_last = sum(a ** (T - 1 - t) * torch.outer(V[t], K[t]) for t in range(T))

# Gram 闭式解（P0.27）：V^T = (M K^T) (K K^T)^-1
V_hat = (S_last @ K.T) @ torch.linalg.pinv(K @ K.T)   # [ds, T]：第 j 列就是第 j 项

rank = int(torch.linalg.matrix_rank(S_last))
cos0 = float(torch.nn.functional.cosine_similarity(V_hat[:, 0], V[0], dim=0))
gap = float((S_last - torch.outer(V[T - 1], K[T - 1])).norm() / S_last.norm())
sv = torch.linalg.svdvals(S_last); p = sv / sv.sum()
eff = float(torch.exp(-(p * p.log()).sum()))

print(f"rank(M)                 = {rank:>3d}   (要求 {min(T, ds)})      {'PASS' if rank == min(T, ds) else 'FAIL'}")
print(f"cos(V_hat[0], v[0])     = {cos0:.5f}  (要求 >0.99)     {'PASS' if cos0 > 0.99 else 'FAIL'}")
print(f"‖S_last-v_lastxk_last‖/‖S_last‖ = {gap:.4f}  (要求 >0.3)   {'PASS' if gap > 0.3 else 'FAIL'}")
print(f"eff_rank(M)             = {eff:.2f}  (名义容量，非可用 N)")

