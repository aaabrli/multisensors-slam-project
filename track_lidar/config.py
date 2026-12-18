"""A 线的配置。门限、资源上限都在这里，不写死在函数里（docs/02 §5）。

每次实验把用到的配置写进 experiments.csv 的备注列，E2 扫描只换字段不改代码。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

# 卡方分位（docs/02 §5：门限必须来自配置）。2 自由度：
# 0.95 → 5.9915，0.99 → 9.2103，0.999 → 13.8155
CHI2_2DOF = {0.95: 5.99146, 0.99: 9.21034, 0.999: 13.81551}


def chi2_quantile(dof: int, level: float) -> float:
    """卡方分位（按分位表插值）。只用到 1、2、3 和批量假设的自由度。"""
    table = {
        1: {0.95: 3.84146, 0.99: 6.63490, 0.999: 10.82757},
        2: {0.95: 5.99146, 0.99: 9.21034, 0.999: 13.81551},
        3: {0.95: 7.81473, 0.99: 11.34487, 0.999: 16.26624},
    }
    if dof in table and level in table[dof]:
        return table[dof][level]
    # 自由度 > 3 时用 Wilson-Hilferty 近似，误差在 1e-3 量级，足够做门限。
    import math

    z = {0.95: 1.64485, 0.99: 2.32635, 0.999: 3.09023}[level]
    return float(dof * (1.0 - 2.0 / (9.0 * dof) + z * math.sqrt(2.0 / (9.0 * dof))) ** 3)


@dataclass(frozen=True)
class LidarSlamConfig:
    """EKF-SLAM 的全部可调参数。"""

    # ---- 运动噪声（平台 spec：每次轮速采样）----
    sigma_trans: float = 0.005  # 米 / 采样
    sigma_rot: float = 0.002    # 弧度 / 采样

    # ---- 激光观测噪声 ----
    sigma_range: float = 0.05   # 米
    sigma_bearing: float = 0.01  # 弧度
    lidar_min_range: float = 0.2
    lidar_max_range: float = 25.0

    # ---- 关联 ----
    method: str = "jcbb"            # 'nn' | 'jcbb'
    gate_level: float = 0.99        # 单条测量的卡方分位水平
    jcbb_gate_level: float = 0.99   # 联合兼容检验的水平
    jcbb_max_depth: int = 5         # 一次扫描里允许配对的最大测量数
    jcbb_branch_limit: int = 4000   # 搜索的节点上限，超限降级为 nn 并标记
    duplicate_gate_level: float = 0.999  # 新地标与已确认地标的重复检查

    # ---- 协方差数值卫生 ----
    # 状态协方差在长时间无噪声更新后会退化到近奇异，进而让 S 失去正定性、
    # 出现负的马氏距离（实测 t≈55.4 s 一帧把位姿踢飞 7.2 m）。这里定期把 P
    # 投影回半正定，并给特征值一个下界。
    recondition_period_s: float = 5.0
    cov_eigen_floor: float = 1e-12

    # ---- 初始不确定度（起点按平台约定视为已知，但留一点非零方差避免 NEES 退化）----
    init_sigma_xy: float = 0.02     # 米
    init_sigma_theta: float = 0.002  # 弧度

    # ---- 待确认地标（抑制杂波）----
    pending_confirm_count: int = 2   # 第几次观测才允许进状态
    pending_confirm_level: float = 0.99
    pending_timeout_s: float = 3.0
    pending_max: int = 200

    # ---- 关键帧与回环 ----
    keyframe_period_s: float = 0.5
    loop_min_gap_s: float = 10.0
    loop_min_shared: int = 4        # 任务书要求：至少 4 个分布充足的共视点
    loop_max_rms: float = 0.20      # 回环边配准残差上限（米）
    loop_min_spread: float = 0.40   # 共视点在最弱方向上的最小分布（米）
    loop_per_kf_max: int = 3        # 同一关键帧最多挂几条回环边
    loop_sigma_scale: float = 1.0   # 回环边点噪声相对 sigma_range 的放大倍数
    loop_prior_floor: float = 25e-6  # 关键帧节点先验协方差的下界 (5 mm)^2，保证 inv(Σ) 数值有界
    loop_chi2_level: float = 0.99
    loop_max_edges: int = 60
    loop_prune_gate: float = 11.34  # χ²(0.99, dof=3)：优化后残差超限的回环边剔除
    loop_prune_rounds: int = 2
    pose_graph_iters: int = 30
    pose_graph_damping: float = 1e-6

    # ---- 相机（E6 的 wheel+lidar+cam 组合）----
    camera_sigma_px: float = 1.0
    camera_min_depth_m: float = 0.5

    def to_note(self) -> str:
        """一行配置摘要，写进 experiments.csv 的备注列。"""
        items = [
            f"method={self.method}",
            f"gate={self.gate_level}",
            f"jcbb_depth={self.jcbb_max_depth}",
            f"jcbb_nodes={self.jcbb_branch_limit}",
            f"kf={self.keyframe_period_s}s",
            f"loop_gap={self.loop_min_gap_s}s",
            f"loop_shared={self.loop_min_shared}",
            f"sigma_w=({self.sigma_trans},{self.sigma_rot})",
            f"sigma_l=({self.sigma_range},{self.sigma_bearing})",
        ]
        return "; ".join(items)

    def override(self, **kwargs) -> "LidarSlamConfig":
        """按字段覆盖的拷贝，供 E2 扫描用。"""
        return replace(self, **kwargs)

    def as_dict(self) -> dict:
        return asdict(self)


# 默认配置的单例，方便交互式实验。
DEFAULT = LidarSlamConfig()
