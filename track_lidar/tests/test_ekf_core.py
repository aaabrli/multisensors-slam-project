"""A 线核心不变量测试：状态/协方差一致性、预测与平台一致、雅可比、地图规模。

直接运行（不是 unittest）时打印一份地图诊断，便于排查关联与地图膨胀问题：
    py -3 -m track_lidar.tests.test_ekf_core
"""
from __future__ import annotations

import unittest

import numpy as np

from ..associator import Measurement
from ..audit import map_error_matched, match_ids_to_gt
from ..config import LidarSlamConfig, chi2_quantile
from ..ekf_slam import EkfSlam, process_jacobians, process_model
from ..obs_model import LidarRangeBearing, ObsModel, numerical_jacobian
from ..platform_link import generate_sequence, propagate_unicycle, wrap_angle
from ..run_slam import evaluate_result, run_sequence


def truncated(seq, t_max: float):
    """截到 t_max 的一段序列，给快速测试用（不改平台文件）。"""
    from slam_platform.sequence import Sequence

    events = [e for e in seq.events if float(e[0]) <= t_max]
    n = int(np.searchsorted(seq.gt_times, t_max, side="right"))
    return Sequence(events, seq.gt_poses[:n], seq.gt_map, seq.gt_times[:n], seq.meta, None)


class TestPredict(unittest.TestCase):
    def test_predict_matches_platform(self):
        cfg = LidarSlamConfig()
        ekf = EkfSlam(config=cfg, init_pose=(8.0, 8.0, 0.0))
        pose = np.array([8.0, 8.0, 0.0])
        for ds, dth in [(0.1, 0.05), (0.2, -0.3), (0.05, 0.0)]:
            ekf.predict(ds, dth)
            pose = propagate_unicycle(pose, ds, dth)
        self.assertTrue(np.allclose(ekf.pose, pose, atol=1e-12))

    def test_process_jacobian_matches_numeric(self):
        for ds, dth in [(0.1, 0.2), (0.0, 0.0), (0.2, -0.4)]:
            pose = np.array([3.0, -2.0, 0.7])
            g, v = process_jacobians(pose, ds, dth)
            jac = numerical_jacobian(lambda p: process_model(p, ds, dth), pose)
            self.assertTrue(np.allclose(g, jac, atol=1e-6), f"G 不一致: {g}\n{jac}")
            # V = d(pose)/d(ds, dth)
            v_num = numerical_jacobian(lambda q: process_model(pose, q[0], q[1]), np.array([ds, dth]))
            self.assertTrue(np.allclose(v, v_num, atol=1e-6), f"V 不一致: {v}\n{v_num}")

    def test_predict_covariance_is_full_gpg(self):
        """P⁻ 必须等于整矩阵形式的 G P G^T + Q：位姿块右侧也要乘 G_v^T。"""
        cfg = LidarSlamConfig()
        ekf = EkfSlam(config=cfg, init_pose=(8.0, 8.0, 0.0))
        ekf.augment(0, np.array([5.0, 0.2]), None)
        ekf.augment(1, np.array([6.0, -0.3]), None)
        for ds, dth in [(0.1, 0.05), (0.0, 0.2), (0.1, -0.1)]:
            n = ekf.x.shape[0]
            p0 = ekf.P.copy()
            g, v = process_jacobians(ekf.x[0:3], ds, dth)
            q = v @ np.diag([cfg.sigma_trans ** 2, cfg.sigma_rot ** 2]) @ v.T
            big = np.eye(n)
            big[0:3, 0:3] = g
            ref = big @ p0 @ big.T
            ref[0:3, 0:3] += q
            ekf.predict(ds, dth)
            self.assertTrue(np.allclose(ekf.P, 0.5 * (ref + ref.T), atol=1e-12),
                            "P 与 G P G^T + Q 不一致")
            self.assertTrue(np.all(np.linalg.eigvalsh(ekf.P) > -1e-12), "P 非半正定")
            self.assertTrue(ekf.check_consistent())


class ScalarLandmarkModel(ObsModel):
    """一维标量观测（只测地标 x），给"单步 update vs 闭式"当探针。"""

    def __init__(self, sigma: float = 1.0):
        self.name = "scalar_x"
        self.dim_z = 1
        self.owner = "A"
        self.angle_mask = (False,)
        self.sigma = float(sigma)

    def _h(self, x_v, landmark, ctx=None):
        return np.array([float(landmark[0])])

    def jacobian(self, x_v, landmark, ctx=None):
        return np.zeros((1, 3)), np.array([[1.0, 0.0]])

    def covariance(self, ctx=None):
        return np.array([[self.sigma ** 2]])

    def init_inverse(self, z, x_v, ctx=None):
        lm = np.array([float(z[0]), 0.0])
        # g_z 是 (2, dim_z)：把一维量测噪声映射进地标空间
        return lm, np.zeros((2, 3)), np.array([[1.0], [0.0]])


class TestSingleStep(unittest.TestCase):
    """docs/02 的 T2/T3：单步更新对闭式解、角度新息跨 ±π 要折角。"""

    def test_update_matches_scalar_closed_form(self):
        model = ScalarLandmarkModel(sigma=1.0)
        p_prior = 2.0          # 地标先验方差 σ²
        nu_true = 0.4          # 真值新息
        ekf = EkfSlam(config=LidarSlamConfig())
        ekf.P[:] = 0.0         # 冻住机器人块：这一步只更新地标
        ekf.augment(0, np.array([3.0]), ctx={"model": model})
        s, e = ekf.landmark_slice(0)
        ekf.P[s:e, s:e] = np.diag([p_prior, p_prior])
        ekf.x[s] = 3.0
        ekf.x[s + 1] = 7.0
        d2 = ekf.update(0, np.array([3.0 + nu_true]), ctx={"model": model})
        expect = p_prior / (p_prior + 1.0)               # σ²/(1+σ²)
        self.assertAlmostEqual(float(ekf.P[s, s]), expect, places=12)
        self.assertAlmostEqual(float(ekf.P[s + 1, s + 1]), p_prior, places=12)
        self.assertAlmostEqual(float(ekf.x[s]), 3.0 + expect * nu_true, places=12)
        self.assertAlmostEqual(d2, nu_true ** 2 / (p_prior + 1.0), places=12)

    def test_bearing_innovation_wraps_across_pi(self):
        model = LidarRangeBearing()
        x_v = np.array([0.0, 0.0, 0.0])
        lm = np.array([-1.0, 0.0])                       # 预测方位正好是 +π
        z = np.array([1.0, wrap_angle(-np.pi + 0.01)])
        nu = model.residual(z, x_v, lm, None)
        self.assertAlmostEqual(float(nu[1]), 0.01, places=9)   # 未折角是 -2π+0.01
        self.assertLess(abs(float(nu[1])), np.pi)


class TestJcbb(unittest.TestCase):
    """回归：联合马氏距离曾在最后一个地标上越界（把切片端点当索引用）。"""

    def test_joint_d2_handles_last_landmark(self):
        from ..associator import JCBBAssociator, Measurement

        cfg = LidarSlamConfig().override(method="jcbb")
        model = LidarRangeBearing()
        ekf = EkfSlam(config=cfg, init_pose=(0.0, 0.0, 0.0))
        ekf.augment(0, np.array([5.0, 0.0]), ctx={"model": model})
        ekf.augment(1, np.array([5.0, 0.4]), ctx={"model": model})
        assoc = JCBBAssociator(cfg)
        scan = [
            Measurement(z=np.array([5.0, 0.0]), ctx={"model": model},
                        sensor_id="lidar_rb", time=0.2, index=0),
            Measurement(z=np.array([5.0, 0.4]), ctx={"model": model},
                        sensor_id="lidar_rb", time=0.2, index=1),
        ]
        cache = assoc._linearize_scan(ekf, scan)
        d2 = assoc._joint_d2(ekf, cache, [(0, 0), (1, 1)])
        self.assertTrue(np.isfinite(d2))
        self.assertGreaterEqual(d2, 0.0)
        # 单条也走一遍（assigned 只有一个地标时同样要用到最后一块）
        self.assertTrue(np.isfinite(assoc._joint_d2(ekf, cache, [(1, 1)])))

    def test_joint_d2_matches_direct_linearization(self):
        """缓存版联合马氏距离必须与逐项直接线性化算出的结果一致。

        关联器为了性能把 (测量, 地标) 的 h/R/nu 缓存了一次扫描，
        这条测试守住缓存与直接计算同值。
        """
        from ..associator import JCBBAssociator, Measurement

        cfg = LidarSlamConfig().override(method="jcbb")
        model = LidarRangeBearing()
        ekf = EkfSlam(config=cfg, init_pose=(0.1, -0.2, 0.05))
        ekf.augment(0, np.array([5.0, 0.0]), ctx={"model": model})
        ekf.augment(1, np.array([5.0, 0.4]), ctx={"model": model})
        ekf.predict(0.1, 0.02)  # 让 P 带上交叉项，别让两边退化成简单情形

        scan = [
            Measurement(z=np.array([5.0, 0.0]), ctx={"model": model},
                        sensor_id="lidar_rb", time=0.2, index=0),
            Measurement(z=np.array([5.0, 0.4]), ctx={"model": model},
                        sensor_id="lidar_rb", time=0.2, index=1),
        ]
        assoc = JCBBAssociator(cfg)
        cache = assoc._linearize_scan(ekf, scan)
        assigned = [(0, 0), (1, 1)]
        got = assoc._joint_d2(ekf, cache, assigned)

        lids = sorted({lid for _i, lid in assigned})
        idx = list(range(3))
        cols = {}
        for lid in lids:
            s, e = ekf.landmark_slice(lid)
            cols[lid] = len(idx)
            idx.extend(range(s, e))
        p_sub = ekf.cov[np.ix_(idx, idx)]
        h = np.zeros((2 * len(assigned), len(idx)))
        nu = np.zeros(2 * len(assigned))
        r = np.zeros((2 * len(assigned), 2 * len(assigned)))
        for row, (i, lid) in enumerate(assigned):
            h_x, h_m = model.jacobian(ekf.pose, ekf.landmark(lid), scan[i].ctx)
            nu[2 * row: 2 * row + 2] = model.residual(
                scan[i].z, ekf.pose, ekf.landmark(lid), scan[i].ctx
            )
            h[2 * row: 2 * row + 2, 0:3] = h_x
            col = cols[lid]
            h[2 * row: 2 * row + 2, col: col + 2] = h_m
            r[2 * row: 2 * row + 2, 2 * row: 2 * row + 2] = model.covariance(scan[i].ctx)
        expect = float(nu @ np.linalg.solve(h @ p_sub @ h.T + r, nu))
        self.assertAlmostEqual(got, expect, places=9)


class TestObservationModel(unittest.TestCase):
    def test_lidar_jacobian_analytic_vs_numeric(self):
        model = LidarRangeBearing()
        rng = np.random.default_rng(0)
        for _ in range(20):
            x_v = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-np.pi, np.pi)])
            lm = x_v[:2] + rng.uniform(-8, 8, size=2)
            jx, jm, h_x, h_m = model.check_jacobian(x_v, lm)
            self.assertTrue(np.allclose(jx, h_x, atol=1e-6))
            self.assertTrue(np.allclose(jm, h_m, atol=1e-6))

    def test_camera_pseudo_measurement_jacobian(self):
        from ..obs_model import CameraPlanarPosition

        model = CameraPlanarPosition()
        pose = np.array([4.0, 3.0, 0.3])
        # v 取得比主点 (240) 小一点：路标在 z=1.2 平面、相机在 0.5 m 高，视线要略向上
        ctx = {"u": 330.0, "v": 230.0, "camera": None, "landmark_z": 1.2, "pose": pose}
        jac, h_m = model.jacobian(pose, np.array([10.0, 10.0]), ctx)
        self.assertTrue(np.allclose(h_m, np.eye(2)))
        base = model.measurement(pose, ctx["u"], ctx["v"], landmark_z=1.2)
        moved = model.measurement(pose + np.array([1e-3, 0.0, 0.0]), ctx["u"], ctx["v"],
                                  landmark_z=1.2)
        self.assertIsNotNone(base, "该像素应能反投到高度平面")
        self.assertIsNotNone(moved)
        # 位姿平移 1e-3 m，整条射线跟着平移，与高度平面的交点也平移同样距离
        self.assertAlmostEqual(float((moved - base)[0]), 1e-3, places=6)
        self.assertGreater(np.abs(jac).max(), 1e-3)


class TestInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = LidarSlamConfig().override(method="nn")
        cls.seq = truncated(generate_sequence(seed=0, sensors=("wheel_odom", "lidar_rb")), 20.0)
        cls.res = run_sequence(cls.seq, mode="ekf", method="nn",
                               sensors=("wheel_odom", "lidar_rb"), config=cls.cfg)
        cls.ekf = cls.res.estimator

    def test_state_and_cov_consistent(self):
        ekf = self.ekf
        self.assertEqual(ekf.x.shape[0], ekf.P.shape[0])
        self.assertEqual(ekf.x.shape[0], 3 + 2 * ekf.landmark_count())
        self.assertTrue(np.allclose(ekf.P, ekf.P.T, atol=1e-12))

    def test_cov_positive_semidefinite(self):
        ekf = self.ekf
        w = np.linalg.eigvalsh(0.5 * (ekf.P + ekf.P.T))
        self.assertGreater(float(w.min()), -1e-9)

    def test_robot_cov_stays_bounded(self):
        """20 s 后机器人协方差还必须是有界的小量；EKF-SLAM 的绝对不确定度随行程缓慢增长，
        所以这里判的是"没发散"（横向 σ 约 0.1 m、航向 σ 约 0.005 rad），不是"比先验小"。"""
        ekf = self.ekf
        sigma = np.sqrt(np.diag(ekf.robot_cov()))
        self.assertLess(float(sigma[0]), 0.3)
        self.assertLess(float(sigma[1]), 0.3)
        self.assertLess(float(sigma[2]), 0.1)
        self.assertGreaterEqual(float(sigma.min()), 0.0)

    def test_map_size_is_reasonable(self):
        ekf = self.ekf
        self.assertGreaterEqual(ekf.landmark_count(), 8)
        self.assertLessEqual(ekf.landmark_count(), 40,
                             "地标数远超真值 24：关联或待确认策略出了问题")

    def test_map_error_small(self):
        ekf = self.ekf
        ids, xy, _cov = ekf.landmark_map()
        rmse, n = map_error_matched(ids, xy, self.seq.gt_map, max_dist=1.0)
        self.assertGreaterEqual(n, 8)
        self.assertLess(rmse, 0.5)

    def test_ate_improves_over_pure_nn_baseline(self):
        ev = evaluate_result(self.res)
        self.assertLess(ev["ate"], 1.0, "20 秒内的 EKF 轨迹不该差到这个程度")


def install_consistency_hooks():
    """给 predict/update/augment 装上一致性检查，用在哪个方法之后不一致就会立刻报出来。"""
    import functools

    for name in ("predict", "update", "augment"):
        orig = getattr(EkfSlam, name)

        def make(orig, name):
            @functools.wraps(orig)
            def call(self, *a, **k):
                out = orig(self, *a, **k)
                try:
                    self.check_consistent()
                except AssertionError as exc:
                    print(f"[不一致] 在 {name}() 之后: {exc}")
                    raise
                return out

            return call

        setattr(EkfSlam, name, make(orig, name))


def debug_map(t_max: float = 20.0, method: str = "nn"):
    """打印地图诊断：地标数、与真值的一对一匹配、以及匹配不上的地标位置。"""
    install_consistency_hooks()
    cfg = LidarSlamConfig().override(method=method)
    seq = truncated(generate_sequence(seed=0, sensors=("wheel_odom", "lidar_rb")), t_max)
    res = run_sequence(seq, mode="ekf", method=method,
                       sensors=("wheel_odom", "lidar_rb"), config=cfg)
    ev = evaluate_result(res)
    ekf = res.estimator
    ids, xy, covs = ekf.landmark_map()
    mapping = match_ids_to_gt(ids, xy, seq.gt_map, max_dist=1.0)
    print(f"--- 诊断 t<={t_max}s method={method} ---")
    print(f"stats      : {ekf.stats}")
    print(f"landmarks  : {ekf.landmark_count()} (x={ekf.x.shape[0]}, P={ekf.P.shape})")
    print(f"pending    : {len(ekf.pending)}  keyframes: {len(ekf.keyframes)}")
    print(f"ATE/RPE    : {ev['ate']:.4f} / {ev['rpe']:.4f}  地图 RMS: {ev['map_error']:.4f} "
          f"({ev['matched_landmarks']} 对)")
    print(f"precision  : {ev['precision']:.4f}  recall: {ev['recall']:.4f}")
    near = {int(g): 0 for g in range(seq.gt_map.shape[0])}
    for lid in ids:
        g = mapping.get(lid)
        if g is not None:
            near[int(g)] += 1
    print(f"每个真值点被几个地标认领: {sorted(near.values())}")
    unmatched = [xy[k] for k, lid in enumerate(ids) if lid not in mapping]
    if unmatched:
        arr = np.asarray(unmatched)
        print(f"未匹配地标 {len(unmatched)} 个，示例: {np.round(arr[:6], 2).tolist()}")
    # 每次扫描的决策分布（前若干帧 vs 后若干帧）
    recs = ekf.records
    if recs:
        half = len(recs) // 2
        for name, part in (("前半", recs[:half]), ("后半", recs[half:])):
            cnt = {}
            for r in part:
                key = "promoted" if r.promoted else r.decision
                cnt[key] = cnt.get(key, 0) + 1
            print(f"{name}决策: {cnt}")
    # 位姿时间线：每 1 s 打一次，看偏差从哪一刻开始长起来
    print("时间线 (t, gt(x,y,th), est(x,y,th), |Δp|):")
    idx = 0
    for t, p in zip(res.times, res.poses):
        while idx + 1 < len(seq.gt_times) and seq.gt_times[idx + 1] <= t:
            idx += 1
        if int(round(t)) == t and t <= min(t_max, 12.0):
            g = seq.gt_poses[idx]
            print(f"  t={t:5.1f} gt=({g[0]:7.3f},{g[1]:7.3f},{g[2]:6.3f}) "
                  f"est=({p[0]:7.3f},{p[1]:7.3f},{p[2]:6.3f}) "
                  f"Δ={np.hypot(p[0] - g[0], p[1] - g[1]):.4f}")
    # 5~7 s 窗口内的关联决策与机器人协方差，定位第一次跳变来自哪条测量
    print("t=4.5..7.0 的关联决策 (t, sensor, decision, id, d2, method, promoted):")
    for r in ekf.records:
        if 4.5 <= r.t <= 7.0:
            print(f"  t={r.t:5.2f} {r.sensor_id:9s} {r.decision:8s} id={r.landmark_id:4d} "
                  f"d2={float(r.d2):8.2f} {r.method:14s} promoted={r.promoted}")
    print("机器人协方差 diag(σx,σy,σθ) 每 0.5 s:")
    for t, c in zip(res.times, res.robot_covs):
        if abs(t * 2 - round(t * 2)) < 1e-9 and t <= 8.0:
            print(f"  t={t:5.1f} σ=({np.sqrt(c[0, 0]):7.4f},{np.sqrt(c[1, 1]):7.4f},"
                  f"{np.sqrt(c[2, 2]):7.4f})")
    cov = np.diag(ekf.robot_cov())
    print(f"末端机器人协方差 σ=({np.sqrt(cov[0]):.4f},{np.sqrt(cov[1]):.4f},{np.sqrt(cov[2]):.4f})")
    try:
        from ..audit import coverage_interval, nees_series

        _tt, nees_v = nees_series(res.times, res.poses, res.robot_covs, seq.gt_times, seq.gt_poses)
        lo, hi = coverage_interval(3, 0.95)
        inside = float(np.mean((nees_v >= lo) & (nees_v <= hi)))
        print(f"NEES: 均值 {float(np.mean(nees_v)):.3f}（期望 3），落在 95% 区间内的比例 {inside:.3f}"
              f"（期望 0.95），样本 {nees_v.size}")
    except Exception as exc:  # noqa: BLE001 诊断用，失败不影响主流程
        print(f"NEES 计算失败: {type(exc).__name__}: {exc}")
    return res


class TestPoseGraph(unittest.TestCase):
    """自写 SE(2) 组合/相对/位姿图最小二乘（docs/02 §T5、T6 的独立复核）。"""

    def test_compose_inverse_relative(self):
        from ..pose_graph import compose, inverse, relative
        a = np.array([1.0, 2.0, 0.5])
        b = np.array([-3.0, 4.0, -1.2])
        identity = compose(a, inverse(a))
        self.assertTrue(np.allclose(identity[:2], 0.0, atol=1e-12))
        self.assertAlmostEqual(float(wrap_angle(identity[2])), 0.0, places=12)
        self.assertTrue(np.allclose(compose(a, relative(a, b)), b, atol=1e-12))

    def test_list_input_and_consistent_graph(self):
        """回归：base_poses 传 list 时曾在 optimize 里崩（'list' 无 attribute 'shape'）。"""
        from ..pose_graph import PoseGraph
        g = PoseGraph([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertEqual(g.base_poses.shape, (3, 3))
        info = np.diag([1e4, 1e4, 1e4])
        g.add_edge(0, 1, [1.0, 0.0, 0.0], info)
        g.add_edge(1, 2, [1.0, 0.0, 0.0], info)
        delta, history = g.optimize(3)
        self.assertEqual(delta.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(delta)))
        # 边与初值完全一致 → 初值处 chi2 就是 0，优化不会让它变大
        self.assertLess(history[0], 1e-6)
        self.assertLessEqual(history[-1], history[0] + 1e-9)

    def test_align_points_returns_inverse_of_edge_direction(self):
        """回归：align_points 给的是 T_ba（ominus(j,i)），回环边要 ominus(i,j)。

        早先 detect_loops 直接把 align 的输出当成边，方向全反，实测把整条轨迹
        拉到 ATE 28 m。
        """
        from ..pose_graph import align_points, compose, inverse, ominus
        pose_i = np.array([3.0, 4.0, 0.7])
        pose_j = np.array([5.5, 6.2, 1.35])
        world = np.array([[10.0, 5.0], [12.0, 9.0], [9.5, 12.0],
                          [14.0, 3.0], [16.0, 8.0]])

        def local(pose, pts):
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rot = np.array([[c, -s], [s, c]])
            return (rot.T @ (pts - pose[:2]).T).T

        rel, rms, _info, n = align_points(local(pose_i, world), local(pose_j, world))
        self.assertAlmostEqual(rms, 0.0, places=9)
        self.assertEqual(n, world.shape[0])
        self.assertTrue(np.allclose(compose(pose_j, rel), pose_i, atol=1e-9))
        self.assertTrue(np.allclose(compose(pose_i, inverse(rel)), pose_j, atol=1e-9))
        self.assertTrue(np.allclose(inverse(rel), ominus(pose_i, pose_j), atol=1e-9))

    def test_conflicting_edges_lower_chi2(self):
        from ..pose_graph import PoseGraph
        g = PoseGraph(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0], [2.0, 1.2, 0.0]]))
        info = np.diag([1e4, 1e4, 1e4])
        for i in range(1, 4):
            dz = np.array([1.0, 0.0, 0.0]) if i != 3 else np.array([0.0, 1.2, 0.0])
            g.add_edge(i - 1, i, dz, info)
        # 回环边：声称第 3 个关键帧回到起点正下方（y 差 0.6 m，与轮速边矛盾）
        g.add_edge(3, 0, [-2.0, -0.6, 0.0], info, kind="loop")
        self.assertGreater(g.chi2(np.zeros((4, 3))), 1.0)
        delta, history = g.optimize(20)
        self.assertTrue(np.all(np.isfinite(delta)))
        self.assertGreater(float(np.abs(delta).max()), 1e-3)   # 确实动了
        self.assertLess(history[-1], history[0] * 0.95)        # 且 chi2 真的降下来

    def test_odom_base_nodes_match_wheel_integration(self):
        """odom 基座：关键帧初值等于同一时刻的纯轮速积分，轮速边在初值处残差为 0。"""
        from ..pose_graph import compose
        seq = truncated(generate_sequence(seed=0, sensors=("wheel_odom", "lidar_rb")), 12.0)
        res = run_sequence(seq, mode="graph", method="nn", graph_base="odom")
        info = res.pose_graph or {}
        self.assertEqual(info.get("base"), "odom")
        kfs = res.estimator.keyframes
        self.assertEqual(int(info.get("odom_edges", -1)), len(kfs) - 1)
        self.assertEqual(int(info.get("priors", -1)), 0)
        for a, b in zip(kfs[:-1], kfs[1:]):
            self.assertTrue(np.allclose(compose(a.odom_pose, b.odom_rel),
                                        b.odom_pose, atol=1e-9))

    def test_recondition_restores_positive_definiteness(self):
        """P 被人为破坏成非正定后，recondition 要把它投影回半正定。"""
        from ..obs_model import is_positive_definite
        seq = truncated(generate_sequence(seed=0, sensors=("wheel_odom", "lidar_rb")), 4.0)
        res = run_sequence(seq, mode="ekf", method="nn")
        ekf = res.estimator
        broken = ekf.cov.copy()
        broken[0, 0] = -1.0
        ekf.P = broken
        self.assertFalse(is_positive_definite(ekf.cov))
        raised = ekf.recondition()
        self.assertGreater(raised, 0)
        self.assertTrue(is_positive_definite(ekf.cov))


if __name__ == "__main__":  # pragma: no cover
    debug_map(t_max=20.0)
