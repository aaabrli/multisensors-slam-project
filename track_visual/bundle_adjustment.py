"""关键帧局部 BA。固定首帧以消除 SE(2) 规范自由度，地图点高度由标定给出。"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .camera_data import wrap_angle
from .lsq import SolveReport, least_squares
from .planar_geometry import compose, initialize_point, relative, rotation


def ba_block_bounds(n_kf, n_pt, dim_pose=3):
    mid = n_kf * dim_pose
    return {"pose": (0, mid), "point": (mid, mid + 2 * n_pt)}


def between_factor(a, b, z):
    """平面相对位姿残差及两个节点的雅可比，航向差采用最短弧。"""
    prediction = relative(a, b)
    residual = prediction - z
    residual[2] = wrap_angle(residual[2])
    J_b = np.eye(3)
    J_b[:2, :2] = rotation(a[2]).T
    J_a = -J_b.copy()
    J_a[:2, 2] = [prediction[1], -prediction[0]]
    return residual, J_a, J_b


@dataclass
class Factor:
    kind: str
    nodes: tuple
    z: np.ndarray
    whiten: np.ndarray


class BatchEstimator:
    """支持 cam_px、cam_depth 和 between 的小规模批量接口，可选稠密或 Schur 求解。"""

    def __init__(self, camera):
        self.camera = camera
        self.poses = []
        self.timestamps = []
        self.points = {}
        self.factors = []

    def add_pose(self, t, pose):
        if self.timestamps and t <= self.timestamps[-1]:
            raise ValueError("关键帧须按时间递增加入")
        self.timestamps.append(t)
        self.poses.append(np.array(pose, dtype=float, copy=True))
        return len(self.poses) - 1

    def add_point(self, track_id, xy):
        self.points[track_id] = np.array(xy, dtype=float, copy=True)

    def add_factor(self, kind, nodes, z, R, **kwargs):
        if kind not in ("cam_px", "cam_depth", "between"):
            raise ValueError(f"不支持的因子 {kind}")
        L = np.linalg.cholesky(R)
        self.factors.append(Factor(kind, tuple(nodes), np.array(z, dtype=float, copy=True),
                                   np.linalg.solve(L, np.eye(len(L)))))

    def _block(self, factor, poses, points):
        a, b = factor.nodes
        if factor.kind == "between":
            residual, J_a, J_b = between_factor(poses[a], poses[b], factor.z)
        else:
            world = np.r_[points[b], self.camera.landmark_z]
            if factor.kind == "cam_depth":
                residual = np.array([self.camera.depth_residual(poses[a], world, factor.z[0])])
                J_a, J_full = self.camera.depth_jacobian(poses[a], world)
            else:
                residual = self.camera.residual(poses[a], world, factor.z)
                J_a, J_full = self.camera.jacobian(poses[a], world)
            J_b = J_full[:, :2]
        return factor.whiten @ residual, factor.whiten @ J_a, factor.whiten @ J_b

    @property
    def chi2(self):
        return sum(float(r @ r) for r, *_ in
                   (self._block(factor, self.poses, self.points) for factor in self.factors))

    def solve(self, iters=10, solver="schur"):
        if solver not in ("schur", "dense"):
            raise ValueError("BA 线性求解须为 schur 或 dense")
        started = perf_counter()
        before = self.chi2
        pose_dim = (len(self.poses) - 1) * 3
        point_ids = sorted(self.points)
        point_cols = {k: pose_dim + 2 * i for i, k in enumerate(point_ids)}
        initial = np.asarray([*np.ravel(self.poses[1:]), *(x for k in point_ids for x in self.points[k])])
        rows = sum(len(f.z) for f in self.factors)

        def unpack(x):
            return [self.poses[0], *x[:pose_dim].reshape(-1, 3)], {
                k: x[j:j + 2] for k, j in point_cols.items()
            }

        def linearize(x):
            poses, points = unpack(x)
            r, J = np.empty(rows), np.zeros((rows, len(x)))
            first = 0
            for factor in self.factors:
                a, b = factor.nodes
                rows_here = slice(first, first + len(factor.z))
                first = rows_here.stop
                try:
                    residual, A, B = self._block(factor, poses, points)
                except ValueError:
                    # 更新落到相机后方时拒绝试步，保持当前解。
                    return np.full(rows, np.inf), J
                if a:
                    J[rows_here, 3 * (a - 1):3 * a] = A
                if factor.kind in ("cam_px", "cam_depth"):
                    col = point_cols[b]
                    J[rows_here, col:col + 2] = B
                elif b:
                    J[rows_here, 3 * (b - 1):3 * b] = B
                r[rows_here] = residual
            return r, J

        x, report = least_squares(linearize, initial, iters=iters,
                                  split=pose_dim if solver == "schur" else None)
        self.poses, self.points = unpack(x)
        for pose in self.poses[1:]:
            pose[2] = wrap_angle(pose[2])
        return SolveReport(report.iters, before, self.chi2, report.converged, perf_counter() - started,
                           report.lambda_used)


def keyframe_indices(times, rate_hz, step_s=0.5):
    stride = max(1, round(step_s * rate_hz))
    return np.unique(np.r_[np.arange(0, len(times), stride), len(times) - 1])


def correct_frames(poses, indices, key_poses):
    """把关键帧修正穿插到原始帧，保留基线在子区间内的短时运动。"""
    corrected = poses.copy()
    for i, (left, right) in enumerate(zip(indices[:-1], indices[1:], strict=True)):
        for row in range(left, right):
            alpha = (row - left) / (right - left)
            a = compose(key_poses[i], relative(poses[left], poses[row]))
            b = compose(key_poses[i + 1], relative(poses[right], poses[row]))
            corrected[row] = (1 - alpha) * a + alpha * b
            corrected[row, 2] = wrap_angle(a[2] + alpha * wrap_angle(b[2] - a[2]))
    corrected[-1] = key_poses[-1]
    return corrected


def local_bundle_adjustment(camera, odometry, *, window=15, advance=6, step_s=0.5):
    """依次优化局部关键帧窗，保留共视轨迹。超出窗口的帧不会影响此前前端匹配。"""
    indices = keyframe_indices(odometry.times, camera.rate_hz, step_s)
    raw = odometry.poses[indices]
    key_poses = raw.copy()
    kf_for_time = {odometry.times[index]: kf for kf, index in enumerate(indices)}
    by_track = {tid: [(kf_for_time[o.timestamp], o.pixel, o.depth) for o in observations
                      if o.timestamp in kf_for_time] for tid, observations in odometry.tracks.items()}
    end_previous = 0
    reports = []
    R_pixel = np.eye(2) * max(camera.sigma_px, 0.5)**2
    for begin in range(0, len(indices) - 1, advance):
        end = min(begin + window, len(indices))
        # 将新关键帧从上一窗口末帧的修正位姿延伸。
        for kf in range(end_previous + 1, end):
            key_poses[kf] = compose(key_poses[end_previous], relative(raw[end_previous], raw[kf]))
        problem = BatchEstimator(camera)
        for kf in range(begin, end):
            problem.add_pose(odometry.times[indices[kf]], key_poses[kf])
            if kf > begin:
                z = relative(raw[kf - 1], raw[kf])
                R = np.diag([0.24, 0.065, 0.06])**2
                problem.add_factor("between", (kf - begin - 1, kf - begin), z, R)
        for tid, records in by_track.items():
            inside = [(kf, uv, depth) for kf, uv, depth in records if begin <= kf < end]
            if len(inside) < 2:
                continue
            point, _ = initialize_point(camera, [(key_poses[kf], uv, depth) for kf, uv, depth in inside])
            if point is None:
                continue
            # 从局部地图初值剔除明显错误关联，避免错误像素拉动整窗。
            accepted = []
            for kf, uv, depth in inside:
                projected = camera.project(key_poses[kf], point, require_visible=False)
                if projected is not None and np.linalg.norm(uv - projected[:2]) <= max(6, 6 * camera.sigma_px):
                    accepted.append((kf, uv, depth))
            if len(accepted) >= 2:
                problem.add_point(tid, point[:2])
                for kf, uv, depth in accepted:
                    problem.add_factor("cam_px", (kf - begin, tid), uv, R_pixel)
                    variance = camera.depth_variance(depth) if depth is not None else None
                    if variance is not None:
                        problem.add_factor("cam_depth", (kf - begin, tid), np.array([depth]),
                                           np.array([[variance]]))

        report = problem.solve(iters=7)
        reports.append(report)
        key_poses[begin:end] = problem.poses
        end_previous = end - 1
        if end == len(indices):
            break
    return correct_frames(odometry.poses, indices, key_poses), reports
