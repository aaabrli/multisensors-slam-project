"""临时：看融合线前若干帧的激光新息与马氏距离（收尾要删）。

在 run_fusion 的组内处理逻辑里加了打印，用来定位「更新几乎全被门限拒掉」的原因。
"""

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import load_associations, load_sequence  # noqa: E402
from slam_platform.conventions import wrap_angle  # noqa: E402
from slam_platform.spec import CAMERA  # noqa: E402

from track_fusion.ekf import FusionEkf  # noqa: E402
from track_fusion.models import range_bearing_model  # noqa: E402
from track_fusion.run_fusion import _noise, _point_from_range_bearing  # noqa: E402

data = PROJECT / "data" / "loop_seed0"
seq = load_sequence(data)
assoc = np.asarray(load_associations(data)).reshape(-1)
events = list(seq.events)
ids = sorted({int(value) for value in assoc if int(value) >= 0})
ekf = FusionEkf(seq.gt_poses[0], ids, landmark_z=float(seq.meta["landmark_z_m"]), camera=CAMERA,
                sigma_range=float(seq.meta["lidar"]["sigma_range_m"]),
                sigma_bearing=float(seq.meta["lidar"]["sigma_bearing_rad"]),
                sigma_pixel=float(seq.meta["camera"]["sigma_px"]),
                sigma_wheel_trans=float(seq.meta["wheel"]["sigma_trans_m"]),
                sigma_wheel_rot=float(seq.meta["wheel"]["sigma_rot_rad"]),
                imu_noise=_noise(seq), initial_speed=1.0)
wheel_dt = 1.0 / float(seq.meta["wheel"]["rate_hz"])
truth = np.asarray(seq.gt_poses, dtype=float)
gt_map = np.asarray(seq.gt_map, dtype=float)

printed = 0
initialized_count = 0
i = 0
n = len(events)
while i < n and printed < 30:
    t = float(events[i][0])
    j = i
    while j < n and float(events[j][0]) == t:
        j += 1
    for k in range(i, j):
        sensor = events[k][1]
        if sensor == "wheel_odom":
            z = np.asarray(events[k][2], dtype=float)
            ekf.predict_wheel(float(z[0]), float(z[1]), wheel_dt)
        elif sensor == "lidar_rb":
            landmark = int(assoc[k])
            if landmark < 0:
                continue
            z = np.asarray(events[k][2], dtype=float)
            if landmark not in ekf.initialized:
                ekf.initialize_landmark(landmark, _point_from_range_bearing(ekf.pose, z), sigma=0.5)
                initialized_count += 1
                continue
            predicted, jacobian = range_bearing_model(ekf.x, ekf.landmark_xy(landmark))
            residual = np.array([z[0] - predicted[0],
                                 wrap_angle(float(z[1]) - float(predicted[1]))])
            full = ekf._expand(jacobian, ekf._slot(landmark), 2)
            innovation = full @ ekf.P @ full.T + np.diag([ekf.sigma_range ** 2,
                                                          ekf.sigma_bearing ** 2])
            distance = float(residual @ np.linalg.solve(innovation, residual))
            pose_error = float(np.linalg.norm(ekf.pose[:2] - truth[int(round(t / 0.01)), :2]))
            truth_index = int(round(t / 0.01))
            landmark_error = (float(np.linalg.norm(ekf.landmark_xy(landmark) - gt_map[landmark]))
                              if landmark < gt_map.shape[0] else float("nan"))
            print(f"t={t:6.2f} 路标{landmark:3d} 新息 {residual[0]:8.3f} m {residual[1]:8.4f} rad | "
                  f"S {innovation[0, 0]:.4f} {innovation[1, 1]:.6f} | 距离 {distance:8.2f} | "
                  f"路标误差 {landmark_error:6.3f} m 位姿误差 {pose_error:6.3f} m | "
                  f"P 最小特征值 {float(np.linalg.eigvalsh(ekf.P).min()):.2e}")
            printed += 1
            ekf.update_range_bearing(landmark, z[:2])
    i = j
print(f"到这为止初始化了 {initialized_count} 个路标，接受 {ekf.updates_accepted}、"
      f"拒绝 {ekf.updates_rejected}")
