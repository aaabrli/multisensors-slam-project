"""平台验收：同种子可复现、真值对真值误差为 0、假算法能跑通评估。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from slam_platform import (
    append_experiment,
    backproject_pixel,
    evaluate,
    generate_sequence,
    load_associations,
    load_sequence,
    nees,
    project_pixel,
    propagate_unicycle,
    range_bearing,
    read_tum,
    save_sequence,
    score_associations,
    wrap_angle,
    write_tum,
)
from slam_platform.conventions import yaw_to_quat
from slam_platform.spec import LANDMARKS_XY, R_BC, WORLD_SIZE


def _events_of(seq, sensor):
    return [z.copy() for t, name, z in seq.events if name == sensor]


class PlatformTest(unittest.TestCase):
    def test_wrap_boundary(self):
        self.assertEqual(wrap_angle(np.pi), np.pi)
        self.assertEqual(wrap_angle(-np.pi), np.pi)
        self.assertEqual(wrap_angle(3.0 * np.pi), np.pi)
        self.assertAlmostEqual(wrap_angle(0.0), 0.0)

    def test_world_has_two_loops_and_twenty_landmarks(self):
        seq = generate_sequence(seed=0, noise=False)
        self.assertGreaterEqual(seq.gt_map.shape[0], 20)
        self.assertTrue(np.all(seq.gt_map[:, 0] >= 0.0))
        self.assertTrue(np.all(seq.gt_map[:, 0] <= WORLD_SIZE))
        self.assertTrue(np.all(seq.gt_poses[:, 0] >= 0.0))
        self.assertTrue(np.all(seq.gt_poses[:, 0] <= WORLD_SIZE))
        self.assertTrue(np.all(seq.gt_poses[:, 1] >= 0.0))
        self.assertTrue(np.all(seq.gt_poses[:, 1] <= WORLD_SIZE))
        dth = wrap_angle(np.diff(seq.gt_poses[:, 2]))
        self.assertAlmostEqual(float(np.sum(dth)), 4.0 * np.pi, places=6)
        np.testing.assert_allclose(seq.gt_poses[-1], seq.gt_poses[0], atol=1e-8)
        # 路标不压在轨迹上
        delta = seq.gt_poses[:, None, :2] - seq.gt_map[None, :, :]
        dist = np.hypot(delta[:, :, 0], delta[:, :, 1])
        self.assertGreater(float(dist.min()), 0.5)

    def test_same_seed_is_bitwise_identical_and_gt_ignores_seed(self):
        a = generate_sequence(seed=3, noise=True)
        b = generate_sequence(seed=3, noise=True)
        c = generate_sequence(seed=4, noise=True)
        self.assertEqual(len(a.events), len(b.events))
        for ea, eb in zip(a.events, b.events):
            self.assertEqual(ea[0], eb[0])
            self.assertEqual(ea[1], eb[1])
            np.testing.assert_array_equal(ea[2], eb[2])
        np.testing.assert_array_equal(a.gt_poses, b.gt_poses)
        np.testing.assert_array_equal(a.gt_poses, c.gt_poses)
        changed = False
        for ea, ec in zip(a.events, c.events):
            if ea[1] == ec[1] and ea[2].shape == ec[2].shape and not np.array_equal(ea[2], ec[2]):
                changed = True
                break
        self.assertTrue(changed)

    def test_sensor_streams_do_not_interfere(self):
        full = generate_sequence(seed=2, noise=True)
        part = generate_sequence(
            seed=2, noise=True, sensors=("wheel_odom", "lidar_rb", "imu")
        )
        for name in ("wheel_odom", "lidar_rb", "imu"):
            a = _events_of(full, name)
            b = _events_of(part, name)
            self.assertEqual(len(a), len(b))
            for za, zb in zip(a, b):
                np.testing.assert_array_equal(za, zb)
        self.assertEqual(_events_of(part, "cam_px"), [])

    def test_noise_free_wheel_reproduces_ground_truth(self):
        seq = generate_sequence(seed=0, noise=False)
        pose = seq.gt_poses[0].copy()
        gt_at = {round(float(t), 10): p.copy() for t, p in zip(seq.gt_times, seq.gt_poses)}
        for t, name, z in seq.events:
            if name != "wheel_odom":
                continue
            pose = propagate_unicycle(pose, z[0], z[1])
            np.testing.assert_allclose(pose, gt_at[round(t, 10)], atol=1e-8)

    def test_models(self):
        pose = np.array([0.0, 0.0, 0.0])
        r, b = range_bearing(pose, np.array([0.0, 5.0]))
        self.assertAlmostEqual(r, 5.0)
        self.assertAlmostEqual(b, np.pi / 2.0)
        ahead = project_pixel(pose, np.array([5.0, 0.0]), landmark_z=0.5)
        self.assertIsNotNone(ahead)
        self.assertAlmostEqual(ahead[0], 320.0, places=6)
        self.assertAlmostEqual(ahead[1], 240.0, places=6)
        turned = np.array([1.0, 2.0, 0.4])
        xy = np.array([6.0, 3.5])
        pix = project_pixel(turned, xy)
        self.assertIsNotNone(pix)
        back = backproject_pixel(turned, pix[0], pix[1])
        np.testing.assert_allclose(back, xy, atol=1e-8)
        self.assertIsNone(backproject_pixel(pose, 320.0, 240.0, landmark_z=0.5))
        self.assertAlmostEqual(float(np.linalg.det(R_BC)), 1.0, places=12)
        qx, qy, qz, qw = yaw_to_quat(0.3)
        self.assertGreaterEqual(qw, 0.0)
        self.assertEqual(qx, 0.0)

    def test_ground_truth_against_itself_and_dummy_odometry(self):
        seq = generate_sequence(seed=0, noise=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_sequence(seq, root)
            with np.load(root / "sequence.npz", allow_pickle=False) as blob:
                self.assertNotIn("landmark_id", blob.files)
            events, gt_poses, gt_map = load_sequence(root)
            self.assertEqual(len(events), len(seq.events))
            self.assertEqual(events[0][2].shape[0], seq.events[0][2].shape[0])
            np.testing.assert_allclose(gt_poses, seq.gt_poses)
            np.testing.assert_array_equal(gt_map, LANDMARKS_XY)
            # 删掉关联文件后，估计器入口仍然能读
            (root / "associations.npz").unlink()
            load_sequence(root)
            ate, rpe, map_error = evaluate(root / "gt.tum", root / "gt.tum", gt_map, gt_map)
            self.assertEqual(ate, 0.0)
            self.assertEqual(rpe, 0.0)
            self.assertEqual(map_error, 0.0)

            # 假算法：只积分轮速，不碰关联真值
            pose = gt_poses[0].copy()
            times = [0.0]
            poses = [pose.copy()]
            for t, name, z in events:
                if name != "wheel_odom":
                    continue
                pose = propagate_unicycle(pose, float(z[0]), float(z[1]))
                times.append(t)
                poses.append(pose.copy())
            write_tum(root / "est.tum", times, poses)
            ate2, rpe2, _ = evaluate(root / "est.tum", root / "gt.tum")
            self.assertLess(ate2, 1e-6)
            self.assertLess(rpe2, 1e-6)
            times_r, poses_r = read_tum(root / "gt.tum")
            self.assertEqual(poses_r.shape[1], 3)
            self.assertAlmostEqual(float(times_r[0]), 0.0)

    def test_associations_and_nees_and_log(self):
        seq = generate_sequence(seed=1, noise=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_sequence(seq, root)
            ids = load_associations(root)
            self.assertEqual(ids.shape[0], len(seq.events))
            precision, recall = score_associations(ids, root)
            self.assertAlmostEqual(precision, 1.0)
            self.assertAlmostEqual(recall, 1.0)
            lidar_ids = [
                ids[i] for i, (_t, name, _z) in enumerate(seq.events) if name == "lidar_rb"
            ]
            self.assertTrue(any(i == -1 for i in lidar_ids))
            self.assertTrue(any(i >= 0 for i in lidar_ids))
            append_experiment(
                root / "experiments.csv",
                name="self",
                seed=1,
                ate=0.0,
                rpe=0.0,
                elapsed_s=0.01,
                dataset="rounded_rect_2loops",
                when="2026-11-23",
            )
            text = (root / "experiments.csv").read_text(encoding="utf-8-sig")
            self.assertIn("ATE_m", text)
            self.assertIn("self", text)
        err = nees(np.array([1.0, 2.0, np.pi]), np.eye(3), np.array([0.0, 2.0, -np.pi]))
        self.assertAlmostEqual(err, 1.0)

    def test_imu_longitudinal_specific_force_follows_speed_change(self):
        from slam_platform.sensors import _sample_imu
        from slam_platform.spec import DT, IMU
        from slam_platform.world import GroundTruth

        seq = generate_sequence(seed=0, noise=False)
        imu = _events_of(seq, "imu")
        self.assertTrue(imu)
        self.assertTrue(all(abs(float(z[3])) < 1e-12 for z in imu))

        n = 50
        times = np.arange(n + 1, dtype=float) * DT
        speed = np.linspace(0.0, 2.0, n + 1)
        gt = GroundTruth(
            times=times,
            poses=np.zeros((n + 1, 3)),
            theta_raw=np.zeros(n + 1),
            v_step=speed,
            w_step=np.zeros(n + 1),
        )
        samples = _sample_imu(gt, n, seed=0, noise=False, ordinal0=0)
        self.assertAlmostEqual(float(samples[0].z[3]), 0.0)
        for sample, k in zip(samples[1:], range(2, n + 1)):
            expected = (speed[k] - speed[k - 1]) / DT
            self.assertAlmostEqual(float(sample.z[3]), expected, places=9)
            self.assertAlmostEqual(float(sample.z[5]), IMU.g)

    def test_events_are_time_sorted_and_shapes(self):
        seq = generate_sequence(seed=0, noise=True)
        times = [t for t, _, _ in seq.events]
        self.assertEqual(times, sorted(times))
        shapes = {"imu": 6, "wheel_odom": 2, "lidar_rb": 2, "cam_px": 2}
        counts = {name: 0 for name in shapes}
        for _t, name, z in seq.events:
            self.assertEqual(z.shape, (shapes[name],))
            counts[name] += 1
        for name, n in counts.items():
            self.assertGreater(n, 0, name)


if __name__ == "__main__":
    unittest.main()
