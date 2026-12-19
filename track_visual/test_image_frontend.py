"""真实图像前端测试。合成图对给出精确位移标签，真实图对只查量级。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .camera_data import PROJECT
from .image_frontend import (ImageFeatureTracker, ImageFrame, detect_corners, extract_descriptors,
                             frame_from_image, gaussian_blur, load_image_frames, match_descriptors,
                             read_image_times)

IMAGES = PROJECT / "data" / "ntu_viral" / "eee_03" / "image_0"


def texture(shape, rng, *, sigma=0.8, amplitude=60.0):
    """高斯平滑的随机噪声，角点密度与真实图像接近、13 像素窗口内可区分。"""
    return amplitude * gaussian_blur(rng.normal(0.0, 1.0, shape), sigma) + 128.0


def make_image_frame(timestamp, pixels, source):
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    return ImageFrame(timestamp, pixels, np.zeros(len(pixels)), np.zeros((len(pixels), 1), np.float32),
                      np.asarray(source, dtype=np.intp))


class CornerDetectionTest(unittest.TestCase):
    def test_square_corners_are_detected(self):
        image = np.zeros((120, 160), dtype=np.float32)
        image[30:70, 40:90] = 200.0
        pixels, scores = detect_corners(image, max_features=8)
        self.assertGreaterEqual(len(pixels), 4)
        for corner in np.array([[40.0, 30.0], [89.0, 30.0], [40.0, 69.0], [89.0, 69.0]]):
            self.assertLess(float(np.linalg.norm(pixels - corner, axis=1).min()), 12.0)
        self.assertTrue(np.all(np.diff(scores) <= 0.0))

    def test_flat_image_has_no_corners(self):
        pixels, _ = detect_corners(np.full((80, 80), 100.0, dtype=np.float32))
        self.assertEqual(pixels.shape, (0, 2))

    def test_harris_and_shi_tomasi_agree_on_strong_corners(self):
        image = np.zeros((120, 160), dtype=np.float32)
        image[30:70, 40:90] = 200.0
        harris, _ = detect_corners(image, method="harris", max_features=8)
        shi, _ = detect_corners(image, method="shi-tomasi", max_features=8)
        self.assertGreaterEqual(len(harris), 4)
        self.assertGreaterEqual(len(shi), 4)


class DescriptorTest(unittest.TestCase):
    def test_brightness_invariance(self):
        rng = np.random.default_rng(7)
        image = texture((100, 120), rng)
        pixels = np.array([[40.0, 50.0], [70.0, 30.0]])
        dark = image * 0.4 - 30.0
        assert_allclose(extract_descriptors(image, pixels), extract_descriptors(dark, pixels), atol=1e-5)

    def test_descriptors_are_unit_vectors(self):
        rng = np.random.default_rng(9)
        image = texture((100, 120), rng)
        descriptors = extract_descriptors(image, np.array([[40.0, 50.0], [70.0, 30.0]]))
        assert_allclose(np.linalg.norm(descriptors, axis=1), [1.0, 1.0], atol=1e-6)

    def test_patch_is_centred_on_the_pixel(self):
        # 方形斑块的角点描述子应等于以该像素为中心切出的窗口。
        image = np.zeros((60, 60), dtype=np.float32)
        image[20:40, 15:35] = 180.0
        radius = 6
        pixel = np.array([[15.0, 20.0]])
        descriptor = extract_descriptors(image, pixel, radius=radius)[0]
        window = image[20 - radius:20 + radius + 1, 15 - radius:15 + radius + 1].reshape(-1).astype(np.float32)
        window -= window.mean()
        window /= np.linalg.norm(window)
        assert_allclose(descriptor, window, atol=1e-5)

    def test_empty_input(self):
        self.assertEqual(extract_descriptors(np.zeros((20, 20), np.float32), np.empty((0, 2))).shape,
                         (0, (2 * 6 + 1) ** 2))


class DescriptorMatchingTest(unittest.TestCase):
    def test_rejects_ambiguous_candidate(self):
        rng = np.random.default_rng(11)
        image = texture((80, 100), rng)
        previous_pixels = np.array([[50.0, 40.0]])
        previous = extract_descriptors(image, previous_pixels)
        current_pixels = np.array([[53.0, 40.0], [47.0, 40.0]])
        current = np.repeat(previous, 2, axis=0)
        self.assertEqual(match_descriptors(previous_pixels, previous, current_pixels, current).shape, (0, 2))
        # 只留一个候选时没有歧义，应当接受。
        pairs = match_descriptors(previous_pixels, previous, current_pixels[:1], current[:1])
        assert_array_equal(pairs, [[0, 0]])

    def test_rejects_candidate_outside_search_radius(self):
        rng = np.random.default_rng(13)
        image = texture((80, 120), rng)
        previous_pixels = np.array([[20.0, 20.0]])
        previous = extract_descriptors(image, previous_pixels)
        current_pixels = np.array([[100.0, 60.0]])
        current = extract_descriptors(image, current_pixels)
        self.assertEqual(match_descriptors(previous_pixels, previous, current_pixels, current,
                                           max_displacement=20.0).shape, (0, 2))

    def test_rejects_dissimilar_patch(self):
        rng = np.random.default_rng(15)
        previous = extract_descriptors(texture((80, 120), rng), np.array([[30.0, 30.0]]))
        current = extract_descriptors(texture((80, 120), rng), np.array([[33.0, 30.0]]))
        self.assertEqual(match_descriptors(np.array([[30.0, 30.0]]), previous,
                                           np.array([[33.0, 30.0]]), current).shape, (0, 2))

    def test_empty_inputs(self):
        empty = np.empty((0, 2), dtype=float)
        self.assertEqual(match_descriptors(empty, np.empty((0, 1)), np.empty((0, 2)), np.empty((0, 1))).shape,
                         (0, 2))
        self.assertEqual(match_descriptors(np.array([[1.0, 2.0]]), np.empty((1, 1)), empty,
                                           np.empty((0, 1))).shape, (0, 2))

    def test_reject_nonpositive_radius(self):
        with self.assertRaises(ValueError):
            match_descriptors(np.empty((0, 2)), np.empty((0, 1)), np.empty((0, 2)), np.empty((0, 1)),
                              max_displacement=0.0)


class TranslationRecoveryTest(unittest.TestCase):
    def test_known_integer_shift_is_recovered(self):
        rng = np.random.default_rng(5)
        full = texture((330, 400), rng)
        shift_x, shift_y = 7, 12
        first = full[0:240, 0:320]
        second = full[shift_y:shift_y + 240, shift_x:shift_x + 320]
        frame_first = frame_from_image(0.0, first, max_features=400)
        frame_second = frame_from_image(0.1, second, previous=frame_first, max_features=400)
        matched = np.flatnonzero(frame_second.source_index >= 0)
        self.assertGreater(len(matched), 40)
        previous_rows = frame_second.source_index[matched]
        offset = frame_first.pixels[previous_rows] - frame_second.pixels[matched]
        exact = np.all(np.abs(offset - [shift_x, shift_y]) <= 0.5, axis=1)
        precision = float(exact.mean())
        inside = ((frame_first.pixels[:, 0] >= shift_x + 8) & (frame_first.pixels[:, 1] >= shift_y + 8))
        correct_rows = previous_rows[exact]
        recall = len(np.intersect1d(correct_rows, np.flatnonzero(inside))) / max(1, int(inside.sum()))
        print(f"Translation recovery: matches={len(matched)}, precision={precision:.3f}, "
              f"recall={recall:.3f}, features={len(frame_first.pixels)}/{len(frame_second.pixels)}")
        self.assertGreater(precision, 0.9)
        self.assertGreater(recall, 0.5)

    def test_far_shift_is_beyond_the_search_radius(self):
        rng = np.random.default_rng(21)
        full = texture((200, 240), rng)
        first = full[0:150, 0:180]
        second = full[0:150, 100:280]
        frame_first = frame_from_image(0.0, first, max_features=300)
        frame_second = frame_from_image(0.1, second, previous=frame_first, max_displacement=40.0)
        # 真实位移超出搜索半径，只该剩下少量偶合相似。
        linked = int(np.count_nonzero(frame_second.source_index >= 0))
        self.assertLessEqual(linked, 0.05 * len(frame_first.pixels))


class ImageTrackerTest(unittest.TestCase):
    def test_ids_continue_and_lost_tracks(self):
        tracker = ImageFeatureTracker()
        first = tracker.update(make_image_frame(0.1, [[5.0, 5.0], [20.0, 20.0]], [-1, -1]))
        second = tracker.update(make_image_frame(0.2, [[80.0, 80.0], [6.0, 5.0]], [-1, 0]))
        assert_array_equal(second.matches, [[0, 1]])
        assert_array_equal(second.lost_ids, [first.track_ids[1]])
        self.assertEqual(second.track_ids[1], first.track_ids[0])
        self.assertEqual([item.event_index for item in tracker.tracks[0]], [0, 1])
        self.assertEqual(len(second.new_ids), 1)
        empty = tracker.update(make_image_frame(0.3, [], []))
        self.assertEqual(set(empty.lost_ids), set(second.track_ids))
        self.assertEqual(tracker.update(make_image_frame(0.4, [[7.0, 5.0]], [-1])).matches.shape, (0, 2))
        with self.assertRaises(ValueError):
            tracker.update(make_image_frame(0.4, [], []))


class ImageTimeFileTest(unittest.TestCase):
    def test_reads_times_and_rejects_bad_table(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "times.csv").write_text(
                "idx,t,filename\n0,1.0,000000.png\n1,2.0,000001.png\n", encoding="utf-8")
            paths, times = read_image_times(directory)
            assert_array_equal(times, [1.0, 2.0])
            self.assertEqual([path.name for path in paths], ["000000.png", "000001.png"])
            (directory / "times.csv").write_text("n,t,file\n0,1.0,a.png\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_image_times(directory)
            (directory / "times.csv").write_text("1,2.0,a.png\n0,1.0,b.png\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_image_times(directory)


@unittest.skipUnless((IMAGES / "times.csv").exists(), "需要本地 NTU VIRAL 图像（未入库）")
class RealImageTest(unittest.TestCase):
    def test_real_frames_give_plausible_tracks(self):
        frames = load_image_frames(IMAGES, start=200, stop=204)
        counts = [len(frame.pixels) for frame in frames]
        matches = [int(np.count_nonzero(frame.source_index >= 0)) for frame in frames[1:]]
        offsets = []
        for previous, frame in zip(frames[:-1], frames[1:], strict=True):
            linked = np.flatnonzero(frame.source_index >= 0)
            offsets.extend(np.linalg.norm(previous.pixels[frame.source_index[linked]] - frame.pixels[linked],
                                          axis=1).tolist())
        print(f"Real image frontend: features={counts}, matches={matches}, "
              f"median_offset_px={np.median(offsets):.1f}, max_offset_px={np.max(offsets):.1f}")
        self.assertTrue(all(count >= 100 for count in counts))
        self.assertTrue(all(count >= 50 for count in matches))
        self.assertLess(float(np.max(offsets)), 60.0)


if __name__ == "__main__":
    unittest.main()
