# B 方向 · 运行说明

从仓库根目录执行。使用现有 Python 3.11 虚拟环境与根目录 `requirements.txt` 中的依赖。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m track_visual.run_slam
```

默认读取 `data/loop_seed0`，输出 `track_visual/est.tum`。用 `--data data/loop_seed0_ideal` 切换到无噪声对照；`--out <路径>` 指定不同的输出位置。加 `--no-loop` 运行仅局部 BA；加 `--no-ba` 运行视觉里程计基线。

## 复现实验与测试

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m unittest discover -s track_visual -t . -v
.\.venv\Scripts\python.exe -B -m track_visual.run_experiments --out "$env:TEMP/b_visual_results" --figures "$env:TEMP/b_visual_results/figures"
```

实验脚本运行两套序列的三种变体，通过平台接口评分，追加 CSV，写出有噪声序列完整轨迹和两张报告图。用 `python -m track_visual.evaluate_frontend --gate-px 45 --out <目录>` 单独复跑事后关联评分。

## C 方向可复用接口

- `CameraModel.from_meta(meta)` 读取相机标定，`pixel_to_camera_ray(uv, unit=True)` 输出相机系单位向量，`pixel_covariance()` 提供名义像素协方差。C 可将单位向量与标定外参配合自己的三维状态使用。B 的世界系便利函数采用平面机体姿态。
- `least_squares(linearize, x0, method="lm", split=None)` 输入已白化的一维残差与对应二维雅可比，返回状态和 `SolveReport`。支持 `method="gn"`，可用 `retract(x, dx)` 自定义更新。若按位姿、路标排列状态，可传入 `split` 消去路标块。
- `BatchEstimator` 提供平面 `cam_px` 和 `between` 因子示例。包含 `add_pose`、`add_factor`、`solve` 与 `chi2`。关键帧按时间加入，点按 ID 打包。

详见 [B 方向报告](../report/ch6_b_visual.md)、[开发验收](ACCEPTANCE.md) 和 [进度](PROGRESS.md)。
