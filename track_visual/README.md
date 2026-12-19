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

## 真实图像前端

`image_frontend.py` 让 B 吃真实图像（默认的 `feature_tracker.py` 只吃仿真事件流的像素点列）。纯 NumPy，不用 OpenCV：Shi-Tomasi 角点（积分图窗口和）配 13×13 去均值描述子，再按互最近邻加比值检验配对。C 用 `track_vio.visual_frontend.visual_tracks_from_images` 复用同一套前端。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m track_visual.run_image_frontend --start 900 --stop 1100 --out image_frontend.json
```

在 NTU VIRAL `eee_03` 左相机（752×480、10 Hz）第 900–1100 帧上实测：每帧特征中位 382，相邻帧匹配中位 159（匹配率 0.50），光流中位 14.0 像素；同期真值位移中位 0.097 m，合 132 像素/米。单元测试见 `test_image_frontend.py`（17 项，含合成图已知位移的精确复原）。

限制：几何仍是平面模型（机体固定在 z = 0、路标落在一张水平面上，见 `camera_model.py` 与 `planar_geometry.py`）。真实图像只有在相机与地面平行、特征落在地面上时才符合这个模型；NTU VIRAL 的相机朝前，所以 `run_image_odometry` 能跑通，位姿没有几何意义。

## C 方向可复用接口

- `CameraModel.from_meta(meta)` 读取相机标定，`pixel_to_camera_ray(uv, unit=True)` 输出相机系单位向量，`pixel_covariance()` 提供名义像素协方差。C 可将单位向量与标定外参配合自己的三维状态使用。B 的世界系便利函数采用平面机体姿态。
- `least_squares(linearize, x0, method="lm", split=None)` 输入已白化的一维残差与对应二维雅可比，返回状态和 `SolveReport`。支持 `method="gn"`，可用 `retract(x, dx)` 自定义更新。若按位姿、路标排列状态，可传入 `split` 消去路标块。
- `BatchEstimator` 提供平面 `cam_px` 和 `between` 因子示例。包含 `add_pose`、`add_factor`、`solve` 与 `chi2`。关键帧按时间加入，点按 ID 打包。

详见 [B 方向报告](../report/ch6_b_visual.md)、[开发验收](ACCEPTANCE.md) 和 [进度](PROGRESS.md)。
