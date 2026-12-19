"""track_lidar/ntuviral：E7（NTU VIRAL 公开数据）用的三维代码。

模块划分：
- dataset.py   读 data/ntu_viral/<序列>（FRD→FLU 换算、真值、杆臂）
- se3.py       四元数 / 指数映射 / TUM 读写 / 刚体对齐
- icp.py       体素平面地图 + 点面 ICP
- run_lio.py   实验入口（跑里程计、评估、写 tum/npz/json/csv）
- make_figures.py 出轨迹、地图、误差三张图

真实数据目录不进 Git（见 .gitignore 与 data/ntu_viral/README.md），
所以本包的单元测试只用合成场景；真实数据上的独立复核见 tools/verify/check_a_ntuviral.py。
"""

__all__ = ["dataset", "icp", "run_lio", "se3"]
