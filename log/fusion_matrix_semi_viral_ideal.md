| 组合 | ATE seed0 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] | 接受/拒绝 | 最大误差 [m] | 路程比 |
|---|---|---|---|---|---|---|---|
| wheel | 0.0031 | 0.0031 | 0.0004 | nan | 0/0 | 0.0053 | 1.000 |
| wheel+lidar | 0.0004 | 0.0004 | 0.0004 | 0.0001 | 9583/0 | 0.0028 | 1.000 |
| wheel+camera | 0.0012 | 0.0012 | 0.0004 | 0.0010 | 5066/0 | 0.0033 | 1.000 |
| wheel+lidar+camera | 0.0004 | 0.0004 | 0.0004 | 0.0002 | 14664/0 | 0.0026 | 1.000 |
| imu+lidar | 0.0012 | 0.0012 | 0.0011 | 0.0001 | 9583/0 | 0.0060 | 1.000 |
| imu+camera | 0.0029 | 0.0029 | 0.0014 | 0.0014 | 5065/0 | 0.0121 | 1.000 |
| imu+lidar+camera | 0.0010 | 0.0010 | 0.0011 | 0.0002 | 14663/0 | 0.0052 | 1.000 |
| wheel+imu+lidar | 0.0025 | 0.0025 | 0.0025 | 0.0008 | 11090/0 | 0.0112 | 1.000 |
| wheel+imu+camera | 0.0070 | 0.0070 | 0.0038 | 0.0021 | 6573/0 | 0.0213 | 1.000 |
| wheel+imu+lidar+camera | 0.0021 | 0.0021 | 0.0022 | 0.0006 | 16170/0 | 0.0082 | 1.000 |

| 基准 | 加上 | ATE 减少量 [m]（正=有帮助） |
|---|---|---|
| wheel | lidar | +0.0027 |
| wheel | camera | +0.0019 |
| wheel+lidar | imu | -0.0021 |
| wheel+lidar | camera | +0.0000 |
| wheel+camera | imu | -0.0058 |
| wheel+camera | lidar | +0.0008 |
| wheel+lidar+camera | imu | -0.0017 |
| imu+lidar | wheel | -0.0013 |
| imu+lidar | camera | +0.0001 |
| imu+camera | wheel | -0.0041 |
| imu+camera | lidar | +0.0019 |
| imu+lidar+camera | wheel | -0.0010 |
| wheel+imu+lidar | camera | +0.0004 |
| wheel+imu+camera | lidar | +0.0049 |
