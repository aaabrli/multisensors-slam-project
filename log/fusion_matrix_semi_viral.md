| 组合 | ATE seed0 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] | 接受/拒绝 | 最大误差 [m] | 路程比 |
|---|---|---|---|---|---|---|---|
| wheel | 0.1776 | 0.1776 | 0.0158 | nan | 0/0 | 0.4338 | 1.004 |
| wheel+lidar | 0.0260 | 0.0260 | 0.0149 | 0.0170 | 9583/0 | 0.0550 | 1.003 |
| wheel+camera | 0.0367 | 0.0367 | 0.0174 | 0.0352 | 5021/0 | 0.0792 | 1.005 |
| wheel+lidar+camera | 0.0487 | 0.0487 | 0.0137 | 0.0525 | 14661/0 | 0.1051 | 1.003 |
| imu+lidar | 0.0240 | 0.0240 | 0.0127 | 0.0205 | 9583/0 | 0.1216 | 1.007 |
| imu+camera | 0.0460 | 0.0460 | 0.0212 | 0.0502 | 5020/0 | 0.3137 | 1.016 |
| imu+lidar+camera | 0.0367 | 0.0367 | 0.0115 | 0.0470 | 14659/0 | 0.1356 | 1.006 |
| wheel+imu+lidar | 0.0289 | 0.0289 | 0.0121 | 0.0245 | 11090/0 | 0.0966 | 1.007 |
| wheel+imu+camera | 0.0455 | 0.0455 | 0.0160 | 0.0430 | 6527/0 | 0.1371 | 1.008 |
| wheel+imu+lidar+camera | 0.0398 | 0.0398 | 0.0101 | 0.0452 | 16167/0 | 0.1188 | 1.005 |

| 基准 | 加上 | ATE 减少量 [m]（正=有帮助） |
|---|---|---|
| wheel | lidar | +0.1516 |
| wheel | camera | +0.1409 |
| wheel+lidar | imu | -0.0030 |
| wheel+lidar | camera | -0.0227 |
| wheel+camera | imu | -0.0088 |
| wheel+camera | lidar | -0.0120 |
| wheel+lidar+camera | imu | +0.0089 |
| imu+lidar | wheel | -0.0049 |
| imu+lidar | camera | -0.0127 |
| imu+camera | wheel | +0.0005 |
| imu+camera | lidar | +0.0093 |
| imu+lidar+camera | wheel | -0.0030 |
| wheel+imu+lidar | camera | -0.0108 |
| wheel+imu+camera | lidar | +0.0057 |
