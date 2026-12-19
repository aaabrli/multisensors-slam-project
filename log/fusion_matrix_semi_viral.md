| 组合 | ATE seed0 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] | 接受/拒绝 |
|---|---|---|---|---|---|
| wheel | 0.1776 | 0.1776 | 0.0158 | nan | 0/0 |
| wheel+lidar | 0.0260 | 0.0260 | 0.0149 | 0.0170 | 9583/0 |
| wheel+camera | 0.0367 | 0.0367 | 0.0174 | 0.0352 | 5021/0 |
| wheel+lidar+camera | 0.0487 | 0.0487 | 0.0137 | 0.0525 | 14661/0 |
| imu+lidar | 67.7924 | 67.7924 | 1.2947 | 3.9669 | 646/8937 |
| imu+camera | 45.1254 | 45.1254 | 1.1816 | 2.9066 | 579/1263 |
| imu+lidar+camera | 62.4779 | 62.4779 | 1.2311 | 3.8369 | 980/9840 |
| wheel+imu+lidar | 58.3462 | 58.3462 | 1.2135 | 2.7289 | 1094/9996 |
| wheel+imu+camera | 22.6475 | 22.6475 | 0.7216 | 2.4652 | 1376/2042 |
| wheel+imu+lidar+camera | 57.9889 | 57.9889 | 1.2094 | 2.7586 | 1420/11166 |

| 基准 | 加上 | ATE 减少量 [m]（正=有帮助） |
|---|---|---|
| wheel | lidar | +0.1516 |
| wheel | camera | +0.1409 |
| wheel+lidar | imu | -58.3203 |
| wheel+lidar | camera | -0.0227 |
| wheel+camera | imu | -22.6108 |
| wheel+camera | lidar | -0.0120 |
| wheel+lidar+camera | imu | -57.9402 |
| imu+lidar | wheel | +9.4462 |
| imu+lidar | camera | +5.3145 |
| imu+camera | wheel | +22.4778 |
| imu+camera | lidar | -17.3525 |
| imu+lidar+camera | wheel | +4.4890 |
| wheel+imu+lidar | camera | +0.3574 |
| wheel+imu+camera | lidar | -35.3413 |
