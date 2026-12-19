| 组合 | ATE seed0 [m] | ATE seed1 [m] | ATE seed2 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] | 接受/拒绝 |
|---|---|---|---|---|---|---|---|
| wheel | 0.7667 | 1.5037 | 0.9452 | 1.0719 | 0.0159 | nan | 0/0 |
| wheel+lidar | 0.0532 | 0.0444 | 0.0373 | 0.0450 | 0.0146 | 0.0408 | 54171/0 |
| wheel+camera | 0.1894 | 0.1050 | 0.0842 | 0.1262 | 0.0225 | 0.1200 | 15296/0 |
| wheel+lidar+camera | 0.2357 | 0.1686 | 0.0724 | 0.1589 | 0.0146 | 0.1759 | 69718/49 |
| imu+lidar | 0.0373 | 0.0352 | 0.0520 | 0.0415 | 0.0138 | 0.0416 | 54171/0 |
| imu+camera | 0.2349 | 0.0983 | 0.0720 | 0.1351 | 0.0310 | 0.1090 | 15299/3 |
| imu+lidar+camera | 0.1843 | 0.0945 | 0.1066 | 0.1285 | 0.0124 | 0.1398 | 69730/50 |
| wheel+imu+lidar | 0.0362 | 0.0381 | 0.0424 | 0.0389 | 0.0121 | 0.0399 | 59739/0 |
| wheel+imu+camera | 0.2323 | 0.0723 | 0.0641 | 0.1229 | 0.0220 | 0.1137 | 20877/3 |
| wheel+imu+lidar+camera | 0.1781 | 0.0956 | 0.0948 | 0.1228 | 0.0114 | 0.1331 | 75297/50 |

| 基准 | 加上 | ATE 减少量 [m]（正=有帮助） |
|---|---|---|
| wheel | lidar | +1.0269 |
| wheel | camera | +0.9457 |
| wheel+lidar | imu | +0.0061 |
| wheel+lidar | camera | -0.1139 |
| wheel+camera | imu | +0.0033 |
| wheel+camera | lidar | -0.0327 |
| wheel+lidar+camera | imu | +0.0361 |
| imu+lidar | wheel | +0.0026 |
| imu+lidar | camera | -0.0870 |
| imu+camera | wheel | +0.0122 |
| imu+camera | lidar | +0.0066 |
| imu+lidar+camera | wheel | +0.0057 |
| wheel+imu+lidar | camera | -0.0839 |
| wheel+imu+camera | lidar | +0.0001 |
