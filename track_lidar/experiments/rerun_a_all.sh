set -e
cd /g/硕士/多传感器/SLAM_Project
export OPENBLAS_NUM_THREADS=1 PYTHONIOENCODING=utf-8
mv -f track_lidar/experiments.csv track_lidar/experiments_before_posegrid.csv 2>/dev/null || true
CSV=track_lidar/experiments.csv
R="py -3 -B -m track_lidar.run_slam --csv $CSV"
run() {
  name=$1; shift
  echo "===== $name ====="
  $R --name "$name" --out "track_lidar/est_${name}.tum" \
     --dump "track_lidar/dump_${name}.npz" --summary "track_lidar/summary_${name}.json" "$@" 2>&1 | tail -3
}
run E1-odom        --mode odom  --sensors wheel_odom,lidar_rb
run E1-odom-ideal  --mode odom  --sensors wheel_odom,lidar_rb --data data/loop_seed0_ideal
run E1-ekf-nn      --mode ekf   --method nn
run E1-ekf-ideal   --mode ekf   --method nn --data data/loop_seed0_ideal
run E2-ekf-jcbb    --mode ekf   --method jcbb
run E1-graph-ekf   --mode graph --method nn --graph-base ekf
run E1-graph-odom  --mode graph --method nn --graph-base odom
run E6-ekf-cam     --mode ekf   --method nn --sensors wheel_odom,lidar_rb,cam_px
echo "===== all done ====="
cat $CSV
