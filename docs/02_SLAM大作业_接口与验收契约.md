# SLAM 大作业 · 接口与验收契约（估计器侧草案）

> **平台用法与冻结语义以 [接口文档.md](接口文档.md) 为准。** 本文件只补充估计器侧协议（滤波/BA/观测模型/关联），不是仿真平台的合同。  
> 分工见 [00](00_SLAM大作业_总体方案与分工.md)、[03](03_SLAM大作业_任务书.md)。  
> 建议优先做验收项 **T1–T5、T8、T9、T10**；T6 可作扩展自测；交叉复核至少保 EKF 单步与 ATE/RPE。  
> 语义变更须全组同意，并在文末变更记录表登记。

---

## 0. 契约的三个原则

1. **单一真相源**：坐标、角度 wrap、TUM、评估口径以 `platform/slam_platform/` 与 [接口文档.md](接口文档.md) 为准；估计器不得另写一套。
2. **接口窄、实现自由**：不同人可以用完全不同算法实现同一个接口（例如 A 用 JCBB、C 用滑窗搜索），只要满足行为契约，就能横向对比。
3. **每个接口都有对应测试**：§7 列出最小验收项。没有测试的接口不算冻结。

---

## 1. 基础数据类型（估计器侧可自建 `types.py`；角度与位姿约定跟平台）

### 1.1 位姿

```python
# 2D
Pose2 = np.ndarray      # shape (3,) = [px, py, theta]；theta 单位 rad，wrap 到 (-pi, pi]
# 3D
Pose3 = np.ndarray      # shape (7,) = [tx, ty, tz, qx, qy, qz, qw]；q 已归一化且 qw >= 0
# 3D 变换矩阵（用于 SE(3) 运算）
Tmat = np.ndarray       # shape (4,4)，T_wb 语义（把 body 系下的点变到 world 系）
```

**行为契约**
- 所有构造函数（`pose_from_T`、`T_from_pose`、`compose`、`inverse`、`relative`）在返回前保证归一化与 `qw >= 0`。
- `compose(T_ab, T_bc) -> T_ac`；`inverse(T_ab) -> T_ba`；禁止任何模块手写 `-R.T @ t`。
- 角度统一调用平台的 `wrap_angle`：折到 `(-pi, pi]`，**`±pi` 一律写成 `+pi`**（与 `platform/slam_platform/conventions.py`、[接口文档.md](接口文档.md) §1 一致；禁止另写 `pi → -pi`）。

### 1.2 地标（统一"带类型标签的地标"）

```python
class Landmark:
    id: int                 # 全局唯一，正数；0 保留给"新地标"哨兵
    kind: str               # 'point2' | 'point3' | 'segment2' | 'plane3'
    coords: np.ndarray      # 点: shape (2,) 或 (3,)；线段/平面: 按 kind 规定（见下）
    cov: Optional[np.ndarray]   # 局部坐标不确定性（若前端提供），否则 None
    appearance: Optional[np.ndarray]  # 外观签名（B 线用），否则 None
    observations: List[int] # 观测它的测量序号，用于调试与回环审计
    init_time: float        # 首次入图时刻（延迟建图审计用）
```

| kind | coords 定义 |
|---|---|
| `point2` | `[x, y]`，world 系 |
| `point3` | `[x, y, z]`，world 系 |
| `segment2` | `[x1, y1, x2, y2]`，必要时归一化方向与端点顺序（先小 x 后大 x） |
| `plane3` | `[nx, ny, nz, d]`，满足 `n·p + d = 0`，`n` 为单位向量，`d <= 0` 归一（消二义） |

### 1.3 测量与观测（两种都要能表达）

```python
class Measurement:      # 传感器原始/半原始读数，进入内核前的最小封装
    t: float            # 到达时刻（秒，单调不减的顺序由 EventBuffer 保证）
    sensor_id: str      # 例如 'wheel_odom' / 'lidar_rb' / 'cam_px' / 'imu'
    z: np.ndarray       # 测量向量
    R: np.ndarray       # 测量噪声协方差（单位与 z 一致）
    frame: str          # 参考系语义：'world' | 'body' | 'cam' | 'imu'
    meta: dict          # 可放 landmark_id 提示、特征描述子、图像补丁索引等

class Observation:      # 观测模型的输入：已经"关联"或"待关联"的一条测量
    z: np.ndarray
    R: np.ndarray
    landmark_id: Optional[int]   # None = 尚未关联，需过门限/JCBB
    angle_mask: np.ndarray       # bool 数组，标记 z 中哪些分量是角度（决定是否 wrap）
```

**契约要点**：`angle_mask` 必须由**观测模型的提供者**填（因为"哪个分量是角度"是观测模型的知识），内核只按该掩码 wrap。

---

## 2. 状态与协方差布局（各 track 内约定；2D 滤波与平台位姿 `[px,py,theta]` 对齐）

```python
# ---- 2D 滤波路线 ----
# x = [ x_v ; m_1 ; m_2 ; ... ; m_N ]     维度 = 3 + 2N
# x_v = [px, py, theta]
IDX_V2      = slice(0, 3)
def idx_m2(i):  return slice(3 + 2*i, 3 + 2*(i+1))     # i 从 0 开始
# P = [[P_xx, P_xm],
#      [P_mx, P_mm]]
BLK_ROBOT   = (0, 3)
def blk_landmark(i): return (3 + 2*i, 3 + 2*i + 2)

# ---- 3D 滤波路线（误差态）----
# x = [ p(3), q(4) | 或 delta_theta(3) ; m_1(3) ; ... ]  维度 = 7(或6) + 3N
IDX_V3      = slice(0, 7)          # 名义态 [p, q]
IDX_ERR3    = slice(0, 6)          # 误差态 [delta_p(3), delta_theta(3)]
def idx_m3(i): return slice(7 + 3*i, 7 + 3*(i+1))

# ---- BA / 因子图路线 ----
# 节点序： [ 全部关键帧位姿（按时间升序） ; 全部地图点 ]
# 必须提供分块边界，便于 Schur 补消元：
def ba_block_bounds(n_kf, n_pt, dim_pose): -> dict   # {'pose': (0, n_kf*dim_pose), 'point': (n_kf*dim_pose, ...)}
```

**行为契约**
- 地标在状态中的**顺序 = 地标 id 升序**（避免"插入顺序不同 → 协方差块位置不同"导致两人结果无法逐位比较）。
- 删除地标必须走 `Map.remove_landmark(id)` 并同步重排 `P`（禁止直接 `np.delete` 造成块错位）。
- 任何函数返回状态后，若涉及角度，必须已 wrap。

---

## 3. 估计器接口（建议放在各自 `track_*/`；不必强制共享一个包）

### 3.1 滤波型（A 线主用，B/C 可复用）

```python
class FilterEstimator(Protocol):
    def predict(self, u: np.ndarray, dt: float) -> None:
        """时间更新。u 为控制/运动输入（含时间戳语义由调用方保证）。"""
    def update(self, obs: Observation, landmark: Landmark) -> UpdateResult:
        """已关联的观测更新。"""
    def update_batch(self, obs_list: Sequence[Observation]) -> List[UpdateResult]:
        """批量更新（序贯更新必须明确顺序：按时间升序、同时刻按 sensor 优先级）。"""
    def augment_landmark(self, kind: str, coords: np.ndarray, cov: np.ndarray) -> int:
        """把一个已初始化地标加入状态，返回 landmark id；必须同步扩 P。"""
    def gate(self, obs: Observation, landmark: Landmark) -> Tuple[bool, float]:
        """返回 (是否接受, 统计量)。统计量定义必须写在 docstring 里。"""
    @property
    def state(self) -> np.ndarray: ...
    @property
    def cov(self) -> np.ndarray: ...
    def nees(self, gt: np.ndarray, sub_idx: np.ndarray) -> float: ...
```

```python
@dataclass
class UpdateResult:
    accepted: bool
    nu: np.ndarray          # 新息（已 wrap）
    S: np.ndarray           # 新息协方差
    d2: float               # 马氏距离平方
    K: Optional[np.ndarray] # 增益（调试用，可 None）
```

### 3.2 批量优化型（B/C 主用）

```python
class BatchEstimator(Protocol):
    def add_pose(self, t: float, pose) -> int: ...
    def add_factor(self, kind: str, nodes: Sequence[int], z: np.ndarray, R: np.ndarray, **kw) -> None: ...
    def solve(self, iters: int = 10, solver: str = 'schur') -> SolveReport: ...
    @property
    def chi2(self) -> float: ...
```

```python
@dataclass
class SolveReport:
    iters: int
    chi2_before: float
    chi2_after: float
    converged: bool
    time_s: float
    lambda_used: Optional[float]   # LM 阻尼
```

**行为契约**
- `chi2` 使用**马氏距离平方和**（`r^T R^{-1} r`），且残差在计算前已 wrap 角度分量。
- 优化器不得修改调用方传入的 `z`/`R` 数组（**禁止原地改参**，这是"两人的结果不一样"的经典原因）。

---

## 4. 观测模型接口（各 track 自建；仿真观测布局见 [接口文档.md](接口文档.md) §4）

**这是全组唯一允许"每人一份实现"的接口**——每个观测模型必须实现下列四个纯函数，并注册到统一注册表。

```python
@dataclass
class ObsModel:
    name: str                       # 例如 'lidar_rb' / 'cam_px' / 'imu_preint'
    dim_z: int
    owner: str                      # 'A' | 'B' | 'C'，用于追溯与代码审查

    def residual(self, z, x_v, landmark, ctx) -> np.ndarray:
        """nu = zbox(z) - h(x_v, landmark)，角度分量已 wrap。ctx 提供外参/内参等常量。"""
    def jacobian(self, x_v, landmark, ctx) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (H_x, H_m)；H_x 对本体位姿，H_m 对地标。"""
    def covariance(self, meas: Measurement) -> np.ndarray:
        """R。允许依 meas.meta 调整（例如像素噪声随深度变化）。"""
    def validate(self, meas: Measurement, x_v, P_vv, landmark, ctx) -> Tuple[bool, float]:
        """门限/兼容性检查，返回 (是否接受, 统计量)。"""

OBS_REGISTRY: Dict[str, ObsModel] = {}     # 由各 track 在 import 时注册
```

**注册表约定**
- 每个观测模型文件在模块底部写 `OBS_REGISTRY['lidar_rb'] = LidarRangeBearing()`，内核只按名字查表，不 import 具体 track（**避免循环依赖**）。
- 同名模型只允许一份实现；若 B、C 都需要相机模型，**由 B 实现、C 复用**（列表见下表）。

| 观测模型名 | owner | 使用者 | z 的定义 | angle_mask |
|---|---|---|---|---|
| `wheel_odom` | A | A（对照 C） | `[v, omega]` 或 `[dx, dy, dtheta]`（二选一并写进报告） | 角度分量 True |
| `lidar_rb` | A | A | `[r, phi]` 对某地标 | phi=True |
| `landmark_range` | A | A | `[r]` 对某地标 | 全 False |
| `cam_px` | B | B、C | `[u, v]` 像素（针孔+畸变已在此模型内处理） | 全 False |
| `cam_bearing` | B | C（MSCKF 用单位向量残差） | `[bx, by, bz]` 单位向量 | 全 False |
| `imu_preint` | C | C（A 线可选） | 预积分量 `[dR, dv, dp]` 的残差 | 旋转分量 True |
| `extrinsic_cam_imu` | C | B、C | `T_cb` 的相关约束 | — |

**契约要点**
- `residual` 与 `jacobian` **必须共用同一个 `h(·)`**（写一个内部 `_h(x_v, landmark, ctx)`，两处调用），禁止各写一遍。
- 雅可比允许数值微分（`numerical_jacobian`），但**报告中必须写明**是解析还是数值，并给出两者对照（数值 JD 的步长敏感性）。
- `validate` 的统计量定义写进 docstring，并统一为「马氏距离平方」或「归一化新息」，全组只用一种。

---

## 5. 数据关联接口（A 线主责；可放在 `track_lidar/`）

```python
class Associator(Protocol):
    def associate(self, obs: Observation, landmarks: Sequence[Landmark],
                  state, cov) -> AssociationResult: ...

@dataclass
class AssociationResult:
    decision: str            # 'matched' | 'new' | 'rejected'
    landmark_id: Optional[int]
    d2: float                # 最佳候选的马氏距离平方
    candidates: List[Tuple[int, float]]   # 全部候选与统计量（审计/画图用）
    method: str              # 'nn_gate' | 'jcbb' | 'ccda' | 'appearance'
```

**行为契约**
- 关联器**不得修改状态**（纯查询）；决策由调用方（主循环）执行。
- `candidates` 必须完整返回（用于报告里画"关联决策散点图"与误关联案例分析）。
- 门限参数（卡方分位、最大关联距离）必须来自**配置文件**而非硬编码，便于 E2 扫描实验。
- JCBB 必须给出 `max_depth`/`branch_limit` 等资源上限，并在超限时降级为 `nn_gate` 且**在返回值中标记**（禁止静默降级）。

---

## 6. 时间与事件语义（C 贡献 `event_buffer`；仿真事件顺序已由平台固定）

```python
class EventBuffer:
    def push(self, t: float, sensor_id: str, payload: Any) -> None
    def pop_until(self, t: float) -> List[Event]        # 返回 t 之前已到达的事件，按 (t, priority) 升序
    def latest_before(self, t: float, sensor_id: str) -> Optional[Event]
    def interpolate(self, t: float, sensor_id: str, mode: str = 'nearest') -> Optional[Any]
```

**行为契约（不可协商）**
- `pop_until(t)` 只返回**时间戳 ≤ t** 的事件（**禁止使用未来信息**）。
- 同一时刻多事件的处理顺序：按 `sensor_id` 的**优先级字典**（配置项，建议 `imu > wheel_odom > lidar > cam`，必须写进报告）。
- 插值模式必须显式传入并记录到实验配置：`'nearest'`（零阶保持）或 `'linear'`。
- 时间源统一为浮点秒、单调不减；`t` 的比较使用容差 `1e-9`。

**随机数**
```python
def make_rng(seed: int, stream: str) -> np.random.Generator:
    """顶层 SeedSequence(seed) 按 stream 名字 spawn 出独立子流。
    stream 命名规范：'truth' | 'wheel_odom' | 'lidar' | 'cam' | 'imu' | ...
    """
```
- **硬性要求**：同一 seed 下，任意模块、任意运行顺序，`make_rng(seed, 'lidar')` 产生的序列逐位相同（有单测，见 T7）。
- 真值生成与各传感器噪声**必须使用不同 stream**（否则改动某个传感器模型会污染真值 → CRN 失效）。

---

## 7. 验收契约（每个接口的最小测试清单）

### 7.1 内核单测（A 负责，B/C 复核）

| 编号 | 针对接口 | 测试内容 | 通过判据 |
|---|---|---|---|
| T1 | `FilterEstimator.predict/update` | 一维线性 KF vs 解析解 | 逐位一致（≤1e-12） |
| T2 | `update` + 地标增广 | 2D 单地标完美观测；一维核对闭式 `sigma²/(1+sigma²)` | 逐位一致 |
| T3 | 角度 wrap | 跨 ±π 新息：不 wrap 与 wrap 对照 | wrap 后新息 ≈ 0；不 wrap 时 ~2π |
| T4 | Joseph 形式 | 1e5 步后 `P` 的最小特征值 | Joseph 保持 >0；朴素形式出现负值（作出对照） |
| T5 | `compose/inverse` | `T @ inv(T) = I`；随机 1e4 组 | 残差 ≤1e-12 |
| T6 | 信息形式稀疏化 | `Y @ P = I` | 残差 ≤1e-9；并输出稀疏度指标 |
| T7 | `make_rng` | 同 seed 同 stream、不同调用顺序 | 序列逐位相同；不同 stream 不相关 |
| T8 | `EventBuffer` | 3 种不同周期混排，含同一时刻多事件 | 事件序符合 (t, priority)；不返回未来事件 |
| T9 | `ObsModel.jacobian` | 解析 vs 数值微分 | 相对误差 ≤1e-6（角度项 ≤1e-4） |
| T10 | `Associator` | 构造已知真值对应关系的数据集 | 关联精确率/召回率报告；错误关联案例可复现 |

### 7.2 独立交叉复核（每人的脚本不得 import 内核的同一路径）

| 复核项 | 方法 | 负责人 |
|---|---|---|
| EKF 单步更新 | 用符号推导（sympy）或 `scipy` 独立实现 | B |
| 预积分常值角速度 | 与闭式解对比 | A |
| 局部 BA | 用 `scipy.optimize.least_squares` 对比同一问题的解 | C |
| ATE/RPE | 与 `evo` 的输出对比（同两条轨迹） | A + B |

### 7.3 端到端验收（进各自 `track_*/experiments.csv` 的门槛）

一条实验结果只有在**同时**满足下列条件时才算数：

- [ ] 代码可从干净环境按 `README.md` 跑起来（无手工改路径）；
- [ ] 命令、配置、种子三要素都记录在该线的 `experiments.csv`（列定义见 [接口文档.md](接口文档.md) §5 / `append_experiment`）；
- [ ] 有对应的图（轨迹图 + 误差曲线至少各一张）落到 `report/figures/`；
- [ ] ATE/RPE 由 `slam_platform.evaluate` 计算，**不是手抄**；
- [ ] 若与公开基线对比，差异来源写明（不要只写"接近"）。

合并三人总表时，可把各线 csv 汇总到 `log/experiments.csv`（只追加、不改历史行）。

---

## 8. 文件与目录所有权（避免互相覆盖）

```
platform/slam_platform/   全组共用；禁止改 load_sequence / evaluate 语义
track_lidar/              仅 A（含本线 experiments.csv、est.tum）
track_visual/             仅 B
track_vio/                仅 C
data/                     共用仿真与（可选）ntu_viral；不要把原始大包塞进 platform/
tools/verify/             谁写谁的脚本，文件名带前缀（check_a_*.py / check_b_*.py / check_c_*.py）
experiments/              可选：批量总脚本；各自也可在 track 内写 run_*.py
report/                   各自章节：ch5_a_lidar.md / ch6_b_visual.md / ch7_c_vio.md，统稿人合并
log/                      例会记录；可选汇总版 experiments.csv（只追加）
```

**冲突规则**：任何跨目录修改（改别人目录里的文件）必须：先看 git 状态（若启用）或 `log/` 记录 → 在组内说一声 → 只做最小改动并在变更记录登记。

---

## 9. 变更记录表（冻结后每次改动都写一行）

| 日期 | 变更项 | 从 → 到 | 提出人 | 影响范围 | 全组确认 |
|---|---|---|---|---|---|
| 2026-11-30 | 文档对齐落地平台 | `slam/core` 树 → `platform` + `track_*`；`pi→-pi` → `±pi→+pi`；评估入口改为 `slam_platform.evaluate`；本文件降为估计器侧草案 | 文档修订 | 全文路径与 §1 角度约定 | 待确认 |

---

## 10. 冻结签字

| 角色 | 姓名 | 确认内容 | 日期 |
|---|---|---|---|
| A | | 平台接口 + 估计器侧验收清单可实现 | |
| B | | 视觉/BA 侧接口满足需求 | |
| C | | VIO/预积分侧接口满足需求 | |

---

## 附：常见陷阱清单（评审时逐条对照，全部来自本课程前序作业的教训）

1. **角度不 wrap** → 出现一次 ~2π 的假修正（Project 2 已踩）。
2. **坐标反变换手写** → `-R^T t` 的符号错（建议只用 `inverse()`）。
3. **雅可比与残差用两份 h(·)** → 迭代不收敛或收敛到错解。
4. **关联门限硬编码在函数里** → 扫描实验做不了，且两人结果不可比。
5. **随机数共用一个全局 `np.random.seed`** → 改一处噪声就改动全世界，CRN 失效。
6. **地标顺序按插入顺序** → 两人跑同一配置的 `P` 矩阵块位置不同，无法逐位对比。
7. **`update` 里原地修改传入数组** → 调用方数据被悄悄改掉。
8. **用未来信息（`pop_until` 越界）** → 仿真里 ATE 好得不真实，真数据上崩。
9. **静默降级**（JCBB 超限后当最近邻用却不报告）→ 报告结论不可信。
10. **报告数字手抄** → 改动后图与表不一致（必须由脚本生成）。
