# 三领导者仿射编队强化学习

用 PPO 控制三台 Ranger 领导车，带领四台跟随车避障并到达目标。标称构型、领导者 1–3 和 12 条通信边来自 `Zhao2018Affine`。仿真使用 PyBullet，训练使用 Gymnasium 和 Stable-Baselines3。

## 安装

在 `affine_rl` 仓库根目录运行。项目使用 Python 3.10 或更新版本。

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

开发工具可用 `python -m pip install -e ".[dev]"` 安装。

## 训练与续训

### 常用训练命令

```powershell
# 1. 冒烟测试：单个 CPU 环境，128 步，不保存产物
python scripts/train.py --smoke

# 2. 默认训练：读取 configs/experiments/formation_ppo.yaml（stage 2，car-like-random 地图，500 万步）
python scripts/train.py
python scripts/train.py --config configs/experiments/formation_ppo.yaml

# 3. 课程训练：先在无障碍场地训练（默认 100 万步），再加载该模型进入障碍地图
python scripts/train.py --stage 1
python scripts/train.py --resume-from "outputs/<stage1运行目录>/ppo_affine.zip" --stage 2 --map car-like-random

# 4. 切换地图与跟随控制方式
python scripts/train.py --map forest
python scripts/train.py --follower-control distributed --neighbor-velocity measured
python scripts/train.py --map forest --follower-control distributed --neighbor-velocity command

# 5. 指定设备、并行环境数、步数、种子和输出目录
python scripts/train.py --device cpu --num-envs 2 --timesteps 200000
python scripts/train.py --seed 1 --output-dir outputs/seed1

# 6. 查看训练曲线
tensorboard --logdir outputs
```

### 三领导者对照

训练、评估和回放都接受 `--no-followers`，只生成三台领导车。这个开关可与任意地图或训练阶段组合。无障碍对照可以用下面的命令。

```powershell
python scripts/train.py --stage 1 --no-followers
python scripts/play.py --stage 1 --no-followers
```

也可在实验 YAML 中设置 `environment.followers: false`。保存的实验配置会把该选项传给续训、评估和回放；需要加载权重加入跟随者时显式传 `--followers`。三领导者模式用实际领导者质心计算目标距离和观测，保留领导三角形构型与碰撞判定。两种模式使用同样的动作和观测维度，并分别记录训练曲线。

默认配置包含 4 个并行环境，使用 CUDA 训练。CPU 环境可传 `--device cpu`。`--smoke` 用单个 CPU 环境做 128 步采样与更新。实验的场景、随机种子、PPO 参数和评估种子放在 YAML 中，命令行可以覆盖地图、控制模式、训练步数等常用选项。未传 `--timesteps` 时，stage 1 训练 `open_timesteps` 步，stage 2 训练 `obstacle_timesteps` 步。

### 命令行参数

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--config` | YAML 路径 | 实验配置，默认 `configs/experiments/formation_ppo.yaml`；续训时默认读模型目录的 `experiment.yaml` |
| `--stage` | `1` / `2` | 1 为无障碍场地，2 为障碍地图 |
| `--map` | `car-like-random` / `car-like` / `forest` | stage 2 使用的障碍地图 |
| `--no-walls` | 开关 | 关闭外圈围墙 |
| `--followers` / `--no-followers` | 开关 | 启用 / 关闭四台跟随车 |
| `--follower-control` | `centralized` / `distributed` | 跟随车控制方式 |
| `--neighbor-velocity` | `measured` / `command` | distributed 模式下邻居速度来源 |
| `--num-envs` | 正整数 | 并行环境数（`SubprocVecEnv`） |
| `--timesteps` | 正整数 | 本次训练（或续训追加）的步数，覆盖 YAML 的阶段默认步数 |
| `--device` | `cuda` / `cpu` 等 | PyTorch 设备 |
| `--seed` | 非负整数 | 随机种子 |
| `--output-dir` | 路径 | 运行产物根目录，默认 `outputs` |
| `--resume-from` | 模型或检查点路径 | 从已有权重继续训练 |
| `--new-run` | 开关 | 加载权重但新建运行目录和日志 |
| `--smoke` | 开关 | 冒烟测试，不保存产物 |

### YAML 配置参数

`configs/experiments/formation_ppo.yaml` 中的参数及默认值：

| 段 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `environment` | `stage` | `2` | 训练阶段 |
| | `map` | `car-like-random` | 障碍地图 |
| | `walls` | `true` | 是否生成围墙 |
| | `followers` | `true` | 是否生成四台跟随车 |
| | `follower_control` | `centralized` | 跟随控制方式 |
| | `neighbor_velocity` | `measured` | 邻居速度来源 |
| | `max_steps` | `1500` | 每回合最大步数（10 Hz，约 150 s） |
| `training` | `seed` | `0` | 随机种子 |
| | `device` | `cuda` | 训练设备 |
| | `num_envs` | `4` | 并行环境数 |
| | `timesteps` | `null` | 显式步数；为空时按阶段取下面两项 |
| | `open_timesteps` | `1000000` | stage 1 默认步数 |
| | `obstacle_timesteps` | `5000000` | stage 2 默认步数 |
| | `checkpoint_steps` | `1000000` | 每隔多少步保存检查点 |
| | `output_dir` | `outputs` | 输出目录 |
| `ppo` | `rollout_steps` | `4096` | 每次更新的总采样步数（按 `num_envs × batch_size` 向上取整） |
| | `batch_size` | `256` | 小批量大小 |
| | `n_epochs` | `5` | 每批数据的优化轮数 |
| | `gamma` | `0.99` | 折扣因子 |
| | `clip_range` | `0.1` | PPO 裁剪范围 |
| | `target_kl` | `0.03` | 提前停止更新的 KL 阈值 |
| | `learning_rate` | `3e-5` | stage 2 学习率 |
| | `open_learning_rate` | `1e-4` | stage 1 学习率 |
| | `ent_coef` | `0.001` | stage 2 熵系数 |
| | `open_ent_coef` | `0.0005` | stage 1 熵系数 |
| | `normalize_reward` | `true` | 按折扣累计奖励的运行标准差缩放训练奖励 |
| `evaluation` | `seeds` | `[1000, ..., 1099]` | 评估使用的固定测试种子（默认 100 组） |

PPO 参数只能在 YAML 中修改。需要不同超参数时，复制一份 YAML 后用 `--config` 指定。

正式训练在 `outputs/stage*_*/` 写入 `experiment.yaml`、训练配置记录 `training_sessions.jsonl`、TensorBoard 日志、检查点和最终模型 `ppo_affine.zip`。日志记录回合奖励、成功率、PPO 指标、目标距离和编队误差。

```powershell
python scripts/train.py --resume-from "outputs/<运行目录>/ppo_affine.zip" --timesteps 100000
```

续训、评估和回放会优先读取模型目录的 `experiment.yaml`，也可用 `--config` 显式指定。较早的模型没有配置快照时，请补上对应的场景参数。使用原环境配置续训会接上原 TensorBoard 曲线和累计步数。`--timesteps` 是计划追加的步数，PPO 按完整采样批次更新。也可以从 `checkpoints/` 中恢复。使用 `--new-run` 可另建日志，例如从早于最终模型的检查点开始一条新曲线。

跨阶段加载时迁移动作策略和它的特征提取器。新阶段从 0 开始计步，重新初始化价值网络、优化器和奖励统计，并记录独立的 TensorBoard 曲线。同阶段续训仍可恢复完整状态。旧检查点的阶段从模型统计或运行目录中的配置读取，请保留对应的 `run_settings.json` 或 `experiment.yaml`。

默认实验用 `ppo.normalize_reward: true` 开启训练奖励归一化，折扣因子与 PPO 的 `gamma` 一致。评估、回放和 TensorBoard 的 `rollout/ep_rew_mean`、`reward/*` 继续使用原始奖励。统计量随最终模型和每个定期检查点保存在模型 ZIP 中。归一化训练在任务设置与 `gamma` 相同时会恢复统计量，改变任一设置会重新统计并另开日志。切换归一化开关也会另开日志。

做对照实验时可在 YAML 中设 `ppo.normalize_reward: false`。旧实验的配置缺少该字段时按 `false` 处理。若要用旧权重试验归一化，可复制该运行的 `experiment.yaml`，只将 `ppo.normalize_reward` 设为 `true`，续训时用 `--config` 指定副本。

## 评估与回放

```powershell
python scripts/evaluate.py "outputs/<运行目录>/ppo_affine.zip"
python scripts/evaluate.py "outputs/<运行目录>/ppo_affine.zip" --seeds 1000 1001 --output outputs/evaluation.json
python scripts/play.py --model "outputs/<运行目录>/ppo_affine.zip"
python scripts/play.py --map car-like-random --seed 1000
python scripts/play.py --map forest
python scripts/play.py --no-obstacles --demo
```

评估默认用 YAML 中的固定测试种子和确定性动作，输出每个种子的回合结果以及成功率、碰撞率、超时率、平均回报、平均步数、跟随误差和终点距离。复现比较时，两组模型使用相同的环境配置和测试种子。

评估随机布局时使用单独的固定测试种子，默认 `1000–1099`。可用 `--map car-like` 或 `--map forest` 额外测试其他布局分布。如果从保存了 `map: car-like` 的旧实验加载权重，显式传入 `--map car-like-random` 可切换到随机地图。

手动模式中，绿色为领导车，蓝色为跟随车。点击 PyBullet 窗口后，用 `W/A/S/D` 移动，按 `1/2/3` 选中领导车，按 `0` 同时控制三台。空格暂停或继续，`R` 重置同一场景，`Q` 退出。碰撞或回合结束后按 `R` 重新开始。`--demo` 展示约 4 秒的剪切和非均匀缩放。

手动操控、演示和模型回放都会在回合结束时自动保存俯视轨迹图。按 `R`、`Q` 或关闭窗口也会保存当前已走过的片段。PNG 默认保存在 `outputs/play/`，终端会打印完整路径。图上实线为领导车，虚线为跟随车，空心圆和叉号分别标出各车起始和末次位置，同时标出实际障碍物、围墙和真实终点。

## 地图、动作与观测

| 场景 | 参数和障碍物 |
| --- | --- |
| 随机箱体和圆柱 | 默认 `--map car-like-random`，每回合重新布置 23 个障碍物，场地 60 × 34 m |
| 固定地图 | `--map car-like`，23 个箱体和圆柱，几何等比例缩放为 0.5 倍，场地 60 × 34 m |
| 随机森林 | `--map forest`，60 个圆柱，场地 54 × 20 m |
| 无障碍 | `--stage 1`，可视化也支持 `--no-obstacles` |

随机地图沿用固定地图的障碍物尺寸和起终点区域。障碍物分别放进随机抽取的网格单元，在各单元内随机偏移，给起点、终点和两侧通道留出空间。同一回合种子可复现起终点与障碍物布局。

外圈围墙由仿真场景根据地图尺寸生成，可用 `--no-walls` 关闭。动作空间为 `(6,)`，每位领导者有前向和侧向速度分量。每步动作的前向轴指向从当前车队质心看去的虚拟目标。虚拟目标在真实终点沿起终点方向延长 4 m，由任务配置的 `virtual_goal_offset` 控制。

动作与观测共用动态虚拟目标坐标系。运动学观测将真实目标相对实际车队质心的位移、领导车相对质心的位置和实测速度投影到该坐标系，航向误差为动态前向角减去车体航向角。LiDAR 历史帧各自保留采样时的动态方向。

观测维度为 `kinematics (33,)` 和 `lidar (3, 5, 60)`。`kinematics[29:33]` 是标称构型的两条参考边 `L0 − L1`、`L0 − L2`，沿用回合初的编队朝向，每步投影到动态虚拟目标坐标系并除以编队尺度。实际车间相对位置可由对应的质心偏移相减得到。构型奖励使用回合初参考系，进度与速度朝向奖励使用真实目标。

观测输入维度由 29 增至 33。当前版本的训练、评估和回放使用 33 维权重。29 维权重可在对应的旧代码版本中评估或回放。

## 控制与奖励

两个训练阶段都要求编队在真实终点附近停稳。距真实终点 4 m 内，`reward/goal_speed` 按最快车辆超过 0.05 m/s 的速度扣分，越接近目标区，扣分权重越高。进入 2 m 目标区后，位置、队形和所有车辆实测平移速度必须连续 5 步达标（0.5 s），才发放成功奖励并结束回合。评估报告的 `final_max_speed_mps` 记录每回合结束时最快车辆的速度。启用可微 CBF-QP 时，朝终点前进的辅助损失在 4 m 内逐渐减弱，在目标区内为零。

阶段一停车实验使用 `configs/experiments/stage1_parking.yaml`。该配置从距真实终点 4 m 起逐步缩小领导车速度指令，2 m 处的指令上限为 0.125 m/s。目标区内按最快车辆的实测速度线性发放 `reward/goal_hold`。首次进区后仍有 150 步完成停车，全回合最多 600 步。

从零运行三领导者停车训练时，`python scripts/train.py --stage 1 --no-followers` 默认选用这份配置，共训练 300 万步。训练时有 25% 的回合从终点前 0.9–6 m 开始练习停车。TensorBoard 分别记录完整路线和近端练习的成功率。PPO 在目标区用至多 0.08 的探索标准差，从 2 到 4 m 平滑恢复巡航探索幅度。评估始终使用完整路线，传 `--sample-actions` 可复测保留探索噪声时的停车成功率。

```powershell
python scripts/train.py --config configs/experiments/stage1_parking.yaml --parking-curriculum 32768 32768 65536
python scripts/evaluate.py "outputs/parking_curriculum/<最终运行目录>/ppo_affine.zip" --parking-stop-speed 0.05 --parking-hold-steps 5
```

课程的三个训练预算分别对应 0.30 m/s 连续 2 步、0.15 m/s 连续 3 步及 YAML 指定的最终阈值。各段继承上一段 PPO 权重并保存各自的配置和日志。可用 `--resume-from` 从已有导航权重开始。评估记录首次进区速度、最长连续低速步数和结束速度，便于对照限速和训练的效果。

从已有权重进入严格停车训练时，可用 `--reset-action-std 0.15` 降低起始探索幅度。PPO 在后续更新中继续学习标准差。从检查点正常续训时会保留已经学到的标准差。

### 可微 CBF-QP

训练、评估和回放均支持 `--cbf-qp` 和 `--no-cbf-qp`。默认关闭，也可以在实验 YAML 中设置 `environment.cbf_qp: true`。切换开关会另开训练日志。动作维度和观测维度相同，可用同一个检查点对比。

```powershell
python scripts/train.py --stage 2 --no-followers --cbf-qp --smoke
python scripts/evaluate.py "outputs/<运行目录>/ppo_affine.zip" --stage 2 --no-followers --cbf-qp
python scripts/evaluate.py "outputs/<运行目录>/ppo_affine.zip" --stage 2 --no-followers --no-cbf-qp
python scripts/train.py --stage 2 --no-followers --no-cbf-qp --map car-like --resume-from "outputs/stage1_open_leade
rs_only_lexb9pza/ppo_affine.zip" --timesteps 5000000
python scripts/play.py --model outputs/stage2_car-like_leaders_only_1u_11s82/ppo_affine.zip --stage 2 --no-followers --no-cbf-qp --map car-like
```

QP 修正三位领导者的平面速度，覆盖领导者之间的距离、静态障碍物和围墙。车体用圆盘近似，速度上限用内接多边形约束，CBF 行共用一个非负松弛变量。跟随者沿用原有控制律。当前 QP 基于单积分器近似，评估仍按 PyBullet 的实际碰撞和任务完成情况统计。QP 求解失败时给领导者下发零平移速度，并计入失败指标。

开启 CBF-QP 且 `ppo.cbf_aux_coef > 0` 时，PPO 每批采样后会额外计算一次朝目标的速度损失。损失使用 QP 修正后的领导者速度，并通过 QP 活跃约束的隐式导数更新 actor。设 `ppo.cbf_aux_coef: 0` 可关闭这次额外更新。TensorBoard 的 `cbf/` 记录动作修正、松弛、求解失败和辅助梯度，评估报告也给出干预率、松弛率及求解失败次数。

阶段 2 开启 QP 时，`reward/cbf_action_violation` 按未投影动作的最大 CBF 违反量扣分。它使用障碍、围墙和车间的 CBF 约束，扣分按平方增长，每步最高 0.25。`reward/cbf_clearance` 使用仿真推进后的领导车到障碍或墙的最小 CBF 裕度 `h = d − 0.53 m`，在 `h < 0.25 m` 时开始连续扣分，`h = 0` 时扣 0.10，每步最高 0.40。两个权重及预警裕度在 `environment.cbf_reward` 下可调。仅执行过滤的对照可将这两个权重及 `ppo.cbf_aux_coef` 都设为零。阶段 2 改变这组奖励后会另开日志，并重新统计回报归一化。

### 跟随控制和奖励

`centralized` 根据应力矩阵的跟随映射每 0.1 秒统一计算一次跟随指令。`distributed` 沿原始通信边每 1/60 秒更新一次。用 `--neighbor-velocity measured` 读取邻居实测速度，或用 `command` 读取上一拍广播的限速后速度指令。后者在重置时置零。PPO 的动作和观测频率为 10 Hz。

奖励沿用 `Leader_Follower_RL/train.py` 所用 POMDP 环境的设计，包含目标进度、每步成本、领导车速度朝向、近目标构型、到达奖励和碰撞惩罚。构型项用三条有向边相对标称三角形的偏差均方根。

带障碍阶段还计算三项连续惩罚。跟随车相对仿射参考的误差超过 0.5 m 时按超出量扣分。用三台领导车的实测平面速度向前外推 0.5 s，经仿射映射得到四台跟随车的预测位置，预测净距低于 0.7 m 时扣分。实际车体与障碍物表面间距进入 0.5 m 预警区时扣除反距离代价。各项权重集中在任务的 `config.py`，TensorBoard 的 `reward/` 下可查看分项均值。奖励权重变化后加载旧权重会创建新的日志曲线。

## 工程目录

| 目录 | 内容 |
| --- | --- |
| `scripts/` | 训练、评估、手动驾驶与策略回放入口 |
| `configs/experiments/` | 可复用的任务、训练和评估配置 |
| `src/robot_rl/tasks/formation_navigation/` | Gymnasium 接口、任务配置、奖励和观测 |
| `src/robot_rl/sim/`、`maps/`、`robots/`、`controllers/` | PyBullet 世界、场景布局、Ranger 车体和跟随控制 |
| `src/robot_rl/training/` | 训练流程、策略网络、评估与日志 |
| `src/robot_rl/visualization/` | 回放轨迹记录和绘图 |
| `src/robot_rl/assets/ranger/` | URDF 和网格 |
| `tests/` | 奖励和环境回归测试 |
| `outputs/` | 运行时生成的配置快照、日志、模型和评估报告 |
