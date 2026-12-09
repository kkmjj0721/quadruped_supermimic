# PROOF 教师与 SuperMimic

本项目以 [proof-loco@ae910b8](https://github.com/syw-robotics/proof-loco/tree/ae910b821d635f04226489df80bdd77d1d7b0b82) 的教师网络和普通地形预训练奖励为基准，使用当前 SuperMimic 世界模型与可微想象更新。算法位于 `agents/supermimic/`，任务观测、奖励和终止位于 `src/tasks/locomotion/go2_supermimic/`，集中参数位于 `src/config/go2/go2_reference_supermimic_config.py`。

这是高程图教师阶段。当前 `Rough` 任务持续使用原有十类地形与新增正反金字塔斜坡，不会在固定轮次切换为 parkour。作者原训练采用 PPO，其迭代数不能直接换算为本项目 SuperMimic 的训练预算。

## 网络与输入

| 对象 | 规格 |
|---|---|
| 本体 | 单帧45维：body角速度3、投影重力3、命令3、关节偏差12、关节速度12、上一步动作12；历史10帧旧到新 |
| 本体编码 | `[128,64]→32`，隐藏层LayerNorm与ELU，前三维用真实同一时刻body线速度监督 |
| 高程 | 当前162点，9×18、x内层，1.7×0.8m、间隔0.1m、前移0.6m，值为`base_z-terrain_z-0.25`并裁到±10 |
| 高程编码 | `[64,32]→32`，隐藏层LayerNorm与ELU，输出tanh后乘回合级二值mask |
| 动作 | 本体latent32＋归一化当前帧45＋高程latent32，共109维，经`[512,256,128]→12` |
| critic | 80维干净特权状态＋162点地图＋43维任务记忆，经`[512,256,128]→1` |
| 世界模型 | 411维输入，三个`Linear→LayerNorm→SiLU`隐藏层，102维输出：97维物理残差／辅助量＋5维安全事件logit；奖励与失败由任务计算 |

外部本体历史保持逐帧布局；策略内部按观测项重排，与作者编码器输入一致。地图不加观测噪声、不堆叠历史、不存入压缩回放，在监督与想象的当前预测位姿处从静态地形重算；世界模型另读取四足净空。普通粗糙地形每次reset有40%概率关闭高程latent；作者名单没有flat，平地家族保持mask=1。critic与世界模型始终看到干净地图。

本体历史与critic完整输入采用作者累计总体方差归一化，分母为`std+0.01`；actor的高程与mask不归一化。Actor本体统计以原历史与镜像历史成对更新；前向单次2B计算后对动作作严格左右等变投影，encode的机身线速度同样投影，其余latent保留原分支。镜像表由任务提供，不假设原机器人动力学严格镜像。两个编码器保留默认初始化，动作与价值主干各Linear采用gain=0.01的正交初始化。SuperMimic继续使用确定性想象动作、真实采集固定高斯探索与原优化排期。

世界模型与独立终止事件头读取77维仿真上下文：原摩擦、质心及编码器偏置16维，加归一化base质量、12肢体质量、逐关节kp/kd/摩擦/armature共61维。该扩展不进入Actor或Critic；Flat/Rough/Parkour统一411维模型输入，支持同构严格热启动。

Critic的43维任务记忆按main表达接触状态、腾空／支撑计时、前前步动作和命令条件，并补充当前奖励使用的上一腾空／支撑时长、首次接触及回合时间。原前一步动作已在80维特权状态中；heading目标转换为相对机身yaw的sin/cos，步态相位不再使用。该输入扩展是本项目针对SuperMimic的适配，当前总宽度285，需使用匹配任务语义的新Critic权重。

真实状态追加任意足绊脚与四条小腿接触的0/1标签；世界模型用未加类别权重的BCEWithLogits监督对应概率。物理量继续按原97维MSE训练。奖励直接读取事件字段：真实端保持官方硬事件计分，想象端使用概率计算期望惩罚，梯度穿过世界模型进入策略。这是本项目SuperMimic适配，不属于官方PPO中的事件预测机制，也不代表真实碰撞已得到改善。

真实回放采用纯均匀FIFO窗口；独立终止事件头使用包含最新步与终止步的一步均匀BCE监督。想象将倾角软失败与机身接触概率取并集，在动作输出后按行梯度范数的中位数裁剪；真实策略推理与部署接口保持原样。施加力矩由qfrc_actuator投影至JOINT_NAMES腿优先序；软限额、PD gain/bias按真实关节到执行器映射同序读取，机械功率与关节速度逐列对应。

Rough/Flat的forward样本比例为0.20，Parkour为0.30；forward样本关闭heading闭环，cmd_wz保持0。共用gyro观测噪声均匀半幅0.10rad/s，角速度跟踪variance为0.10。两阶段追加直行Charbonnier惩罚，|cmd_wz|<0.05启用、delta=0.01、权重−0.5；Parkour cheat阈值仍0.8rad。

默认站姿沿用本项目：机身初始高度0.3米，大腿角0.9、膝角−1.8弧度，髋角左+0.1／右−0.1；本轮未引入PROOF原版高站姿。PD与动作尺度保持原配置；Parkour训练重置的X/Y偏移均为±0.10米、yaw为±0.10弧度，播放时X/Y/yaw偏移统一置零（覆盖加载快照的对应范围）；Z额外抬高仍为0–0.10米。

## 训练、续训与播放

从仓库根目录运行：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Rough \
  --device cuda:0 --num-envs 64 --max-iterations 1000
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file '<实验目录>/model_1000.pt' --num-envs 1
```

训练保留编译、CUDA Graph、BF16、Muon＋Adam、想象／critic微批、frames压缩回放和设备指标汇总。相关CLI参数仍为`--wm-compile`、`--cuda-graph`、`--wm-bf16`、`--actor-bf16`、`--critic-bf16`、`--imag-microbatch`、`--critic-microbatch`、`--replay-history-storage`与`--metric-interval`。CPU执行时显式关闭三个BF16开关。完整参数通过入口`--help`查看。

`--task-config`加载当前教师配置；`--resume`默认热启动，`--continue-run True`接续迭代号。检查点与同目录`task_config.json`共同描述任务；加载不再比较配置全量快照或任务哈希，权重仍严格加载。当前训练格式为`supermimic_proof_teacher_v4`，物理状态151维；Actor、Critic、411维世界模型、独立终止事件头与四套优化器按新格式恢复。旧v3、v2、v1教师与MoE检查点均不兼容，不提供字段或权重迁移。网络形状变化直接由严格加载报错；仅`--reset-critic True`显式重置价值网络并预热策略。

任务名称包含`Unitree-Go2-SuperMimic-Flat/Rough/Parkour`。Rough 权重可在 Flat／Parkour 目标任务播放；目标任务决定地形，跨模式使用目标地图的课程初始化。当前Go2资产、关节顺序、PD、动作尺度、物理随机化、命令采样和地形课程沿用本项目；因此不声称与作者IsaacLab／PhysX轨迹等价。

## 二阶段 Parkour

从原生v4普通粗糙地形权重热启动二阶段；Actor、Critic、世界模型和独立终止事件头形状保持不变，三任务上下文统一89维，保留索引27的可回放地形族号。默认使用去除离散障碍与金字塔上、下坡、包含两列梅花桩的九族地图 `src/assets/terrains/proof_parkour_17.npz`，采用 10 行 × 20 列，无 IsaacLab 运行依赖。

```bash
.venv/bin/python tools/build_proof_parkour_terrain.py --seed 17
.venv/bin/python scripts/train.py Unitree-Go2-SuperMimic-Parkour \
  --resume '<Rough实验目录>/model_10000.pt' --num-envs 4096 --max-iterations 10000
.venv/bin/python scripts/play.py Unitree-Go2-SuperMimic-Parkour \
  --checkpoint-file '<Parkour实验目录>/model_10000.pt' --num-envs 20
```

跨阶段 `--resume` 完整切换为上游二阶段奖励并追加本项目直行Charbonnier项，共24项、按族命令、重置及随机化配置，继承来源算法和站姿；禁止跨阶段 `--continue-run True`，二阶段自身可续训。显式 `--task-config` 可使用普通地形配置，Parkour 入口会切换二阶段配方。`gap/climb/hurdle/stairs_inv_high_straight/stepping_stones` 始终保留高程，其余普通地形以 40% 概率遮蔽；播放统一使用完整高程。日志位于实验目录下的 `parkour/`，按族记录课程等级。质量倍率采用 MjLab 原生对数均匀分布，MuJoCo 接触及质量／惯量映射差异见任务来源说明。

Parkour的`gap`与`stepping_stones`另启用温和掉坑终止：机身世界高度低于起跳台面0.25米时硬终止，想象以0.05米软温度并入失败概率。训练与播放共用该口径，与历史v2评估的提前终止含义不同。

离线构建器默认生成当前九族地形、十级难度，默认输出与训练配置一致的资产路径；支持 `--seed 42 --num-rows 4 --num-cols 6 --output <资产路径>`。训练配置 `terrain.asset_path` 指向自定义资产后（相对路径以项目根目录为基准，也可指定绝对路径），运行时按资产元数据装配布局。参数与几何实现在 `tools/parkour_terrain/`。默认列数依次为金字塔上阶梯1、金字塔下阶梯2、直行上阶梯1、直行下阶梯1、跨栏2、沟壑6、攀爬4、高落差下阶梯1、梅花桩2；九族权重和为1.00，梅花桩占比0.10。沟壑第8–10列的岛屿基准高度偏移为±5cm，第11–13列为±15cm，均相对中央平台独立采样，原有粗糙扰动另行叠加；相邻两岛基准高差上限分别为10cm和30cm。每行难度采样区间为 `[r/10, (r+1)/10)`，L0–L9 覆盖完整难度范围。

第19列为直线梅花桩，第20列为交错梅花桩：相邻纵向桩列沿前进方向错开半个节距（奇偶列分别偏移±四分之一节距），交错后越出地块或与中央平台重叠的候选桩不生成。两列按用户要求从TGI ANYmal方桩重标定到Go2：十级名义桩边长30→20cm、前后基准间隙15→50cm、左右基准间隙15→25cm、单轴位置扰动±2→±5cm、桩顶相对平台高度±1→±6cm；铺满8m时同比缩放边长、间隙与位置扰动。纵向格数按节距取整，中央平台纵向取接近2m且与纵向格数同奇偶的格数；横向排数独立取保证带宽至少2m的最小整数，绕地块中央对称排列，边排不横移，平台与桩带严格等宽。每块统一使用1.5–2.5m深的实体底，碰撞与感知查询同一表面；梅花桩不参与锐边奖励与锐边提取，保留前向命令、始终可见高程和掉坑终止。两列使用独立逐块随机种子；此次列分配调整会重新生成地图，不承诺旧地块几何逐数组不变。这是Go2适配方案，通行率、课程爬升及GPU性能需另行实测。

资产格式仍为v4，保留沟壑分组及梅花桩直线／交错分组所需的 `column_variants`，不再包含虚拟底或独立碰撞真值字段；自定义资产需用当前构建器重新生成。已有快照若指向标准路径会直接读取当前地图，自定义资产路径仍按快照执行。

## 策略导出

训练仅保存`.pt`检查点；播放与评估不导出部署文件。需要部署时单独导出：

```bash
.venv/bin/python scripts/export.py <实验目录>/model_1000.pt <导出目录>
```

TorchScript与ONNX均接收`obs_history[B,450]`、`heightmap[B,162]`和`exteroceptive_mask[B,1]`，输出未缩放动作`actions[B,12]`；关节目标为`default_joint_positions+actions*action_scales`。导出为FP32，并保存原训练精度、历史布局、地图及控制坐标等元数据，格式为`supermimic_proof_teacher_policy_v1`；元数据另记录v4模型、任务镜像表、严格动作/速度投影与成对归一化语义。播放和评估使用同一套输入构造。

## 来源与许可

算法与加速来源见 [SuperMimic来源说明](supermimic/NOTICE.md)，任务、观测和奖励的对应关系见 [Go2任务来源说明](../src/tasks/locomotion/go2_supermimic/NOTICE.md)。短时接口检查不代表策略收敛、论文性能或真机部署已验证。
