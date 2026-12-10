# 🐾 Quadruped Lab

基于 **MjLab** 的四足机器人运动控制项目，面向 **Unitree Go2**，支持平地、粗糙地形与 Parkour 的高程图教师训练、深度视觉学生蒸馏、可视化播放和策略导出。

高程图教师以 `proof-loco@ae910b8` 为基准，使用 **SuperMimic 可微世界模型**训练；深度学生参考 `proof-loco@2cc6875`，使用在线 DAgger 蒸馏与 RSSM 循环记忆。

| 阶段 | 任务标识 | 地形 |
| --- | --- | --- |
| 教师预训练 | `Unitree-Go2-SuperMimic-Flat` | 平地 |
| 教师预训练 | `Unitree-Go2-SuperMimic-Rough` | 粗糙地形、阶梯与斜坡 |
| 教师二阶段 | `Unitree-Go2-SuperMimic-Parkour` | 沟壑、攀爬、跨栏、梅花桩等九族地形 |
| 深度学生蒸馏 | `Unitree-Go2-Proof-Distill-Parkour` | 沿用 Parkour 地形与任务配方 |

教师策略使用 10 帧本体历史与当前 162 点高程图；SuperMimic 训练支持 `torch.compile`、CUDA Graph、BF16、Muon＋Adam 和压缩回放。深度学生使用相同本体历史与两帧深度图，通过视觉编码、循环记忆和迟滞门控生成动作。教师网络与任务来源见 [算法与任务说明](agents/README.md)及[任务来源说明](src/tasks/locomotion/go2_supermimic/NOTICE.md)。

## 🚀 快速开始

环境要求：Linux x86_64、Python 3.11；GPU 训练使用兼容 CUDA 13.0 的 NVIDIA 驱动。先按 [安装指南](docs/setup.md) 安装 uv 并加入 PATH，以下命令均在仓库根目录执行。

```bash
bash setup.sh --torch-backend cu130
uv run --no-sync python -B tools/check_install.py --device cuda
```

安装入口按镜像测速结果调用 uv 准备 Python 和项目虚拟环境。CPU 安装与更多选项见 [安装指南](docs/setup.md)；日常运行保留 `--no-sync`，沿用已安装的后端。

## 🧠 教师训练

```bash
# PROOF 教师：普通粗糙地形预训练
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Rough \
  --device cuda:0 --num-envs 4096 --max-iterations 10000
```

平地使用表中对应的 `Flat` 任务。当前 `Rough` 包含原有地形及正反金字塔斜坡，保持在普通地形阶段。环境数与训练轮数按资源和实验目标调整；至少使用 2 个并行环境，网络、续训与导出接口见 [算法与任务说明](agents/README.md)。

普通地形训练后，通过检查点热启动 Parkour 二阶段：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Parkour \
  --resume '<Rough实验目录>/model_10000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 10000
```

`--resume` 默认加载参数并从第 1 轮训练；同阶段接续轮次时添加 `--continue-run True`，`--max-iterations` 表示目标总轮数。Rough 转 Parkour 使用默认热启动方式，入口会切换二阶段奖励、按地形族命令、重置和域随机化配置。

Parkour 默认读取仓库内的 `src/assets/terrains/proof_parkour_17.npz`：10 行 × 20 列，已移除离散障碍，运行时无需 IsaacLab。调整地形参数或重新生成资产的方法见 [二阶段 Parkour](agents/README.md#二阶段-parkour)。

## 👁️ 深度学生蒸馏

使用已训练的 Parkour 教师检查点启动蒸馏：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-Proof-Distill-Parkour \
  --teacher-checkpoint '<Parkour实验目录>/model_10000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 10000
```

教师检查点格式为 `supermimic_proof_teacher_v4`，训练中保持冻结。默认前 500 轮由教师控机进行热身，之后由学生控机、教师提供监督；可通过 `--warmup-iterations` 调整热身轮数。相机以 20 Hz 更新，学生读取间隔 0.1 秒的两帧深度图，裁剪后每帧为 23 × 44 像素。

学生检查点命名为 `student_<轮次>.pt`。从学生检查点接续训练时，保留 `--teacher-checkpoint`，并添加 `--resume '<学生实验目录>/student_5000.pt' --continue-run True`；`--max-iterations` 同样表示目标总轮数。相机、噪声与蒸馏参数见 [学生任务配置](src/config/go2/go2_distill_config.py)和[网络与算法配置](agents/proof_distill/config.py)。

教师与学生的默认产物目录分别为：

- **Flat／Rough**：`logs/supermimic/go2_supermimic/<运行标识>/`
- **Parkour**：`logs/supermimic/go2_supermimic/parkour/<运行标识>/`
- **深度学生**：`logs/proof_distill/go2_parkour_rssm/<运行标识>/`

每次运行保存独立的检查点与 `task_config.json`。完整参数可在对应任务的训练或播放命令后添加 `--help` 查看。

## 🎮 策略播放

将检查点路径替换为实际文件，任务标识决定播放地形；也可将 Rough 权重放到 Parkour 任务中查看：

```bash
# 播放 SuperMimic 策略
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file '<实验目录>/model_1000.pt' --num-envs 1

# 播放 Parkour 策略
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Parkour \
  --checkpoint-file '<Parkour实验目录>/model_10000.pt' --num-envs 20

# 播放深度学生策略
uv run --no-sync python scripts/play.py Unitree-Go2-Proof-Distill-Parkour \
  --checkpoint-file '<学生实验目录>/student_10000.pt' --num-envs 1
```

查看器默认使用 Viser 浏览器界面；本地 MuJoCo 窗口通过 `--viewer native` 显式选择。添加 `--video True` 可将录像保存到实验目录的 `videos/play/`；无检查点的零动作／随机动作录像保存在当前目录的 `videos/play/`。

没有检查点时，可用 `--agent zero --num-envs 1` 查看环境。教师与学生播放均需要保留检查点同目录的 `task_config.json`；学生播放直接恢复学生检查点，无需另行提供教师文件。学生的 Viser 面板提供深度破坏模式切换，用于交互观察视觉异常下的行为。

## 📊 教师离线评估

评估入口支持教师策略的速度跟踪、急停、命令切换与地形通行测试，输出 JSON 原始指标。例如：

```bash
uv run --no-sync python scripts/evaluate.py Unitree-Go2-SuperMimic-Parkour \
  --checkpoints '<Parkour实验目录>/model_10000.pt' \
  --suite traverse --levels 0 3 5 --seeds 0 1 2 \
  --output logs/parkour_evaluation.json
```

`--checkpoints` 可接收多个教师检查点，统一使用第一个检查点同目录的任务配置进行比较；`--levels` 从 0 开始。该入口仅支持表中的三个 SuperMimic 教师任务。

## 📦 策略导出

保留检查点同目录的 `task_config.json`，导出入口根据检查点格式选择教师或学生：

```bash
# 教师：TorchScript、ONNX 与部署元数据
uv run --no-sync python scripts/export.py \
  '<Parkour实验目录>/model_10000.pt' exports/go2_teacher

# 学生：深度编码器、动作网络及合并策略 ONNX 与部署元数据
uv run --no-sync python scripts/export.py \
  '<学生实验目录>/student_10000.pt' exports/go2_student
```

教师导出 `policy.pt`、`policy.onnx` 和 `policy.json`，接收本体历史、高程图和高程遮蔽三个输入；输入布局及关节目标转换见 [策略导出](agents/README.md#策略导出)。学生导出 `depth_encoder.onnx`、`actor.onnx`、合并版 `policy.onnx` 和 `policy.json`，部署时需显式传递循环状态与门状态。两类策略均输出 12 维未缩放动作，同时保留带轮次的导出文件；具体输入、输出与控制元数据以各自的 `policy.json` 为准。

## 项目结构

```text
src/tasks/   # 任务环境、奖励与课程
src/config/  # 机器人与任务配置
src/assets/  # 机器人模型与地形资产
agents/      # SuperMimic 教师算法与 PROOF 深度学生蒸馏
scripts/     # 训练、评估、播放与导出入口
tools/       # 环境安装、检查与离线地形构建
docs/        # 安装与任务用法
```

## 文档与许可

- [算法与任务说明](agents/README.md)：配置、续训、高程输入与导出。
- [Go2 配置](src/config/go2/)：机器人、控制与任务参数。
- [深度学生配置](src/config/go2/go2_distill_config.py)：相机、噪声与蒸馏任务参数。

项目采用 [MIT 许可](LICENSE)；引入的算法与机器人资产遵循各自目录中的许可及来源说明。
