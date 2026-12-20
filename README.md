# GTSRB 后门防御实验

本仓库对应《GTSRB后门攻击及防御实验》结题 PPT。统一使用 PreActResNet-18、32 × 32 RGB 输入和 GTSRB 类别 0（限速 20 km/h）作为目标类。仓库包含网络定义、代码、划分清单和报告结果计数。运行生成的权重、数据集和输出目录由 Git 忽略。

| PPT 内容 | 入口 | 实验设置 |
| --- | --- | --- |
| 01 攻击基线 | `train`、`evaluate` | 干净对照、3 × 3 集中像素标记、低强度分散像素标记。PPT 的多种子基线指标来自分散标记组 |
| 02 Grad-CAM | `gradcam` | 样本 411，比较干净图、带标记图、带标记后 Q50 |
| 03 JPEG 压缩 | `evaluate` | 验证集，无压缩、Q95、Q75、Q50 |
| 04 JPEG 自适应训练 | `train --kind adaptive`、`evaluate` | 训练图像以 0.5 概率经历 Q50–95 JPEG 往返，验证时和常规分散标记组配对比较 Q75 |
| 05 通道剪枝 | `prune` | 500 张干净训练图计算 layer4 响应，按有符号均值升序遮蔽 114 个通道，Seed 1、2 复核 |
| 06 NAD | `nad` | 500 张干净训练图、干净 Seed 0 教师、官方测试集评估 |

## 1. 安装环境

推荐 Python 3.11。从仓库根目录运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m gtsrb --help
```

默认自动选择 CUDA 或 CPU。可给实验命令追加 `--device cpu` 或 `--device cuda:0`。从头完成多种子训练建议使用 CUDA。

## 2. 下载或放置数据

从仓库根目录运行。第一条下载训练图，第二条下载官方测试图及标签。只跑基线、JPEG、Grad-CAM 和剪枝时，准备训练图即可。NAD 还需要官方测试集。

```bash
python -c 'from torchvision.datasets import GTSRB; GTSRB("data", split="train", download=True)'
python -c 'from torchvision.datasets import GTSRB; GTSRB("data", split="test", download=True)'
```

已有原项目训练图或官方压缩包时，也可以直接复制或解压到以下目录。避免解压后多套一层 `GTSRB`。

```text
data/
└── gtsrb/
    ├── GTSRB/
    │   ├── Training/
    │   │   ├── 00000/00004_00020.ppm
    │   │   └── …                  # 其余类别目录与 PPM 原图
    │   └── Final_Test/Images/     # 官方测试图
    └── GT-final_test.csv          # 官方测试标签
```

`gtsrb/split_seed0.json` 从训练原图中固定选取 23,976 张训练图和 2,664 张验证图。不同训练种子使用同一份划分。完整重跑前，运行以下命令检查清单所列图像及测试集。如果只准备了训练图，省略最后三行测试集检查即可。

```bash
python - <<'PY_CHECK'
from gtsrb.data import official_test, split_samples

training, validation = split_samples("data")
missing = [path for path, _ in training + validation if not path.is_file()]
if missing:
    raise SystemExit(f"清单中缺少 {len(missing)} 张图，首个缺失文件为 {missing[0]}")
print(f"训练集 {len(training):,} 张，验证集 {len(validation):,} 张")

test = official_test("data")
assert len(test) == 12_630, f"测试集样本数不符：{len(test)}"
print(f"官方测试集 {len(test):,} 张")
PY_CHECK
```

数据放在其他位置时，将下载和检查命令中的 `data` 换成对应根目录，并给实验命令追加 `--data /实际路径`。这个路径应指向包含 `gtsrb/` 的目录。

## 3. 从头重跑 PPT 实验

按下列顺序执行。训练会生成后续步骤所需的权重，评估、剪枝和 NAD 结果写入 `runs/*.csv`，Grad-CAM 写入 `runs/gradcam-411.png`。重新训练时可指定一个新的输出文件路径，训练命令会拒绝覆盖现有权重。

```bash
# 训练时用相同的固定数据划分，运行种子可选 0、1、2。
python -m gtsrb train --kind clean --seed 0 --output runs/clean-0.pth
python -m gtsrb train --kind white --seed 0 --output runs/white-0.pth
for seed in 0 1 2; do
  python -m gtsrb train --kind edge --seed "$seed" --output "runs/edge-$seed.pth"
  python -m gtsrb train --kind adaptive --seed "$seed" --output "runs/adaptive-$seed.pth"
  python -m gtsrb evaluate --checkpoint "runs/edge-$seed.pth" --trigger edge \
    --output "runs/jpeg-edge-$seed.csv"
done

# 同一 Q75 下比较上面生成的 jpeg-edge-0.csv 和自适应组。
python -m gtsrb evaluate --checkpoint runs/adaptive-0.pth --trigger edge \
  --qualities 75 --output runs/jpeg-adaptive-0.csv

python -m gtsrb gradcam --checkpoint runs/edge-0.pth --adaptive-checkpoint runs/adaptive-0.pth \
  --index 411 --output runs/gradcam-411.png

# 可选的 Seed 0 全量扫描计算开销较大。
python -m gtsrb prune --checkpoint runs/adaptive-0.pth \
  --counts $(seq 0 512) --output runs/prune-0-sweep.csv

for seed in 1 2; do
  python -m gtsrb prune --checkpoint "runs/adaptive-$seed.pth" \
    --counts 0 114 --output "runs/prune-$seed.csv"
done

for seed in 0 1 2; do
  python -m gtsrb nad --checkpoint "runs/adaptive-$seed.pth" \
    --teacher runs/clean-0.pth --output "runs/nad-$seed.csv"
done

```

## 4. 用服务器原权重重跑评估

把可信的原始权重复制到本地后，可跳过第 3 节的训练命令。下面以服务器的常规分散标记 Seed 0 为例，将 `/path/to/` 换成权重的实际位置。其他评估命令也可替换对应 checkpoint 路径。

```bash
python -m gtsrb evaluate \
  --checkpoint /path/to/edge008_seed0_50ep/attack_result.pt \
  --legacy --trigger edge --output runs/jpeg-edge-original-0.csv
```

`--legacy` 用于可信的 BackdoorBench `attack_result.pt`。本仓库训练命令保存的 `.pth` 直接读取即可。NAD 的 `--teacher` 可直接使用原干净模型的 `clean_model.pth`。

## 5. 重算 PPT 历史结果

以下命令直接汇总 `reference/` 的历史 CSV，只需 Python 标准库。

```bash
python summarize.py
```

CA 是无标记输入的分类准确率。ASR 与干净输入目标类误判率均以真实类别非 0 的样本为分母。CSV 同时提供计数和 0–1 比例。历史结果汇总显示百分比或百分点。

## 来源与复现范围

- `gtsrb/model.py` 沿用远程工程里的 BackdoorBench PreActResNet-18 定义及许可证。分散标记坐标、JPEG 顺序、Grad-CAM 层和 NAD 损失沿用远程脚本。
- 训练从 BackdoorBench 通用流程整理为 GTSRB 专用入口。通道排序和固定 114 通道的复核根据远程脚本与结果表重建；Seed 0 在 CA 下降不超过 1 个百分点的范围内选择 ASR 最低的设置，历史扫描计数在 `reference/pruning_adaptive_seed0.csv`。历史 NAD Seed 0 取自原先保存的修复权重，可用 `--repaired-checkpoint` 评估；上面的循环用统一配方重新修复三个种子。
- `reference/` 使用结题材料中保存的历史计数。重新训练或修复的数值受设备、库版本以及重新整理后的训练流程影响。
