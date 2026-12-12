# 无人机单目深度测距：表征对照与避障判据

无人机单目深度测距的误差分析与设计研究，课程论文项目。仓库内容为实验代码、论文与答辩材料的源文件。

## 目录

```
scripts/
  index_roots.py        按数据根重建帧索引（多个根合并）
  make_v5_split.py      按航段生成训练、验证、测试划分
  pretrain_jepa.py      域内 JEPA 预训练（无动作条件）
  pretrain_jepa_act.py  域内 JEPA 预训练（逐帧动作条件）
  vae12.py              12x12 网格的 VAE 训练
  diag_backbone.py      冻结表征接深度头的训练与评测
  analyze_error.py      误差分层分析（距离、架次、失效帧）
  diag_bias.py          前方距离的带符号偏差
  task_metric.py        避障判据换算（--split held 只算留出集）
paper/
  main.tex              论文源文件（XeLaTeX + ctexart）
  main.pdf              编译产物
  figs/                 配图，结构图与统计图的 spec 在同目录的 dsl/ 与 plot/
  slides/main.tex       答辩幻灯片源文件（beamer）
```

## 数据

AirSim 城市峡谷场景，422 个可用航段。深度由插件直接渲染，单位米，与图像逐像素对齐。

清洗规则：深度有效范围 0.5 至 80 米，帧有效率不低于 50%，保留 48767 帧。
划分按航段进行，不按帧随机划分：训练 375（43271 帧）、验证 14（1641 帧）、测试 15（1685 帧）。

原始数据不在仓库，路径由环境变量 `WM_DATA_ROOT` 指定。
JEPA 的模型定义在另一个代码库，路径由 `WM_CODE_ROOT` 指定。

## 运行

```bash
# 索引与划分
python scripts/index_roots.py --roots <逗号分隔的数据根> --out cache/kept_all_v7.json
python scripts/make_v5_split.py --index cache/kept_all_v7.json \
  --out-split runs/v7_split.json --out-runs runs/pretrain_runs_v7.txt --tag v7

# 域内预训练
python scripts/pretrain_jepa_act.py --steps 4000 --batch 16 --workers 6 \
  --split-file runs/v7_split.json --out runs/jepa_action
python scripts/vae12.py train --out $WM_DATA_ROOT/vae_runs/r12c --size 96 --latent 256 \
  --width 1 --kl 1.0 --epochs 20 --batch 64 \
  --keep-list runs/vae_train_list.txt --val-list runs/vae_val_list.txt

# 冻结表征接深度头，四行同一协议
python scripts/diag_backbone.py --backbone resnet_scratch --epochs 15 \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json --out-name v7_resnet_scratch
python scripts/diag_backbone.py --backbone scratch --epochs 15 \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json --out-name v7_scratch
python scripts/diag_backbone.py --backbone vae12c --epochs 15 \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json --out-name v7_vae12c
python scripts/diag_backbone.py --backbone jepa_action --epochs 15 \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json --out-name v7_jepa_action

# 误差分层、方向偏差、决策换算
python scripts/analyze_error.py --backbone vae12c --run runs/v7_vae12c \
  --split-file runs/v7_split.json
python scripts/diag_bias.py --backbone resnet_scratch --run runs/v7_resnet_scratch \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json
python scripts/task_metric.py --split held --index cache/kept_all_v7.json \
  --split-file runs/v7_split.json
```

每个 run 目录下的产物：`metrics.json`（验证与测试指标）、`head.pt`（深度头与投影层）、
`error_analysis.json`（按距离分档的误差）。

## 结果

四行模型在同一协议下训练同一个解码头，测试集 δ1 与 9 米判据下的识别率：

| 特征提取网络 | 验证 δ1 | 测试 δ1 | 测试 AbsRel | 识别率 |
|---|---|---|---|---|
| ResNet18 随机初始化 | 0.855 | 0.875 | 0.135 | 82.9% |
| ViT 随机初始化 | 0.786 | 0.772 | 0.230 | 87.7% |
| VAE（12x12 网格） | **0.883** | **0.911** | **0.125** | 87.5% |
| JEPA 自监督 | 0.864 | 0.847 | 0.174 | 88.1% |

## 相关仓库

`wm-criterion-sandbox`：判据沙盒原型，Unity 2022.3，复用 WHEELTEC F570 的飞控算法与三维模型。
该仓库为私有，原因是其中包含第三方厂商随硬件提供的资料与模型，不对外分发。
