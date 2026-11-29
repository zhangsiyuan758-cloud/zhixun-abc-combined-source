# 三任务工业预测 Harness（镜像 v5 / abc-combined）

本仓库对应参赛镜像 `zhixun-abc:0.4.2-abc-combined`，一个 Linux/amd64 镜像同时承接：

- **A** 六类气体识别（1-128 项传感器特征）
- **B** 轴承剩余寿命预测（双通道振动 34 项特征，分钟）
- **C** 涡扇发动机剩余寿命预测（3 项设置 + 21 项传感器，循环）

三项任务都从平台下发的父检查点续训，镜像内**不携带任何预训练权重**，运行期不访问外部网络。

| 项 | 值 |
| --- | --- |
| 官方 Harness SDK | `1.0.5`（`bb5c6160…305e6`） |
| 运行时依赖 | `numpy==2.5.5`、`swanlab==0.10.6`（离线记录） |
| 镜像入口 | `/app/harness.py` |
| 分发逻辑 | `/app/contest_submission.py` |
| 归档 | 81.9 MiB（`docker save` 未压缩 tar） |
| SHA-256 | `b9b5d5bbe1a50cf33ce278d47d0a68c5873f18f437148f0e2d96131dcdef64f7` |

## 目录

```
app/
├── contest_submission.py   # 按 dataset_key 分发，隔离三套 baselines 的 sys.path
├── harness.py              # SDK CLI 入口
├── a/                      # 气体识别
│   ├── contest_submission.py
│   └── baselines/          # model / train / predict / data / ethanol_ethylene / response_shape
├── b/                      # 轴承 RUL
│   ├── contest_submission.py
│   └── baselines/          # rul / curve / calibration / anchor / stages / harmonics / rollback …
└── c/
    └── contest_submission.py  # 自包含实现（双轨选模 + 上限推理）
```

三个子模块各自带 `baselines` 包，同名会冲突，所以分发器每次只把对应子目录放进
`sys.path` 首位，并清掉已加载的 `baselines.*`。一个进程只服务一个数据集。

## 公开验证结果

镜像 5 的归档验证、逐轮续训和本地复跑结果见 [训练与验证记录](TRAINING-RECORD.md)。

以下均在官方公开投影上取得。

| 题目 | 随包基线 | 本镜像 | 说明 |
| --- | ---: | ---: | --- |
| A · Macro-F1 | 0.714030 | **0.9063** | 顺序前缀回放，全量 1,244 行池化 |
| A · 乙醛召回 | 0.000 | **0.917** | 109 条乙醛样本 |
| B · RMSE（分钟） | 681.160 | **425.391** | 1,679 条公开验证快照 |
| C · RMSE（循环） | 52.8686 | **46.1248** | 本地复跑，23,049 条公开验证样本 |

A 的逐类召回：乙醛 0.917、丙酮 0.992、氨 1.000、乙醇 0.957、乙烯 0.916、甲苯 1.000（仅 5 条）。
两种回放策略的池化分数：`standard` 0.8937、`budgeted_drift` 0.9063。

B 的逐轴承 RMSE（分钟）：

| 轴承 | 快照数 | 官方初始父模型 | 本镜像 |
| --- | ---: | ---: | ---: |
| Bearing1_4 | 122 | 241.98 | 586.75 |
| Bearing2_4 | 42 | 390.82 | 663.09 |
| Bearing3_4 | 1,515 | 710.81 | 400.79 |

合并 RMSE 425.391 优于父模型，但两根短寿命轴承仍高估约 554 / 601 分钟。这是 B 包最弱阶段的已知来源，未在提交中掩盖。

## 设计要点

| 决策 | 依据 |
| --- | --- |
| A 用 Adam 步预算而非固定 epoch | 漂移阶段长度不同，按 324 步上限控制训练量；一轮最多 20 epoch，按验证 Macro-F1 选 epoch |
| A 引入形状边界与类别平衡 | 乙醛类召回为 0，边界 `-0.25` 把该类判定线放宽；四项保持率守卫拒绝退化候选 |
| B 第三轮只做输出端条件偏差校准 | 保留父网络与 Adam 状态，校准在训练轴承上交叉拟合，逐根守卫要求多数根改善且单根退化 ≤1% |
| B 保留回退通道 | 当父模型本身已劣于历史部署产物时，允许恢复完整模型与优化器状态 |
| C 预声明两条续训分支 | `short` 16 epoch / `medium` 24 epoch；部署口径三门槛（RMSE 50.30、NASA 160,000、高估占比 0.57） |
| 决策输出预算压缩 | 输出 token 上限不足 48 时改用编号选项菜单，一次选择即完成决策，降低 Token 成本 |
| SwanLab 离线记录 | 每轮一个 offline run，日志落 `$CONTEST_WORK/swanlab-logs`，赛后 `swanlab sync` 回放 |
| 父检查点完整性 | 按平台清单解析文件并核对 SHA-256 |

## 构建

从赛事平台取得 SDK 并校验摘要：

```
sdk/contest-harness-sdk-1.0.5.tar.gz
sha256 bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6
```

```shell
docker build --platform linux/amd64 -t zhixun-abc:0.4.2-abc-combined .
docker run --rm --network none zhixun-abc:0.4.2-abc-combined describe
docker save -o harness-zhixun-abc-0.4.2-abc-combined-amd64.tar zhixun-abc:0.4.2-abc-combined
```

## 复现与核对

源文件摘要清单见 [evidence/source-sha256.json](evidence/source-sha256.json)，覆盖 `app/` 下全部 31 个文件，可直接复算：

```shell
python - <<'PY'
import hashlib, json, pathlib
manifest = json.loads(pathlib.Path("evidence/source-sha256.json").read_text())
bad = [p for p, d in manifest["files"].items()
       if hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() != d]
print("mismatch:", bad or "none")
PY
```

## 声明

- 提交表单声明的基础模型为 `Qwen/Qwen3.8-27B`，处于"参数量不超过 27B"的限制内。
- 基础模型参与选择当轮续训方案与产物；独立预测入口加载选中的工业模型产物，对评测样本执行数值推理。
- 三项任务均从平台下发的父检查点续训，训练只用当轮官方训练集，验证集用于选模与评分，不使用隐藏测试标签。
- 数据来源：UCI Gas Sensor Array Drift（#224）、XJTU-SY 轴承全寿命记录、NASA C-MAPSS。
  新增部分为本队的轮次适配器、候选配置、分组诊断与延迟反馈回放。
