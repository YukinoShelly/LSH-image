# LSH 图像检索开发手册 v3.0

项目提供两条检索路径。离线实验用 PySpark RDD 建索引、批量查询和统计成本，在线服务用 Flask 加载已导出的只读索引。两者复用相同的特征处理、超平面和分带函数。

首次运行可从 [README](../README.md) 的固定样例开始。准备真实图库时，先阅读[数据说明](../data_prep/download.md)和[路径约定](路径约定.md)。推导、参数选择和性能分析见[算法设计](algorithm-design.md)。

## 1. 评测目标

Holidays 测试图像检索。给定一张查询图，系统排除自身，返回按相似度排列的 Top-k 图片。Copydays 测试近重复检测，目标是在压缩、裁剪或其他变换后识别对应的原图。

| 指标 | 实验目标 |
| --- | --- |
| mAP 损失 | 同一批查询上，暴力全排序 mAP 减去近似检索重排后的 mAP，差值不超过 0.01 |
| Recall@100 | 覆盖同一特征下暴力余弦前 100 名的比例至少为 95% |
| 原始候选率 | 图库不少于 5 万张时，平均去重候选数不超过库规模的 5% |
| 单探针理论预测 | 对比标注正例召回和候选率，目标相对误差不超过 10% |
| Copydays | 官方 crop、jpeg 组在精确率至少为 95% 时召回率达到 90%，strong 组单列 |

这些数值是评测目标。[M 档多探针结果](../results/metrics_e03.csv)中，128 带、每带 10 位、每带 2 个额外探针的 mAP 损失为 0.0010，Recall@100 为 94.26%，原始候选率为 32.30%。[签名筛选](../results/e03_angular.csv)可以减少余弦计算，但每次查询仍需扫描全部压缩签名。Copydays 的官方 crop、jpeg 组尚无实测数据。

## 2. 数据流

```mermaid
flowchart TD
    A["原始图像"] --> B["按数据集打包 Parquet"]
    B --> C["深度特征"]
    B --> H["pHash"]
    C --> D["PCA 白化与 L2 归一化"]
    D --> E["SimHash 或 MinHash 分带"]
    H --> F["多索引哈希"]
    E --> G["按桶键分区"]
    F --> G
    G --> I["批量查询、去重与精确重排"]
    G --> J["桶内配对、校验与连通分量"]
    D --> K["导出 SimHash 图库"]
    K --> L["Flask 查询"]
    I --> M["检索指标与 Spark 计数器"]
    J --> M
    C --> N["Copydays 变体匹配与局部几何校验"]
    H --> N
```

建桶和全库签名筛选共用同一组 SimHash 超平面。在线服务在本地读取图库向量和图片资源，无需为每个 HTTP 请求创建 Spark 作业。

## 3. Web 服务

[demo/app.py](../demo/app.py) 通过 `create_app(provider=..., catalog=...)` 注入检索器和资源目录。[检索协议](../demo/providers/interfaces.py)中的 `QueryImage` 描述查询，`SearchOutcome` 包含状态、结果来源和有序的 `RankedHit`。

| 场景 | `status` | `source` |
| --- | --- | --- |
| 内置样例查询，包括空结果样例 | `ready` | `fixture` |
| 固定样例模式收到其他合法图片 | `algorithm_pending` | `none` |
| 真实图库检索完成，包括零匹配 | `ready` | `lsh` |

客户端按服务端顺序显示结果。`null` 表示该项未计算。请求格式、图片大小限制和错误码见 [API 文档](../demo/contract/api_contract.md)。

## 4. 运行环境

Python 依赖见 [requirements.txt](../requirements.txt)。Spark 实验使用 PySpark 3.5.x 和 OpenJDK 17，单机 Standalone 配置 1 个 Master、2 个 Worker。E12 的 Hadoop 1.2.1 对照另外使用 JDK 8。安装与检查步骤见[环境与集群部署](环境与集群部署.md)。

`conf/config.yaml` 定义档位、模型、分带参数、分区数和随机种子。`conf/spark.yaml` 定义 Master、Executor、内存和日志选项。默认随机种子为 `20240601`，具体哈希参数通过 `derive_seed` 派生，实验表中的 `seed` 可能是派生值。

## 5. 数据

### 5.1 档位

| 档位 | 数据 | 用途 |
| --- | --- | --- |
| MINI | 74 张 Holidays、1,520 张 Caltech-256 | 小规模消融和 MLlib 对照 |
| S | 1,491 张 Holidays、30,607 张 Caltech-256，共 32,098 张 | 选型、参数扫描和 Spark 实验 |
| M | S 加 25,000 张 MIRFLICKR，共 57,098 张 | 较大图库检索 |
| L | M 加 COCO train2017 | 可选扩展，未列入现有实测 |
| XL | 由 S 档生成的合成向量 | 规模和重排成本 |

Copydays 独立打包。E7 在 157 张原图和 1,520 张 Caltech 干扰图中查找 229 个官方 strong 变体，以及本地生成的裁剪和 JPEG 对照图各 471 张。复现上表的 S/M 档时，运行 `pack_parquet` 不传 `--copydays`。

### 5.2 预处理与 ID

[打包脚本](../data_prep/pack_parquet.py)按 EXIF 转正并转为 RGB。短边超过 256 像素时等比缩小，随后编码为 JPEG。Holidays 优先读取 `groundtruth.json`，缺少标注时用文件名前四位确定组号，第五、六位为 `00` 的图作为查询。干扰图的 `group` 为 −1。

图片 ID 为 `前缀 × 10⁷ + 数据集内序号`。Holidays、Caltech-256、Copydays、MIRFLICKR、COCO 的前缀依次为 1、2、3、4、5。打包范围变化后需一起更新 ID 清单、标注、特征和索引。

### 5.3 合成特征

[合成脚本](../data_prep/synth_features.py)按原图 ID 派生随机流，生成 `L2(x + σε)`。`ε` 服从标准多元正态分布，`σ` 在 [0.3, 0.5] 均匀采样。每条真实向量至多生成 5 条副本，ID 前缀为 9。受此上限约束，S 档可生成 [160,490 条](../results/synth_xl_report.json)，低于原定的 100 万条。合成数据没有检索标注，仅用于成本分析。

## 6. 图像特征

### 6.1 模型

| `--model` | 提取方式 | 输出维度 |
| --- | --- | ---: |
| `dinov2` | DINOv2 ViT-S/14，使用本地 `DINOV2_REPO` 和预训练权重 | 384 |
| `resnet50` | torchvision ResNet-50，最后一层卷积特征做 GeM 池化，p = 3 | 2,048 |
| `clip` | 通过 `open_clip` 加载 ViT-B/32 | 512 |

DINOv2 是默认模型。复现 CLIP 对照时还需安装 `open_clip_torch`。`features.extract` 支持单进程、`--workers` 多进程和 `--spark <master>` 三种方式。多进程和 Spark 两种方式互斥。`--threads-per-task` 控制每个任务的推理线程数。

### 6.2 白化

[features/whiten.py](../features/whiten.py) 只使用 `group = -1` 且来源属于 `feature.train_datasets` 的图片拟合均值和投影矩阵。S 档用 Caltech-256，复现 M 档时在配置副本中设 `train_datasets: [caltech256, mirflickr]`，通过 `--config` 传入。查询和图库必须共用同一份白化参数。

### 6.3 特征消融

[正式档位](../results/metrics_e01.csv)分别记录单尺度、白化、查询端四方向和 αQE。四方向按每张库图的最高相似度排序。αQE 取前三个非自身近邻，按非负余弦的三次方加权，与原查询相加后归一化。三尺度特征仅在 [MINI](../results/e01_ablation_mini.csv) 上对照。

### 6.4 感知哈希

[features/phash.py](../features/phash.py) 将图片转为 32 × 32 灰度图，执行二维 DCT，取左上角 8 × 8 系数与中位数比较，得到 64 位哈希。Parquet 使用带符号的 `int64` 保存位模式。

## 7. 候选生成

| 方式 | 参数与行为 |
| --- | --- |
| SimHash | 默认 128 带，每带 10 位。查询端可为每带增加 0、1 或 2 个单比特翻转探针 |
| 压缩签名筛选 | 默认 1,280 位签名，扫描全部签名，保留汉明距离不超过 576 的图片 |
| MinHash | 正负分量拆分后按总量 1,000 量化，默认 128 个哈希，分 32 带，每带 4 行 |
| pHash 多索引 | 切成 8 段，每段 8 位。保留完整桶时，汉明距离不超过 7 的图片至少有一段相同 |

查询阶段按图片 ID 去重。SimHash 和 MinHash 候选按精确余弦降序排列，pHash 候选按汉明距离升序排列。多探针与压缩签名筛选的成本需分别统计。

## 8. Spark 流水线

| 步骤 | 实现 |
| --- | --- |
| 8.1 特征提取 | `features.extract` 的 Spark 路径在分区内批量推理 |
| 8.2 白化拟合 | `mapPartitions` 统计样本数、向量和与二阶矩，`treeReduce` 汇总，在 Driver 做特征分解 |
| 8.3 建桶 | `pipeline.build_index` 将签名转换为 `(band_key, id)`，按键分区并缓存索引 |
| 8.4 多探针 | 查询端按投影绝对值选翻转位，索引端不增加桶条目 |
| 8.5 批量查询 | `pipeline.query_batch` 以相同分区器连接查询键和桶，排除自身并对 `(qid, id)` 去重。通过广播或连接取得特征，合并各分区 Top-k |
| 8.6 MinHash | 各分区使用同一组哈希系数，签名按固定行数分带 |
| 8.7 桶内自连接 | `pipeline.near_dup` 支持完整配对、跳过大桶、按签名细分大桶，校验后生成边 |
| 8.8 连通分量 | `pipeline.connected_components` 通过双向边传播最小 ID，默认每 5 轮做一次检查点，直至标签稳定或到达轮数上限 |
| 8.9 计量 | `eval.spark_metrics` 记录作业前后计数器差值，统一指标写入 `metrics_<exp>.csv`，额外计数写入 `spark_metrics_<exp>.json` |

## 9. 评测口径

- **E1** 对人工标注的正例评分。AP 为各正例命中位置的精确率之和除以该查询的全部正例数，漏检贡献为零。mAP 对查询取算术平均。E1 的 `recall_at_100` 衡量前 100 名中的标注正例覆盖率。
- **E2** 的 `recall` 计算每个查询的标注正例进入候选集的比例，再对查询取平均。理论模型使用 `pos_cos` 中的所有正例对，正例较多的查询权重相应较大。
- **E3** 的 `recall_at_100` 比较重排前 100 名与同特征暴力前 100 名的集合重合率。`map_loss` 同时包含截断和候选漏检的影响，`notes` 中的 `oracle_at_k` 记录暴力截断基线。
- **E7** 按变换类型统计精确率、召回率和 F1。候选集外的真实匹配计入漏检。几何校验另测移除正确原图后的误认次数。

## 10. 实验索引

各实验从仓库根目录以 `python -m experiments.<模块名>` 运行。具体参数可用 `--help` 查看。

| 实验 | 模块 | 数据与结果 |
| --- | --- | --- |
| E1 特征选型与消融 | `e01_feature` | [模型选型](../results/e01_feature_selection.csv)、[S/M 消融](../results/metrics_e01.csv) |
| E2 参数扫描 | `e02_simhash_params`、`e02_measured`、`e02_probe_grid` | [理论网格](../results/params_grid_s.csv)、[Spark 实测](../results/e02_measured_s.csv)、多探针 [S](../results/e02_probe_grid_s.csv) 和 [M](../results/e02_probe_grid_m.csv) |
| E3 端到端检索 | `e03_end_to_end`、`e03_binary_filter`、`e03_angular`、`e03_angular_spark` | [分带](../results/metrics_e03.csv)、[二次筛选](../results/e03_binary_filter.csv)、[签名扫描](../results/e03_angular.csv)、[Spark 对照](../results/e03_angular_spark.csv) |
| E4 规模 | `e04_scale` | [真实 S 档和合成子集](../results/e04_scale_s.csv) |
| E5 并行度 | `e05_parallelism` | [分区数与 Worker 数](../results/e05_parallelism_s.csv) |
| E6 相似度比较 | `e06_minhash_vs_simhash` | [广义 Jaccard 与余弦](../results/e06_comparison_s.csv) |
| E7 近重复 | `e07_neardup`、`e07_geometry` | [阈值扫描](../results/e07_pr_copydays.csv)、[最佳 F1](../results/e07_summary_copydays.csv)、[几何校验](../results/e07_geometry.csv) |
| E8 桶倾斜 | `e08_skew` | [桶大小](../results/e08_bucket_tail_s.csv)、[配对成本和召回](../results/e08_skew_s.csv) |
| E9 稳定性 | `e09_stability` | [五组随机种子](../results/e09_stability_s.csv) |
| E10 重排 | `e10_rerank_mode` | [广播与连接](../results/e10_rerank_s.csv) |
| E11 连通分量 | `e11_cc` | [阈值、簇纯度与迭代轮数](../results/e11_cc_s.csv) |
| E12 建桶 | `e12_mapreduce` | [Spark 与 Hadoop](../results/e12_mapreduce_s.csv) |
| E13 MLlib | `e13_mllib` | [MINI 上的距离和召回](../results/e13_mllib_mini.csv) |

## 11. 复现 S 档检索

先按[数据准备说明](../data_prep/download.md)将 Holidays 和 Caltech-256 打包到 `data/full`，并按 [README](../README.md) 设置 `DINOV2_REPO` 和 `TORCH_HOME`。以下命令使用 Bash。

```bash
export LSH_DATA_ROOT="$PWD/data/full"
export LSH_FEATURES_DIR="$LSH_DATA_ROOT/features"
export LSH_RESULTS_ROOT="$LSH_DATA_ROOT/results/s"
mkdir -p "$LSH_FEATURES_DIR" "$LSH_RESULTS_ROOT"

python -m features.extract --model dinov2 --tier S \
  --parquet "$LSH_DATA_ROOT/parquet/holidays" "$LSH_DATA_ROOT/parquet/caltech256" \
  --out "$LSH_FEATURES_DIR" --batch-size 24
python -m features.whiten --tier S --local
python -m eval.brute_force --tier S --features "$LSH_FEATURES_DIR/white_dinov2_s.parquet" \
  --ground-truth "$LSH_DATA_ROOT/gt_S.parquet" --out "$LSH_RESULTS_ROOT"
python -m experiments.e02_simhash_params --tier S \
  --gt "$LSH_RESULTS_ROOT/gt_topk_s.npz" --out "$LSH_RESULTS_ROOT"
```

若已部署 Standalone，可以将白化命令中的 `--local` 改为 `--spark`。下面用本地 Spark 比较三组探针配置。E3 的 `--workers` 只记录运行环境，资源分配由 Spark 配置决定。

```bash
python -m experiments.e02_measured --tier S --local \
  --positives "$LSH_DATA_ROOT/gt_holidays.json"
python -m experiments.e03_end_to_end --tier S --local --workers 1 \
  --grid '128:10:0,128:10:1,128:10:2'
```

## 12. 在线验证

在第 11 节的环境中导出图库。目标目录必须尚未创建。`--measure-recall` 会额外计算暴力检索结果，测量查询延迟时应关闭。

```bash
python -m demo.export_gallery --tier S --out "$LSH_DATA_ROOT/index" \
  --example-ids 10000000 10000179
python -m demo.app --provider lsh --index-dir "$LSH_DATA_ROOT/index" \
  --results-dir results --measure-recall
```

打开[本地页面](http://127.0.0.1:5000/)，选择同一张样例，比较不同探针数及签名筛选下的候选数与召回率。`--results-dir results` 展示仓库已有实验表。若需显示刚生成的记录，改为 `--results-dir "$LSH_RESULTS_ROOT"`。测试命令见[贡献指南](../AGENTS.md)。

## 13. 算法模块索引

以下编号对应代码注释和实验记录中的模块标记。

| 编号 | 文件 | 主要接口 |
| --- | --- | --- |
| A-1 | [simhash.py](../lsh/simhash.py) | `make_hyperplanes`、`project`、`sign_batch` |
| A-2 | [banding.py](../lsh/banding.py)、[multiprobe.py](../lsh/multiprobe.py) | `band_keys`、`minhash_band_keys`、`probe_keys` |
| A-3 | [params.py](../lsh/params.py) | `p_simhash`、`p_cand`、`predict_recall`、`predict_cand_rate`、`choose_params` |
| A-4 | [minhash.py](../lsh/minhash.py) | `to_multiset_counts`、`minhash_signature`、`generalized_jaccard` |
| A-5 | [mih.py](../lsh/mih.py) | `bit_sample_keys`、`mih_keys`、`hamming` |
| A-6 | [brute_force.py](../eval/brute_force.py) | 暴力余弦、可选的 FAISS 校验与广义 Jaccard 对照 |
| A-7 | [metrics.py](../eval/metrics.py) | `average_precision`、`mean_ap`、`recall_at_k`、`candidate_rate`、`pr_curve`、`mean_std` |

## 14. 分布式模块索引

| 编号 | 文件 | 用途 |
| --- | --- | --- |
| B-1 | [config.py](../common/config.py)、[spark_session.py](../common/spark_session.py) | 配置读取、创建上下文、分发代码 |
| B-2 | [whiten.py](../features/whiten.py) | 白化拟合和向量变换 |
| B-3 | [build_index.py](../pipeline/build_index.py) | 建桶、分区、桶大小统计 |
| B-4 | [query_batch.py](../pipeline/query_batch.py) | 批量查询、重排和 Top-k 合并 |
| B-5 | [near_dup.py](../pipeline/near_dup.py) | 桶内配对和边校验 |
| B-6 | [connected_components.py](../pipeline/connected_components.py) | 最小标签传播 |
| B-7 | [spark_metrics.py](../eval/spark_metrics.py) | Stage、Shuffle 和任务计数 |
| B-8 | [synth_features.py](../data_prep/synth_features.py) | 大规模性能测试数据 |

## 15. 数据和演示模块索引

| 编号 | 文件 | 用途 |
| --- | --- | --- |
| C-1 | [download.md](../data_prep/download.md) | 数据来源、校验和与解压 |
| C-2 | [pack_parquet.py](../data_prep/pack_parquet.py) | 图像分片、标注和缩略图 |
| C-3 | [extract.py](../features/extract.py) | 模型与特征提取 |
| C-4 | [phash.py](../features/phash.py) | 感知哈希 |
| C-5 | [export_gallery.py](../demo/export_gallery.py)、[export_index.py](../demo/export_index.py) | 导出两种只读索引 |
| C-6 | [app.py](../demo/app.py)、[providers/](../demo/providers/) | 检索器、图对、实验记录 |
| C-7 | [make_figs.py](../figures/make_figs.py) | 从 CSV 生成报告插图 |

## 16. 数据格式与接口

### 16.1 图像 Parquet

| 列 | 类型 | 含义 |
| --- | --- | --- |
| `id` | int64 | 全局图片 ID |
| `src` | string | 数据集名 |
| `group` | int32 | 标注组号，干扰图为 −1 |
| `is_query` | bool | 查询标记 |
| `attack` | string | Copydays 变换类型，原图或无变换时为空 |
| `bytes` | binary | 预处理后的 JPEG 图像 |

### 16.2 特征与白化参数

- `raw_<model>_<tier>.parquet` 和 `white_<model>_<tier>.parquet` 均含 `id: int64` 与 `vec: array<float32>`。白化向量已做 L2 归一化。
- `whiten_params.npz` 含 `mu`、`P`、`eigenvalues`、`train_rows` 和 `train_ids_sha256`。
- `phash_<tier>.parquet` 含 `id: int64` 和 `h64: int64`。

### 16.3 算法接口

`lsh/` 只依赖 NumPy 和标准库。对 `N × D` 特征矩阵，SimHash 的投影矩阵形状为 `D × (b·r)`，输出投影形状为 `N × (b·r)`，分带码为 `N × b` 的 `int64` 数组。索引和查询使用相同的超平面。接口检查见 [test_algo_contract.py](../tests/test_algo_contract.py)。

### 16.4 暴力检索基线

`gt_topk_<tier>.npz` 保存以下数组。Q 为查询数，K 默认为 100。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `qids` | int64[Q] | 查询 ID |
| `topk_ids` | int64[Q, K] | 去掉查询自身后按分数降序排列的库图 ID |
| `topk_scores` | float32[Q, K] | 与 ID 一一对应的余弦分数 |
| `pos_cos` | float32[] | 查询和全部标注正例之间的余弦 |
| `all_cos_sample` | float32[] | 查询和随机采样库图之间的余弦 |

### 16.5 统一实验 CSV 表头

```text
exp, tier, algo, feature, b, r, m, k_sig, seed, n_parts, workers,
brute_map, lsh_map, map_loss, recall_at_100, cand_rate,
pred_recall, pred_cand_rate, stage_time_s, shuffle_read_bytes, shuffle_write_bytes, notes
```

统一指标表按上述顺序单行写入表头。没有测量或不适用的列留空。参数网格、P-R 曲线和性能专项实验保留各自的列定义。

### 16.6 HTTP 接口

请求与响应字段见 [API 文档](../demo/contract/api_contract.md)，索引文件、检索器注入和浏览器测试见[接入说明](../demo/contract/provider_integration.md)。
