# LSH-image

项目以《LSH 图像检索开发手册 v3.0》为总纲。数据集、三类 LSH 算法、Spark RDD 实现路线、实验优先级、验收指标和跨成员接口契约均以手册为准。[阅读完整开发手册](docs/LSH图像检索-开发手册v3.0.md)

一个本地运行的图像检索演示，支持上传图片、按样例检索、切换返回张数和对照近重复图像。Flask 在同一地址提供页面、JSON API 和图片资源。

默认的 `fixture` 模式用于复验固定样例。指定 `--provider lsh --index-dir <索引目录>` 可对上传图片提取特征、查 SimHash 桶并按余弦相似度排序。网页会标明检索来源和图库规模。[导出索引与启动真实检索](demo/contract/provider_integration.md#真实图库检索)

## 本次检索优化

- [签名筛选](http://127.0.0.1:5056/?mode=angular)可与原多探针模式切换。新模式逐条比较全库压缩签名，汉明距离 ≤ 576 的图片才进入余弦精排。M 档默认种子下，精排比例 **2.533%**，Recall@100 为 **99.894%**，mAP@100 为 **0.84995**。每次扫描 57,098 条签名，原多探针的原始候选率目标仍未达成。[五个种子](results/e03_angular.csv) · [Spark 验证](results/e03_angular_spark.csv) · [500 次上传](results/c05_angular_s.csv)
- [局部几何校验](http://127.0.0.1:5056/?view=duplicates&verify=geometry)比较匹配图块的位置。官方强变换中，正确命中从 58 增至 126，误报从 10 降至 1。另将每条查询的原图移除，1,171 次中仍有 40 次误认。[分组对照](results/e07_geometry.csv) · [运行方法](docs/项目现状与待实现功能.md#优化复验)

## 项目状态

以下分工沿用开发手册 v3.0。主分支已合并 [PR #1](https://github.com/YukinoShelly/LSH-image/pull/1)，并接入 S/M 档实测、两种只读索引、Copydays 演示及 E1–E13 的结果。

| 分支 | 成员 | 负责内容 | 状态 |
| --- | --- | --- | --- |
| `main` | — | 开发手册、算法、流水线与演示 | [整体验收与复现](docs/项目现状与待实现功能.md) |
| `feat/algo-eval` | A | `lsh/` 三族纯函数、`eval/` 指标与暴力真值、E2 参数理论与实测 | E2、E3、E6、E9、E13 已有实测 |
| `feat/spark-pipeline` | B | `conf/`、`common/`、分布式白化、Spark 运行参数、`pipeline/` | 已接入建桶、重排、连通分量和代价采集 |
| `feat/data-feature-demo` | C | `data_prep/` 数据打包、`features/` 特征提取与 pHash、`figures/` 图表、E1/E7、演示与报告 | 本地联调通过 |
| `feat/dpp` | — | **已废弃**：按手册 v2.0 完成的一次性原型 | 存档，不合入 |

`feat/dpp` 是 v2.0 时期的原型（LSH 算法原型、数据打包、特征提取、E1、白化），内容已被上面三条分支按 v3.0 契约重写取代。该分支仅为查阅保留，对应提交另有标签 `archive/v2-prototype`；**不要基于它开发，也不要合并进 `main`**。手册 v2.0 已从 `main` 删除。

### 历史选型实测结果（S 档，32,098 张：Holidays 1,491 + Caltech-256 30,607；500 查询 / 991 正例）

| 特征 | mAP |
| --- | --- |
| DINOv2 ViT-S/14（384-d） | 0.8695 |
| CLIP ViT-B/32（512-d） | 0.8388 |
| ResNet-50 + GeM（2048-d） | 0.8043 |
| DINOv2 + PCA 白化（256-d） | 0.8720 |

暴力真值已用 `faiss.IndexFlatIP` 交叉验证（Top-100 重合度 1.0000）；手写 pHash 与 `imagehash.phash` 逐位一致（512/512）。参数网格显示单一 `(b, r)` 无法同时满足召回 ≥ 0.95 与候选率 ≤ 5%，增加探针时也会扩大候选集。详见 [项目现状与待实现功能](docs/项目现状与待实现功能.md)。

### 合并版验收

- [总报告](docs/报告-总报告.md)汇总分工、实验范围与局限。[实验报告 Word](docs/LSH图像检索实验报告.docx)包含 15 页正文与附录。
- 真实 M 档共有 57,098 张图。[Spark 端到端对照](results/metrics_e03.csv)在 128 带、每带 10 位、m=2 时得到 mAP 0.8492、Recall@100 94.26%、候选率 32.30%。
- [额外的二次筛选对照](results/e03_binary_filter.csv)用另一组参数和 4,096 位签名，将 M 档精确重排比例限制在 4.9984%，Recall@100 为 99.306%。原始候选率为 63.12%，仍超过手册的 5% 目标。
- [在线正反例记录](results/integration_checks.json)包含 11 个正常请求、19 个错误请求及按独立标注重算的混淆矩阵。下方的真实演示依赖本地数据，固定样例可从干净检出直接启动。

### 成员 C 的交付与复验

- 在相同的 500 个 Holidays 查询上，单尺度 / 白化 / 四方向 / αQE 的 mAP 依次为 S 档 0.8699、0.8721、0.8489、0.8577，M 档 0.8520、0.8502、0.8363、0.8382。三尺度只在 MINI 上测量。上表保留历史三模型选型，E2、E3 沿用同批白化基线。参阅[正式结果](results/metrics_e01.csv)和[独立 MINI 消融](results/e01_ablation_mini.csv)。
- S 档每隔 10 个查询取一个，分别用 m=0、1、2 上传。[150 次线上与离线对照](results/c05_online_s.csv)的候选数、Top-10 顺序和 Recall@100 全部一致。
- E7 完成官方 strong 和两组本地对照。精确率至少 95% 时，强变换并集最高召回率为 10.48%。[阈值扫描](results/e07_pr_copydays.csv)和[最佳 F1 汇总](results/e07_summary_copydays.csv)保留来源。官方裁剪与 JPEG 包仍缺，不能据本地对照判定官方指标达标。
- ECharts 5.6.0 随服务离线加载，保留其 LICENSE、NOTICE。B 分支 `e58de40` 提供自连接、连通分量、相关单测及 E4/E5/E8/E11 原始 CSV。原有 fixture 与反序提供者继续用于回归验证。
- [学院格式实验报告](docs/LSH图像检索实验报告.docx) · [C 答辩页](docs/LSH图像检索-数据与特征答辩.pptx) · [三分钟演示](docs/browser-demo.md) · [数据来源与校验](data_prep/download.md)

### 用准备好的索引启动

```bash
./demo/start_local.sh
```

默认仅监听本机。打开[检索](http://127.0.0.1:5056/?k=10)、[按簇浏览](http://127.0.0.1:5056/?view=duplicates)或[实验看板](http://127.0.0.1:5056/?view=experiments)。支持用 `PORT` 和 `LSH_DEMO_INDEX` 覆盖端口和索引目录。上传图片需本地 DINOv2 源码与权重。正式数据、特征、索引和模型不入 Git。

### 从原始图像复现

按[数据来源文档](data_prep/download.md)取得文件并打包，配置 `DINOV2_REPO`、`TORCH_HOME`。以下命令使用项目根目录和已激活的虚拟环境，默认导出至新目录。已有同名索引时请另选目录，防止覆盖运行中的服务。

```bash
export LSH_DATA_ROOT="$PWD/data/full" LSH_FEATURES_DIR="$PWD/data/full/features"
export LSH_RESULTS_ROOT="$PWD/data/full/results/s"
python -m features.extract --parquet data/full/parquet/{holidays,caltech256} \
  --out data/full/features --tier S --model dinov2 --threads 7 --batch-size 24
python -m features.whiten --tier S --local
python -m experiments.e01_feature --features data/full/features --ground-truth data/full/parquet \
  --models dinov2 --tier S --merge --four-rotations data/full/parquet/holidays --out results
python -m demo.export_gallery --tier S --out data/full/index \
  --example-ids 10000000 10000179 10000352 10000519 10000701 10000880 10001155 10001353
python -m figures.make_figs --results results --out figures
```

M 档提取时再加入 `data/full/parquet/mirflickr`，将档位改为 M 并把 `LSH_RESULTS_ROOT` 指向 `data/full/results/m`。在配置副本中设 `feature.train_datasets: [caltech256, mirflickr]`，运行白化时加 `--config <配置副本>`。两档的参数须分别保存。查阅[手测及自动核对](docs/browser-demo.md)复验在线路径。用 `--workers 2 --threads-per-task 3` 可启用单机多进程提取。

## 本地运行

需要 Python 3.10 或更高版本。在项目根目录执行以下命令。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m demo.app --host 127.0.0.1 --port 5000
```

打开[检索首页](http://127.0.0.1:5000/)，点击“一键试搜样例”，也可以上传[同一张查询图](demo/media/query-hit.png)。两种输入的首张结果均为 `ref-02`。进入近重复视图可在同一画框查看原图与裁剪调色后的变体。

在 LSH 模式下，拖动多探针滑块可对照同一张图片在 `m=0/1/2` 下的候选数和候选率。需要同时查看召回率@100 时，启动服务时加上 `--measure-recall`。[多探针手测步骤](docs/browser-demo.md#多探针检索手测)

## 接口

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/examples` | 获取可选样例与缩略图 |
| `POST /api/search` | 按文件或样例 ID 检索，可指定返回张数 `k` 和额外探针数 `m` |
| `GET /api/duplicates` | 读取固定图对或已导出的 E7 连通簇、距离和阈值 |
| `GET /api/experiments` | 按索引格式提供 E1–E13 实测行或分组实验表 |

```bash
curl -fsS -F 'image=@demo/media/query-hit.png' -F 'k=5' http://127.0.0.1:5000/api/search
```

## 测试

```bash
python -m unittest discover -s tests -v
```

服务运行时，可在另一个已激活虚拟环境的终端执行 HTTP 检查。

```bash
mkdir -p test-output
python tests/http_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/search.json"
python tests/http_read_views_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/views.json"
```

## 文档

- [开发手册 v3.0](docs/LSH图像检索-开发手册v3.0.md)
- [数据与产物的路径约定](docs/路径约定.md)
- [API 契约与错误码](demo/contract/api_contract.md)
- [检索适配器与浏览器测试](demo/contract/provider_integration.md)
- [浏览器演示步骤](docs/browser-demo.md)
- [算法设计与实验计划](docs/algorithm-design.md)
- [项目现状与待实现功能](docs/项目现状与待实现功能.md)
- [AI 编程工具贡献指南](AGENTS.md)
