# LSH-image · 基于 Spark RDD 的图像相似检索

给定一张查询图，系统从图库中找出最相似的 Top-k 张图片。DINOv2 提取图像特征，局部敏感哈希（LSH）筛选候选图，最后按余弦相似度排序。扩展任务使用 pHash、深度特征和局部几何校验识别近重复图片。

离线实验使用 PySpark RDD，在线检索使用 Flask 和只读索引。仓库附带一组固定样例，无需下载数据集或模型即可试用页面和接口。

[运行样例](#本地运行) · [真实图库](#从原始图像复现) · [分布式设计](docs/reports/分布式设计.md) · [实验总报告](docs/reports/README.md) · [实验复现](docs/实验复现与验证.md) · [答辩材料](#答辩材料)

## 本地运行

在 Linux 上进入仓库根目录，使用 Python 3.10 或更高版本创建虚拟环境。固定样例只依赖 Flask 和 Pillow。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Flask==3.1.3 Pillow==12.3.0
python -m demo.app
```

打开 [http://127.0.0.1:5000/](http://127.0.0.1:5000/)，点击“一键试搜样例”，或上传 [query-hit.png](demo/media/query-hit.png)。两种输入的首项都是 `ref-02`。[空结果样例](demo/media/query-empty.png)用于检查没有匹配时的页面。

默认的 `fixture` 模式按文件摘要识别样例，显示预设顺序，不计算相似度。要检索自己的图片，请[导出图库索引](#从原始图像复现)。

![固定样例的查询图和检索结果](docs/images/sample-search.png)

## 从原始图像复现

以下示例使用 Bash。激活虚拟环境后，执行 `python -m pip install -r requirements.txt` 安装完整依赖。复现 CLIP 对照时另装 `open_clip_torch`。Spark 作业的 Java 和集群配置见[环境与集群部署](docs/环境与集群部署.md)。

1. 按[数据来源与校验](data_prep/download.md)打包图像，生成 `data/full/parquet/` 和缩略图清单。
2. 准备 [DINOv2](https://github.com/facebookresearch/dinov2) 源码和 ViT-S/14 权重。下例把源码放在 `data/models/dinov2-main/`，将 PyTorch 缓存设在 `data/torch/`。首次运行时如无缓存，PyTorch 会下载权重。
3. 提取 S 档特征，在 Caltech-256 上拟合白化参数，再导出带有 Holidays 样例的索引。`--out` 指定的索引目录必须是新目录。

```bash
export DINOV2_REPO="$PWD/data/models/dinov2-main" TORCH_HOME="$PWD/data/torch"
export LSH_DATA_ROOT="$PWD/data/full" LSH_FEATURES_DIR="$PWD/data/full/features"
export LSH_RESULTS_ROOT="$PWD/data/full/results/s"

python -m features.extract --parquet data/full/parquet/{holidays,caltech256} \
  --out "$LSH_FEATURES_DIR" --tier S --model dinov2 --threads 7 --batch-size 24
python -m features.whiten --tier S --local
python -m demo.export_gallery --tier S --out data/full/index \
  --example-ids 10000000 10000179 10000352 10000519 10000701 10000880 10001155 10001353
./demo/start_local.sh
```

打开[图库检索](http://127.0.0.1:5056/)，切换多探针和签名筛选，比较候选数与 Recall@100。启动脚本同时读取 [实验记录](http://127.0.0.1:5056/?view=experiments)。[近重复图对](http://127.0.0.1:5056/?view=duplicates)需要另行[导出 Copydays 结果](docs/实验复现与验证.md#优化复验)。

`LSH_DEMO_INDEX` 和 `PORT` 可覆盖默认索引目录和端口。服务使用与特征提取阶段相同的模型和权重，查询时无需启动 Spark。已有分带桶表的用户可直接[导入索引](demo/contract/provider_integration.md#真实图库检索)。

M 档在 S 档的 32,098 张图片上增加 25,000 张 MIRFLICKR 干扰图。提取时加入 `data/full/parquet/mirflickr`，将档位改为 `M`，在配置副本中设置 `feature.train_datasets: [caltech256, mirflickr]`。白化时传入 `--config <配置副本>`，并把 `LSH_RESULTS_ROOT` 改为 `$PWD/data/full/results/m`，避免覆盖 S 档参数。

## 实验结果

M 档共 57,098 张图，使用相同的 500 张 Holidays 查询图。下表列出三种筛选方法的实测值。Recall@100 表示候选集覆盖全库精确余弦前 100 名的比例。

| 方法 | 每次查询的筛选范围 | 进入余弦重排的比例 | Recall@100 | mAP@100 |
| --- | --- | ---: | ---: | ---: |
| [多探针](results/metrics_e03.csv) | 128 带，每带 10 位，额外探测 2 个桶 | 32.30% | 94.26% | 0.8492 |
| [分带后再筛选](results/e03_binary_filter.csv) | 先取 63.12% 的图库，再按 4,096 位签名保留至多 2,854 张 | 4.9984% | 99.306% | 0.84996 |
| [全库签名扫描](results/e03_angular.csv) | 逐条比较 1,280 位签名，汉明距离上限为 576 | 2.533% | 99.894% | 0.84995 |

签名扫描一行使用默认投影种子。它减少了余弦计算量，每次查询仍需读取全部 57,098 条签名。分带检索的原始候选率仍高于 5% 的实验目标。

在 Copydays 的 229 张官方强变换图上，[局部几何校验](results/e07_geometry.csv)将正确匹配从 58 对提高到 126 对，误匹配从 10 对降到 1 对。裁剪和 JPEG 组使用本地生成的对照图，结果与官方强变换组分开统计。

[实验总报告](docs/reports/README.md)汇总 E1–E14 的结果与限制。[实验索引](experiments/README.md)按任务列出脚本和原始记录。[E14](results/e14_baselines_s.csv) 比较单机与 Spark 的查询耗时，两边计时范围不同。比较 Worker 数量对建索引速度的影响，请看同一 Spark 作业的 [E5](results/e05_parallelism_s.csv)。

## 接口与测试

```bash
curl -fsS -F 'image=@demo/media/query-hit.png' -F 'k=5' http://127.0.0.1:5000/api/search
```

`GET /api/examples` 列出样例。`POST /api/search` 接受上传文件或样例 ID。`GET /api/duplicates` 和 `GET /api/experiments` 分别返回近重复图对和实验记录。完整字段及错误码见 [API 文档](demo/contract/api_contract.md)。

安装完整依赖后运行单元测试。HTTP 检查和浏览器测试见[贡献指南](AGENTS.md)。

```bash
python -m unittest discover -s tests -v
```

## 项目目录

| 目录 | 内容 |
| --- | --- |
| [common](common/) 和 [conf](conf/) | 配置加载、Spark 会话、算法与集群参数 |
| [data_prep](data_prep/) 和 [features](features/) | 图片打包、特征提取、白化与感知哈希 |
| [lsh](lsh/) 和 [pipeline](pipeline/) | SimHash、MinHash、MIH、分布式索引与查询 |
| [eval](eval/) 和 [experiments](experiments/) | 精确基线、评测指标和实验脚本 |
| [demo](demo/) | Flask 服务、网页、样例和索引导出 |
| [results](results/) 和 [figures](figures/) | CSV、JSON、报告插图和[完整图表生成方法](docs/实验复现与验证.md#图表) |
| [tests](tests/) | 单元测试、HTTP 与浏览器检查 |
| [docs](docs/) | 开发与复现指南、[实验报告](docs/reports/README.md)、[答辩材料](docs/defense/) |

[开发手册](docs/LSH图像检索-开发手册v3.0.md) · [算法设计](docs/algorithm-design.md) · [路径约定](docs/路径约定.md) · [浏览器演示](docs/browser-demo.md)

## 答辩材料

下载仓库后，用浏览器打开 [16 页答辩演示](docs/defense/LSH图像检索-答辩演示.html) 或 [技术路线图](docs/defense/LSH图像检索-技术路线图.html)。两份 HTML 均可离线打开。配套材料包括[逐页讲稿](docs/defense/LSH图像检索-答辩讲稿.md)和[答辩大纲与实验设计](docs/defense/答辩大纲与实验设计.md)。
