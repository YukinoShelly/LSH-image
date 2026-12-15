# LSH-image

项目以《LSH 图像检索开发手册 v3.0》为总纲。数据集、三类 LSH 算法、Spark RDD 实现路线、实验优先级、验收指标和跨成员接口契约均以手册为准。[阅读完整开发手册](docs/LSH图像检索-开发手册v3.0.md)

一个本地运行的图像检索演示，支持上传图片、按样例检索、切换返回张数和对照近重复图像。Flask 在同一地址提供页面、JSON API 和图片资源。

默认检索器通过 SHA-256 识别内置查询图。`query-hit.png` 对应六张有序结果，`query-empty.png` 对应空结果。其他合法图片会显示“真实检索算法待接入”。真实的 SimHash 检索器（C-5）已经就位：先用 `python -m demo.export_index` 导出索引，再用 `--provider lsh --index-dir <导出目录>` 启动，同一个页面就会返回真实 Top-k 与真实余弦分数。

## 项目状态

`main` 只保留演示骨架和开发手册。v3.0 起实行三人分工，实现位于三条分工分支，各自按手册第 16 节的契约实现：

| 分支 | 成员 | 负责内容 | 状态 |
| --- | --- | --- | --- |
| `main` | — | 演示骨架、开发手册 v3.0 | 基线 |
| `feat/spark-pipeline` | B，以及 A/C 已交付的实现 | `conf/`、`common/`、`pipeline/`（B-3/B-4/B-5/B-6）、`eval/spark_metrics.py`、`data_prep/`、`features/`、`figures/`、`demo/export_index.py` 与 `demo/providers/lsh.py`（C-5） | 可提 PR：B 四条门槛全部达成，C 的最后一条门槛（C-5）也已达成 |
| `feat/algo-eval` | A | 手册 §18 为 A 规划的 `lsh/`、`eval/`、E2/E3 | 分支尚未在远端创建；A 已交付的实现目前在 `feat/spark-pipeline` |
| `feat/data-feature-demo` | C | 手册 §18 为 C 规划的数据、特征、图表、E1 | 分支尚未在远端创建；C 已交付的实现目前在 `feat/spark-pipeline` |
| `feat/dpp` | — | **已废弃**：按手册 v2.0 完成的一次性原型 | 存档，不合入 |

`feat/dpp` 是 v2.0 时期的原型（LSH 算法原型、数据打包、特征提取、E1、白化），内容已被上面三条分支按 v3.0 契约重写取代。该分支仅为查阅保留，对应提交另有标签 `archive/v2-prototype`；**不要基于它开发，也不要合并进 `main`**。手册 v2.0 已从 `main` 删除。

### 已有实测结果（S 档，32,098 张：Holidays 1,491 + Caltech-256 30,607；500 查询 / 991 正例）

| 特征 | mAP |
| --- | --- |
| DINOv2 ViT-S/14（384-d） | 0.8695 |
| CLIP ViT-B/32（512-d） | 0.8388 |
| ResNet-50 + GeM（2048-d） | 0.8043 |
| DINOv2 + PCA 白化（256-d） | 0.8720 |

暴力真值已用 `faiss.IndexFlatIP` 交叉验证（Top-100 重合度 1.0000）；手写 pHash 与 `imagehash.phash` 逐位一致（512/512）。参数网格显示单一 `(b, r)` 无法同时满足召回 ≥ 0.95 与候选率 ≤ 5%，多探针必要——详见 [项目现状与待实现功能](docs/项目现状与待实现功能.md)。

端到端与分布式部分也已实测：SimHash (b=128, r=10) 的 mAP 损失 ≤ 0.01（8/9 组配置达标）；`--provider lsh` 的服务路径在 500 个 Holidays 查询上取得 mAP@100 **0.8627**，与离线 E3 的 0.8618 相差 +0.0009；E4/E5/E8/E10/E11 各自给出规模、并行度、倾斜治理、重排模式与连通分量的实测 CSV。重排模式的交叉点落在**分区数**上：8 分区时 broadcast 在 32k–160k 全程领先（1.10–1.50×），同一个 160k 库把分区提到 32 后 join 反超（71.5 s vs 88.6 s）。E12 把同一份 4,108,544 对输入交给 Hadoop 1.2.1 建桶，两个引擎的桶表逐桶一致，Spark 快 3.7 倍、Shuffle 字节少 3 倍。E9 用 5 个投影种子重测两组关键配置：mAP 0.8637±0.0013（m=0）与 0.8715±0.0003（m=1），种子的影响小于 0.01 的损失预算。

### 尚未实现

A 侧的 E6、E13（Should / Could）与 C 侧 E1 的三格消融（多尺度 / 4 方向 / αQE）。报告三章与统稿已完成：A-9、B-10、C-9 与[总报告](docs/报告-总报告.md)。M/L 档缺 MIRFLICKR-25K 与 COCO 数据，Copydays 无公开来源，故 E7 暂缓。

## 本地运行

需要 Python 3.10 或更高版本。在项目根目录执行以下命令。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m demo.app --host 127.0.0.1 --port 5000
```

打开[检索首页](http://127.0.0.1:5000/)，点击“一键试搜样例”，也可以上传[同一张查询图](demo/media/query-hit.png)。两种输入的首张结果均为 `ref-02`。进入近重复视图可在同一画框查看原图与裁剪调色后的变体。

接入真实索引（Holidays + Caltech-256 的 S 档，需要 `~/data` 与 `~/results` 下的离线产物），在同一个页面得到真实 Top-k、真实近重复簇与实验曲线：

```bash
python -m demo.export_index --algo simhash --tier S     # 约 6 秒，导出到 ~/results/demo_index_simhash_s
python -m experiments.e11_cc --algo mih --thresholds 0.875,0.90625,0.9375 \
    --write-clusters 0.875                              # 让去重视图有簇可读（约 5 分钟）
python -m demo.app --provider lsh --index-dir ~/results/demo_index_simhash_s \
    --results-dir ~/results                             # m 滑块、真实簇、ECharts 看板
```

`--results-dir` 需要同时给 `--index-dir`（簇里的缩略图只有导出的索引能提供）；不给任何参数时仍是仓库内的固定样例演示，页面与接口与之前完全一致。

## 接口

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/examples` | 获取可选样例与缩略图 |
| `POST /api/search` | 按文件或样例 ID 检索，可指定 `k` |
| `GET /api/duplicates` | 获取演示图对和变体类型 |
| `GET /api/experiments` | 获取实验列表，读取 `results/metrics_*.csv`（实验看板待实现） |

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
- [总报告（统稿）](docs/报告-总报告.md)
- [算法与评测（A-9 报告章节）](docs/报告-算法与复杂度.md)
- [分布式设计（B-10 报告章节）](docs/报告-分布式设计.md)
- [数据、特征、近重复与系统实现（C-9 报告章节）](docs/报告-数据特征与系统.md)
- [数据与产物的路径约定](docs/路径约定.md)
- [API 契约与错误码](demo/contract/api_contract.md)
- [检索适配器与浏览器测试](demo/contract/provider_integration.md)
- [浏览器演示步骤](docs/browser-demo.md)
- [算法设计与实验计划](docs/algorithm-design.md)
- [项目现状与待实现功能](docs/项目现状与待实现功能.md)
- [AI 编程工具贡献指南](AGENTS.md)
