# LSH-image

项目以《LSH 图像检索开发手册 v3.0》为总纲。数据集、三类 LSH 算法、Spark RDD 实现路线、实验优先级、验收指标和跨成员接口契约均以手册为准。[阅读完整开发手册](docs/LSH图像检索-开发手册v3.0.md)

一个本地运行的图像检索演示，支持上传图片、按样例检索、切换返回张数和对照近重复图像。Flask 在同一地址提供页面、JSON API 和图片资源。

默认检索器通过 SHA-256 识别内置查询图。`query-hit.png` 对应六张有序结果，`query-empty.png` 对应空结果。其他合法图片会显示“真实检索算法待接入”——真实 LSH 检索器（C-5）要等索引产出后才能接入。

## 项目状态

`main` 只保留演示骨架和开发手册。v3.0 起实行三人分工，实现位于三条分工分支，各自按手册第 16 节的契约实现：

| 分支 | 成员 | 负责内容 | 状态 |
| --- | --- | --- | --- |
| `main` | — | 演示骨架、开发手册 v3.0 | 基线 |
| `feat/algo-eval` | A | `lsh/` 三族纯函数、`eval/` 指标与暴力真值、E2 参数理论与实测 | 待合入 |
| `feat/spark-pipeline` | B | `conf/`、`common/`、分布式白化、Spark 运行参数、`pipeline/` | 待合入 |
| `feat/data-feature-demo` | C | `data_prep/` 数据打包、`features/` 特征提取与 pHash、`figures/` 图表、E1 | 待合入 |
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

### 尚未实现

`pipeline/` 的 B-5 近重复、B-6 连通分量，`eval/spark_metrics.py`，合成特征，真实检索器接入，演示实验看板，以及 E4–E13 的实测部分（B-3 建索引、B-4 批量查询、E1/E2/E3 已完成）。M/L 档缺 MIRFLICKR 与 COCO 数据，Copydays 无公开来源，故 E7 暂缓。

## 本地运行

需要 Python 3.10 或更高版本。在项目根目录执行以下命令。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m demo.app --host 127.0.0.1 --port 5000
```

打开[检索首页](http://127.0.0.1:5000/)，点击“一键试搜样例”，也可以上传[同一张查询图](demo/media/query-hit.png)。两种输入的首张结果均为 `ref-02`。进入近重复视图可在同一画框查看原图与裁剪调色后的变体。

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
- [数据与产物的路径约定](docs/路径约定.md)
- [API 契约与错误码](demo/contract/api_contract.md)
- [检索适配器与浏览器测试](demo/contract/provider_integration.md)
- [浏览器演示步骤](docs/browser-demo.md)
- [算法设计与实验计划](docs/algorithm-design.md)
- [项目现状与待实现功能](docs/项目现状与待实现功能.md)
- [AI 编程工具贡献指南](AGENTS.md)
