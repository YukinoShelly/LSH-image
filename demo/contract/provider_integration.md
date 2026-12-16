# 检索器与索引接入

[Flask 应用](../app.py)通过 `create_app(provider=..., catalog=...)` 分别接收检索器和资源目录。检索器负责返回有序结果，资源目录负责样例、缩略图、近重复图对和实验记录。默认服务使用仓库内的[固定样例](../media/README.md)。

## 真实图库检索

按 [README](../../README.md#从原始图像复现) 准备 S 档图片、特征、白化参数和 DINOv2 权重。下例演示如何导入 Spark 生成的桶表。已有桶表时可跳过建索引命令。若希望在导出时直接计算桶键，省略第一条 Python 命令和 `--buckets` 参数即可。

```bash
export LSH_DATA_ROOT="$PWD/data/full"
export LSH_FEATURES_DIR="$LSH_DATA_ROOT/features"
export LSH_RESULTS_ROOT="$LSH_DATA_ROOT/results/s"

python -m pipeline.build_index --local --algo simhash --tier S --save-index --no-stats
python -m demo.export_gallery --tier S --out data/web-s \
  --buckets "$LSH_RESULTS_ROOT/index_simhash_s" \
  --example-ids 10000000 10000003
python -m demo.app --provider lsh --index-dir data/web-s --port 5055 --results-dir results
```

[导出程序](../export_gallery.py)逐条核对桶键并检查总数。若调整分带数或每带位数，建索引和导出时要传入同一组参数。`--example-ids` 指定样例及展示顺序，省略时可直接上传。输出目录须为新路径，部署时一起复制 `index.npz` 和 `index.sqlite3`。

打开[图库检索页](http://127.0.0.1:5055/)，选择一个样例，再上传该样例 URL 对应的 JPEG。两次请求的参数相同时，图片 ID、排名和余弦分数应一致。服务按原始字节的摘要排除与打包图片或缩略图相同的副本，重新编码的副本可能出现在结果中。

## 多探针与评测

默认的 `mode=bands` 读取 SimHash 桶。表单字段 `m` 指定每带额外探测的桶数，省略时使用服务启动参数 `--probes`，默认值为 0。`mode=angular` 扫描全部压缩签名，只对汉明半径内的特征向量做余弦重排，使用此模式时省略 `m`。

`candidate_count` 统计排除自身后的去重候选数。用 `--measure-recall` 启动服务时，每次查询还会计算精确余弦前 100 名作为对照。测量查询耗时时应关闭此选项。参见[多探针检索手测](../../docs/browser-demo.md#多探针检索手测)。

- `--results-dir results` 读取[实验表](../../results/)，有可用记录时 `/api/experiments` 返回 `source=csv`。
- `--duplicates-dir data/copydays/demo` 读取 E7 的 `pairs.json` 和缩略图。若存在 `geometry/pairs.json`，还可在页面切换到几何校验。见[导出步骤](../../docs/项目现状与待实现功能.md#优化复验)。

## 使用独立桶表和外部缩略图

[demo.export_index](../export_index.py) 生成另一种只读索引。`index.npz` 保存特征和投影参数，`buckets.sqlite` 保存桶表和缩略图路径，`meta.json` 记录版本、参数和计数。服务需能访问原缩略图目录。两种索引格式分别存放，避免混用。

```bash
python -m demo.export_index --algo simhash --tier S --out data/buckets-s
python -m demo.app --provider lsh --index-dir data/buckets-s
```

该模式使用 `/media/lsh/<id>.jpg` 提供图库缩略图，同时保留默认样例。它支持多探针检索，签名筛选、`--measure-recall` 和 `--duplicates-dir` 仅适用于 `demo.export_gallery` 导出的图库。

要浏览 E11 的连通分量，先为 S 档图片提取 pHash。E11 使用 Holidays 标注计算纯度，同时导出指定阈值下的边和簇。

```bash
python -m features.phash --parquet data/full/parquet/{holidays,caltech256} \
  --out "$LSH_FEATURES_DIR/phash_s.parquet"
python -m experiments.e11_cc --local --algo mih --tier S --gt "$LSH_DATA_ROOT/gt_holidays.json" \
  --thresholds 0.875,0.90625,0.9375 \
  --write-clusters 0.875
python -m demo.app --provider lsh --index-dir data/buckets-s --results-dir "$LSH_RESULTS_ROOT"
```

[读取模块](../results_view.py)按算法和档位匹配 `clusters_<algo>_<tier>.parquet`、`clusters_<algo>_<tier>_report.json` 和 `edges_<algo>_<tier>.parquet`，并从同一结果目录加载实验 CSV。连通簇使用索引中的缩略图，因此 `--results-dir` 需要与 `--index-dir` 一起使用。

## 替换检索器

实现 [SearchProvider](../providers/interfaces.py) 的 `search(query, k)` 方法，再将实例传入 `create_app(provider=...)`。查询图已经解码并按 EXIF 方向转正。`query.pixels` 为 RGB 像素，`query.raw_bytes` 和 `query.sha256` 对应上传的原始文件。

检索器返回 `SearchOutcome`，其中 `results` 是按最终名次排列的 `RankedHit` 元组。名次从 1 开始，最多返回 `k` 项。未计算的分数填 `None`，由接口序列化为 `null`。请求编号由 Flask 应用生成。完整的状态和错误码见 [API 文档](api_contract.md)。

要更换固定图对，可将 [demo/media](../media/) 复制到单独目录，修改 `manifest.json` 中的 `duplicate_pair`。在清单中登记新图片的 ID、文件名、尺寸和 SHA-256，然后用 `create_app(catalog=ImageCatalog(media_dir=...))` 指向该目录。

## 默认与反序提供者复验

[反序检索器](../../tests/serve_test_provider.py)将同一批结果逆序排列并重新编号，用来检查页面是否保留服务端排序。在两个终端分别启动服务。

```bash
python -m demo.app --port 5000
```

```bash
python tests/serve_test_provider.py --host 127.0.0.1 --port 5001
```

在两个页面选择 `query-hit` 和 `k=5`，结果应如下。

| 服务 | 图片 ID 顺序 |
| --- | --- |
| [默认服务](http://127.0.0.1:5000/) | `ref-02, ref-05, ref-08, ref-03, ref-09` |
| [反序服务](http://127.0.0.1:5001/) | `ref-09, ref-03, ref-08, ref-05, ref-02` |

[浏览器检查脚本](../../tests/browser_provider_smoke.cjs)依赖 Node.js、Playwright 和 Chromium。下例在临时目录安装浏览器依赖。已有 Chrome 时可跳过安装 Chromium，设置 `BROWSER_EXECUTABLE` 指向浏览器可执行文件。

```bash
mkdir -p test-output
npm install --prefix "$PWD/test-output/browser-deps" playwright@1.62.1
export NODE_PATH="$PWD/test-output/browser-deps/node_modules"
"$NODE_PATH/.bin/playwright" install chromium
node tests/browser_provider_smoke.cjs --default-url http://127.0.0.1:5000 \
  --alternate-url http://127.0.0.1:5001 --output-dir "$PWD/test-output"
```

脚本把实际请求、响应、页面显示顺序和截图写入 `test-output/`。
