# 接入检索提供者与替换演示样例

`create_app(provider=..., catalog=...)` 将检索算法和资源目录分开。默认使用 `FixtureSearchProvider` 和仓库内的 `ImageCatalog`。接入真实检索时，在应用入口创建提供者并传给工厂。HTTP 请求、响应和页面无需修改。

`provider.search(query, k)` 接收已完整解码、按 EXIF 方向转正的 `QueryImage` 和正整数 `k`。`query.pixels` 是 RGB 像素，`query.raw_bytes` 和 `query.sha256` 保留上传原文件信息。选择样例 ID 与直接上传都在进入提供者前转换成 `QueryImage`。`k` 默认 10。

提供者返回 `SearchOutcome`。`results` 是按最终顺序排列的 `RankedHit` 元组，最多 `k` 项。`rank` 从 1 连续编号，图片 URL 必须可访问，未计算的 `cosine_score` 保持 `None`，序列化为 JSON `null`。真正运行检索且无匹配时，以 `status="ready"` 返回空结果。真实 LSH 提供者使用 `source="lsh"`，演示数据使用 `source="fixture"`。算法待接入时返回 `status="algorithm_pending"`、`source="none"` 和空结果。框架生成 `request_id`，提供者无需构造它。完整的字段约定见 [API 契约](api_contract.md)。

## 真实图库检索

在仓库根目录执行。先完成打包、特征提取、白化，并确认同一档位的 `meta.json`、白化特征、`whiten_params.npz` 和 `thumbnails_map.json` 可用。DINOv2 需本地源码和权重。用 `DINOV2_REPO` 指向源码目录，`TORCH_HOME` 指向提取特征时使用的缓存。导出时和服务启动时使用同一份模型权重。

下例使用默认 S 档路径，选取两个已打包的 Holidays 图片 ID。使用其他档位时，按实际清单修改 ID 和桶表路径。

```bash
python -m pipeline.build_index --local --algo simhash --tier S --save-index --no-stats
python -m demo.export_gallery --tier S --out data/web-s \
  --buckets "${LSH_RESULTS_ROOT:-$HOME/results}/index_simhash_s" \
  --example-ids 10000000 10000003
python -m demo.app --provider lsh --index-dir data/web-s --host 127.0.0.1 --port 5055
```

- `--buckets` 导入 B-3 生成的 Parquet。导出时逐条核对分带签名并检查总数。省略时用同一组特征、超平面和分带参数在本地重建。自定义分带参数须同时传给建索引与导出命令。
- `--example-ids` 决定页面展示的查询图及顺序，省略时可直接上传。导出目录必须是新路径。将 `index.npz` 和 `index.sqlite3` 配套部署，服务只读这两个文件，查询时无需启动 Spark。
- 打开[检索页](http://127.0.0.1:5055/)，分别点样例和上传该样例 URL 对应的 JPEG。相同的返回张数应得到相同的 ID、名次和余弦分数。上传其他有效文件也会进行模型推理。仅对与打包图片或缩略图字节完全一致的文件排除自身，重新编码的副本可能出现在结果中。
- 如需复验，运行 `python -m unittest discover -s tests -p 'test_gallery_provider.py' -v`。安装 PySpark 后会实际运行 B-3 与 B-4，对照导入桶表和本地重建两种方式的 Top-k。

## 多探针与评测

LSH 模式下，网页会把滑块位置作为 `m` 发送给 `POST /api/search`。HTTP 使用 --probes 指定的缺省值，默认为 0，复现之前的固定两探针结果需显式提交 `m=2`。直接从 Python 调用 `LSHSearchProvider.search(query, k)` 仍沿用索引包的设置。一次检索的参数不修改共享索引。

每次查询都会返回去重并排除自身后的 `candidate_count`。在启动命令中加入 `--measure-recall` 后，服务还会独立计算精确余弦前 100 名，与全部候选取交集得到 `recall_at_100`。正常检索默认不做全库对照。见[手测与浏览器复验](../../docs/browser-demo.md#多探针检索手测)。

## 默认与反序提供者复验

测试提供者将同一次样例查询得到的结果反序并重新编号，用来检查客户端是否采用服务器顺序。在仓库根目录、安装了 `requirements.txt` 的虚拟环境中打开两个终端，分别启动默认服务和测试服务。

```bash
python -m demo.app --host 127.0.0.1 --port 5000
```

```bash
python tests/serve_test_provider.py --host 127.0.0.1 --port 5001
```

分别打开两个服务的 `/`，点击“一键试搜”并选择 5 张。两次查询均返回 `status=ready`、`source=fixture`、连续名次和 `null` 分数。[默认服务](http://127.0.0.1:5000/) · [测试服务](http://127.0.0.1:5001/)

| 提供者 | `query-hit`、`k=5` 的结果 ID |
| --- | --- |
| 默认样例 | `ref-02, ref-05, ref-08, ref-03, ref-09` |
| 反序测试样例 | `ref-09, ref-03, ref-08, ref-05, ref-02` |

浏览器自动复验需要 Node.js、Playwright 和 Chromium。将 Playwright 安装到与项目依赖分开的临时目录，或用本机已有的安装。使用本机 Chrome 时设置 `BROWSER_EXECUTABLE`。也可以先执行 `test-output/browser-deps/node_modules/.bin/playwright install chromium`，复验时省略 `BROWSER_EXECUTABLE`。

```bash
mkdir -p test-output
npm install --prefix "$PWD/test-output/browser-deps" playwright@1.62.1
NODE_PATH="$PWD/test-output/browser-deps/node_modules" BROWSER_EXECUTABLE=/usr/bin/google-chrome \
  node tests/browser_provider_smoke.cjs --default-url http://127.0.0.1:5000 \
  --alternate-url http://127.0.0.1:5001 --output-dir "$PWD/test-output"
```

脚本记录浏览器实际发出的 POST、返回的 JSON、页面显示顺序和两张截图。只实现 `search()` 的提供者即可替换，样例列表、媒体、去重和实验仍从独立目录读取。[测试提供者](../../tests/serve_test_provider.py) · [浏览器复验脚本](../../tests/browser_provider_smoke.cjs)

## 接入真实的 LSH 检索器（C-5）

真实的检索器已经在仓库里：`demo/providers/lsh.py` 的 `LSHSearchProvider` 实现同一个 `search()`，返回 `status="ready"`、`source="lsh"` 与真实余弦分数。它只读一个导出目录，所以先导出一次：

```bash
python -m demo.export_index --algo simhash --tier S
```

导出目录（默认 `~/results/demo_index_simhash_s/`，见 [路径约定](../../docs/路径约定.md) §7）含 `index.npz`（超平面 `W`、白化 `mu`/`P`、库特征与 id）、`buckets.sqlite`（桶表与 `id → 缩略图`）和 `meta.json`（`version`、参数、计数）。然后用启动参数切换提供者：

```bash
python -m demo.app --provider lsh --index-dir ~/results/demo_index_simhash_s
```

不传 `--provider` 时仍是 `FixtureSearchProvider`，页面、HTTP 字段与错误码都不变；`--provider lsh` 只是把 `create_app` 的两个注入点换成真实实现。库内图片的缩略图走同一条媒体路由（`/media/lsh/<id>.jpg`），由导出的映射解析，因此换提供者不需要改动 `/api/examples`、`/api/duplicates` 或 `demo/media`。`--probes` 是手册 7.4 的多探针 `m`，只增加每次查询的桶查找次数。`tests/test_lsh_provider.py` 用一个小索引检查服务与离线 `query_batch` 的结果一致。

## 接上真实结果（C-6）

两张读视图也可以读离线产物，仍然只是启动参数：

```bash
python -m experiments.e11_cc --algo mih --thresholds 0.875,0.90625,0.9375 \
    --write-clusters 0.875
python -m demo.app --provider lsh --index-dir ~/results/demo_index_simhash_s \
    --results-dir ~/results
```

- `--results-dir` 让 `/api/duplicates` 读 `clusters_<algo>_<tier>.parquet` + `clusters_<algo>_<tier>_report.json` + `edges_<algo>_<tier>.parquet`（同族三件套齐了才认），按簇浏览并填入真实的 `hamming_distance` 与 `threshold`；让 `/api/experiments` 读 `results/*.csv`，页面用 ECharts 画理论 vs 实测、mAP 损失、规模、并行度与连通分量曲线。
- 它必须与 `--index-dir` 一起给：簇里每张图都是图库图片，缩略图只有导出的索引能提供。
- 不给 `--results-dir` 时两个接口仍返回 `source=fixture` / `source=none`，`demo/fixtures/*.json` 的冻结响应原样成立。
- 多探针滑块（`m` 0/1/2）随请求发送：`LSHSearchProvider` 声明 `probe_limit`，路由只在提供者声明了它时才透传 `probes=m`；响应里的 `candidate_count` 与 B-4 的 `cand_count` 同口径。对只实现 `search(query, k)` 的提供者（样例与反序测试提供者）显式传 `m>0` 会得到 400 `invalid_m`，而不是被忽略。契约细节见 [API 契约](api_contract.md)。

## 去重与实验视图

- `GET /api/duplicates` 默认读取目录里的 `duplicate_pair`：`ref-02` 和其裁剪调色变体 `ref-05`，`source` 为 `fixture`，两张图片通过返回的 `/media/` URL 访问，`hamming_distance` 和 `threshold` 的 `null` 表示尚未计算。挂上 `ResultsDirectory` 后同一接口返回 `source="e11"` 的簇与图对（见上一节）。
- `GET /api/experiments` 默认返回 `{"source":"none","runs":[]}`，表示当前服务尚无实验记录；挂上 `ResultsDirectory` 后返回 `source="results"` 的真实运行记录与 CSV 行。

需要演示不同图对时，复制 `demo/media` 到独立目录，替换 `manifest.json` 的 `duplicate_pair`。两侧 `image_id` 须已登记，且 `variant_type` 应反映实际变体。新图片也要登记文件名、宽高和 SHA‑256。用 `create_app(catalog=ImageCatalog(media_dir="/absolute/path/to/copied-media"))` 重启服务后，去重响应与媒体路由会一起读取新目录。`demo/fixtures/duplicates.json` 和 `experiments.json` 是默认契约的复验样例，客户端应请求实际服务读取数据。
