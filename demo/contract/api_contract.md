# 本地图像检索 API 契约 v1.0

默认服务提供两张查询样例和六张结果图。客户端可以通过样例 ID 或文件发起检索。

## 请求与响应

所有 JSON 使用 UTF-8，媒体 URL 为同源相对地址。成功响应的数组顺序由服务端决定，前端不得自行按 ID 或空分数重排。字段值 `null` 表示未计算，不能显示成 0。页面须明确标出“演示结果”，不能把样例顺序或图对当成算法实测结果。

| 接口 | 请求 | HTTP 200 JSON |
|---|---|---|
| `GET /api/examples` | 无参数 | `{source: "fixture", examples: [{image_id, title, thumbnail_url}]}` |
| `POST /api/search` | `multipart/form-data`：`image` 文件或 `image_id` 字符串二选一，另含可选 `k` 与可选 `m`（C-6） | `{request_id, status, source, results: [{rank, image_id, thumbnail_url, cosine_score}], candidate_count?}` |
| `GET /api/duplicates` | 无参数 | `{source: "fixture", pairs: [{pair_id, label, left, right, variant_type, hamming_distance, threshold}]}`；接上真实结果时为 `{source: "e11", algo, tier, threshold, hamming_threshold, clusters_total, clusters_returned, pairs_total, clusters: [...], pairs: [...]}`（C-6） |
| `GET /api/experiments` | 无参数 | `{source: "none", runs: []}`；接上 results 目录时为 `{source: "results", results_dir, runs: [{run_id, name, tier, status, file, rows, truncated, fields, data}]}`（C-6） |
| `GET /media/<filename>` | 仅 `demo/media/manifest.json` 登记的图片文件；`--index-dir` 时另含 `/media/lsh/<id>.jpg`（C-5） | 对应真实图片；媒体类型与文件内容相符 |

`left`、`right` 均为 `{image_id, title, thumbnail_url}`。演示图对 `label="演示图对"`，`variant_type="crop_and_color"`，`hamming_distance=null`、`threshold=null`。实验页显示“尚无实验记录”，不生成曲线或成绩。

**C-6 的三处可选扩展**（都由启动参数开启，缺省时上面这份契约原样成立）：

- `m`（多探针数，0/1/2）只在提供者声明了 `probe_limit` 时生效，响应里才会出现 `candidate_count`。演示样例提供者与反序测试提供者没有该声明，它们的响应体仍是四个键；对它们显式传 `m>0` 返回 400 `invalid_m`，而不是被静默忽略。
- `--results-dir` 让 `/api/duplicates` 读 E11 的簇、`/api/experiments` 读 `results/*.csv`。`--results-dir` 必须同时给 `--index-dir`：簇里每张图都是图库图，缩略图只有导出的索引能提供。
- 两个真实结果响应只**增加**字段，不删除也不改名：`pairs` 里的 `pair_id/label/left/right/variant_type/hamming_distance/threshold` 一个不少（`hamming_distance` 对 pHash-MIH 簇是真实汉明距离，对余弦一族按 B-5 的契约仍为 `null`），`runs` 里的每一项仍是对象。新增的 `clusters`、`cluster_id`、`score`、`fields`、`data`、`truncated` 都是附加信息。

`POST /api/search` 的规则：

- `image` 是实际文件内容，上传文件名与 MIME 声明不参与身份或格式判断；验证真实解码。支持 PNG、JPEG、WebP，最多 10 MiB / 2000 万像素。损坏、截断或不支持的格式为 HTTP 400。
- `image_id` 为资源清单中的已登记 ID，找不到时返回 HTTP 400 `unknown_image_id`。两个查询样例由 `/api/examples` 提供。不能把未知 ID 当作零匹配。
- `image` 与 `image_id` 必须恰有一个字段。两个字段同时存在（含空值）返回 `ambiguous_input`，均未提交返回 `missing_input`；仅提交空文件返回 `invalid_image`，仅提交空 `image_id` 返回 `missing_input`。同名字段重复时返回错误。重复的 `image` / `image_id` 返回 `ambiguous_input`，重复的 `k` 返回 `invalid_k`，不能依赖取第一个值隐式择一。
- `k` 缺省为 10。HTTP 表单中接受由 ASCII 数字组成、转换后大于 0 的十进制整数；`1`、`5`、`10` 都有效。空串、0、负数、小数和非数字无效，不把显式空串当成默认值。提供者层接受 Python 正整数，并拒绝布尔值。返回条数最多为 `k`，不足时直接返回实际条数，不补齐。
- `m` 缺省为“不传”，此时使用提供者自己的默认几何（`--probes` 设定的那个）。传了就必须是单个 ASCII 数字串，取值 0/1/2：非数字、负数、小数、空串、重复字段、超过 `probe_limit`（SimHash 的 r=10 时上限为 2）都返回 400 `invalid_m`。`m` 只改变查询端的桶查找次数 `B×(1+m)`，索引与库不变，因此 `m=0` 与不传 `m` 的候选集和排序必须一致。
- `candidate_count` 是“进入重排的候选数”，与 B-4 的 `cand_count` 同一口径（已剔除查询自身）。它是可选字段：只有做真实检索的提供者才会计数。
- `request_id` 是每次请求独立生成的非空字符串；同一次请求的响应与服务日志使用相同的编号。JSON 文件中的 `example-...` 只是演示请求 ID，不能在真实请求中写死。

| 场景 | HTTP | `status` | `source` | `results` 与页面含义 |
|---|---|---|---|---|
| 命中预置查询图 | 200 | `ready` | `fixture` | 固定有序结果；标出“演示结果” |
| 空结果查询样例 | 200 | `ready` | `fixture` | `[]`；显示已查询但没有匹配 |
| 任意合法非样例图 | 200 | `algorithm_pending` | `none` | `[]`；保留预览并说明真实算法待接入 |
| 无效图片、字段或参数 | 400 | 不返回 | 不返回 | 只返回下述错误信封；保留重试入口 |

```json
{
  "request_id": "example-invalid_image",
  "error": {"code": "invalid_image", "message": "图片已损坏或不是有效图片。"}
}
```

稳定错误码：`missing_input`、`ambiguous_input`、`invalid_k`、`invalid_m`（C-6）、`unknown_image_id`、`invalid_image`、`unsupported_image_format`、`image_too_large`、`image_too_many_pixels`。服务内部故障须返回非 2xx 与可读错误，不能伪装成 `ready/results=[]`；客户端网络错误同样不等于零匹配。上传请求体超限时也返回 HTTP 400。

## 可复验样例

资源登记的唯一来源是 [manifest.json](../media/manifest.json)，其中每张图片都有 `image_id`、标题、文件名、相对 URL、宽高及文件 SHA-256。图片是由 Pillow 脚本确定性绘制的几何图，生成器与已知变体参数见 [媒体说明](../media/README.md)。媒体路由应只公开清单中的图片，不公开生成脚本与清单文件。

| 输入 | 文件 / URL | 文件 SHA-256 | 预期结果 ID |
|---|---|---|---|
| `image_id=query-hit` 或上传同一文件 | `demo/media/query-hit.png` / `/media/query-hit.png` | `34f4813d78a2b87980fcfb85eb21946a49a53dc577d98606fcbda967c6e64f3b` | `ref-02, ref-05, ref-08, ref-03, ref-09, ref-01` |
| `image_id=query-empty` 或上传同一文件 | `demo/media/query-empty.png` / `/media/query-empty.png` | `12e51c07ba17d1380a7948cdf65fd9f11b1765f2f0230d6243812d1cd7304334` | `[]`，`ready/fixture` |

`k=1` 仅返回 `ref-02`；`k=5` 返回前五项；`k=10` 返回全部六项。所有 `cosine_score` 都为 `null`。按 ID 和按原文件上传均进入同一个 `FixtureSearchProvider.search`，以原文件 SHA-256 匹配；同一画面重新编码后的文件没有登记时仍属于合法非样例图，返回 `algorithm_pending`。不能依据文件名、后缀或客户端提供的摘要认定为样例。

完整响应见 [examples.json](../fixtures/examples.json)、[search_ready.json](../fixtures/search_ready.json)、[search_empty.json](../fixtures/search_empty.json)、[search_algorithm_pending.json](../fixtures/search_algorithm_pending.json)、[search_error.json](../fixtures/search_error.json)、[duplicates.json](../fixtures/duplicates.json)、[experiments.json](../fixtures/experiments.json)。其余 `search_error_*.json` 覆盖各验证错误。JSON 无包装层，内容即 HTTP 响应体。

## 替换检索适配器

应用工厂的可运行替换示例与读取接口说明见 [接入检索提供者与替换演示样例](provider_integration.md)。

类型定义在 [interfaces.py](../providers/interfaces.py)。Flask 注册时注入一个 `SearchProvider`；路由不包含样例 ID 的分支、相似度逻辑或算法实现。

```python
from demo.providers import FixtureSearchProvider, ImageCatalog, QueryImage, SearchProvider

catalog = ImageCatalog()  # 输入解析与媒体/其余视图不属于检索算法
provider: SearchProvider = FixtureSearchProvider(catalog=catalog)
query = catalog.query_from_id("query-hit")  # 本地 ID 先解析为真实文件并解码
same_query = QueryImage.from_bytes(open("demo/media/query-hit.png", "rb").read())
assert provider.search(query, 5) == provider.search(same_query, 5)
payload = provider.search(query, 5).to_dict("server-generated-request-id")
```

`QueryImage.from_bytes(bytes)` 完整验证图片，保留原始字节与其 SHA-256，并提供处理 EXIF 方向后的 RGB `pixels`、`width`、`height` 和实际 `format`。Pillow 的 `verify()` 后会重新打开并 `load()`，不能仅凭文件头判为有效。`QueryValidationError` 含稳定的 `code` 与可读 `message`，由 HTTP 适配层转为错误信封。

`SearchProvider.search(query: QueryImage, k: int = 10) -> SearchOutcome` 返回 `status`、`source`、`results: tuple[RankedHit, ...]`。`RankedHit` 含连续的 1 起始 `rank`、`image_id`、可访问 `thumbnail_url`、`cosine_score: float | None`。`SearchOutcome.to_dict(request_id)` 生成约定 JSON；空结果使用空 tuple / JSON 数组，不能使用 `None`。C-6 的两个可选扩展不改变这个签名：接受 `probes=m` 的提供者声明 `probe_limit`，任何提供者都可以在 `SearchOutcome` 上给出 `candidate_count`（`None` 时该键不出现在响应里）。

`LSHSearchProvider`（`demo/providers/lsh.py`，C-5）实现同一个 `search`，返回真实排序并设置 `source="lsh"`，可带 `probes=m` 与 `candidate_count`。算法层预留三个协议。

| 协议 | 签名 | 空值与失败语义 |
|---|---|---|
| `FeatureExtractor` | `extract(image: QueryImage) -> Sequence[float]` | 特征为非空、有限值向量；余弦重排前归一化。提取失败抛错误，不返回空向量 |
| `CandidateRetriever` | `candidates(vector: Sequence[float], index: SearchIndex) -> Sequence[str]` | 返回去重候选 ID；零候选为 `[]`。索引缺失或损坏是错误，不能当零匹配；`SearchIndex.version` 标识真实索引 |
| `Reranker` | `rerank(vector, image_ids: Sequence[str], k: int) -> Sequence[RankedHit]` | 空候选为 `[]`；最多 k 项并给出最终顺序。未计算分数为 `None`，真实余弦须为有限值且在 [-1, 1] 内 |

媒体/ID 解析与其余视图来自独立的 `ImageCatalog`：`query_from_id()`、`examples_response()`、`duplicates_response()`、`experiments_response()`。C-6 把后两个做成 mixin（`demo/results_view.py` 的 `ResultViewsMixin`），`ImageCatalog` 的子类只要挂上 `ResultsDirectory` 就会改读离线结果，路由、媒体与样例逻辑不动。HTTP 层对检索提供者只调用 `search()`，不依赖提供者具有样例列表等方法；替换算法时不改路由。`FixtureSearchProvider` 上同名方法仅为直接检查样例提供便利委托，未来实现无需具有这些方法。HTTP 层需要替换其余视图的数据源时同样保持 JSON 契约。
