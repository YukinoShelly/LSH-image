# 本地图像检索 API 契约 v1.0

默认服务提供两张查询样例和六张结果图。LSH 模式从导出的索引包读取样例和缩略图。两种模式都支持通过样例 ID 或文件发起检索。

以下 C-6 多探针扩展在 C 分支本地联调，合入前待 A、B 确认。旧的只实现 `search(query, k)` 的提供者继续使用原请求和响应格式。

## 请求与响应

所有 JSON 使用 UTF-8，媒体 URL 为同源相对地址。成功响应的数组顺序由服务端决定，前端不得自行按 ID 或空分数重排。字段值 `null` 表示未计算，不能显示成 0。页面须明确标出“演示结果”，不能把样例顺序或图对当成算法实测结果。

| 接口 | 请求 | HTTP 200 JSON |
|---|---|---|
| `GET /api/examples` | 无参数 | `{source: "fixture" 或 "lsh", examples: [{image_id, title, thumbnail_url}]}` |
| `POST /api/search` | `multipart/form-data`，`image` 文件或 `image_id` 字符串二选一，可选 `k`、`m`、`mode` | `{request_id, status, source, results: [{rank, image_id, thumbnail_url, cosine_score}]}`，LSH 可另含 `candidate_count`、`recall_at_100` |
| `GET /api/duplicates` | 无参数 | `{source: "fixture"、"lsh"、"e11" 或 "none", pairs: [{pair_id, label, left, right, variant_type, hamming_distance, threshold}]}` |
| `GET /api/experiments` | 无参数 | `{source: "none"、"csv" 或 "results", runs: []}` |
| `GET /media/<filename>` | 媒体清单中的图片或索引登记的 `examples/<id>.jpg`、`index/<id>.jpg` | 对应图片，未登记的资源返回 404 |

`left`、`right` 均为 `{image_id, title, thumbnail_url}`。演示图对 `label="演示图对"`，`variant_type="crop_and_color"`，`hamming_distance=null`、`threshold=null`。实验页显示“尚无实验记录”，不生成曲线或成绩。

`POST /api/search` 的规则：

- `image` 是实际文件内容，上传文件名与 MIME 声明不参与身份或格式判断；验证真实解码。支持 PNG、JPEG、WebP，最多 10 MiB / 2000 万像素。损坏、截断或不支持的格式为 HTTP 400。
- `image_id` 必须来自 `/api/examples`。未登记的查询 ID 返回 HTTP 400 `unknown_image_id`，不能当作零匹配。
- `image` 与 `image_id` 必须恰有一个字段。两个字段同时存在（含空值）返回 `ambiguous_input`，均未提交返回 `missing_input`；仅提交空文件返回 `invalid_image`，仅提交空 `image_id` 返回 `missing_input`。同名字段重复时返回错误。重复的 `image` / `image_id` 返回 `ambiguous_input`，重复的 `k` 返回 `invalid_k`，不能依赖取第一个值隐式择一。
- `k` 缺省为 10。HTTP 表单中接受由 ASCII 数字组成、转换后大于 0 的十进制整数；`1`、`5`、`10` 都有效。空串、0、负数、小数和非数字无效，不把显式空串当成默认值。提供者层接受 Python 正整数，并拒绝布尔值。返回条数最多为 `k`，不足时直接返回实际条数，不补齐。
- `mode` 省略或为 `bands` 时沿用分带查询。`demo.export_gallery` 的图库还可传 `mode=angular`，此时不传 `m`。重复、空值、文件、未知模式、与 `m` 混用或提供者不支持时返回 HTTP 400 `invalid_mode`。
- `angular` 沿用索引的投影矩阵。逐条比较全部压缩签名，汉明距离不超过位数的 45% 即进入余弦精排。返回额外的 `signature_scan` 对象，含整数 `count`（扫描条数，含自身）、`bits`（有效位数）、`radius`（含边界）。`candidate_count` 仅统计通过半径且排除自身的图片。没有固定数量截断。此比例不代表读取签名的比例。
- `m` 表示每个分带额外探测的桶数，省略时使用服务的 `--probes`，默认为 0。只接受单个文本字段 `0`、`1` 或 `2`，不能大于每带位数。空值、重复、文件及非法值返回 HTTP 400 `invalid_m`。固定样例和旧提供者仅接受省略或 0，其他值返回 HTTP 400 `invalid_m`。
- `candidate_count` 为跨桶去重、排除查询自身后且截取前 k 张前的候选图片数，零匹配时为 0。候选率等于候选数除以图库总数。调整 k 不改变这两项指标。
- 启动 LSH 服务时可用 `--measure-recall` 开启演示对照。`recall_at_100` 为候选集覆盖全库精确余弦前 100 名的比例，取值 0 到 1。排除自身后不足 100 张或未启用对照时省略。精确结果只用于评测，不参与候选召回或排序。客户端不应把缺失的指标显示为 0。
- `request_id` 是每次请求独立生成的非空字符串；同一次请求的响应与服务日志使用相同的编号。JSON 文件中的 `example-...` 只是演示请求 ID，不能在真实请求中写死。

| 场景 | HTTP | `status` | `source` | `results` 与页面含义 |
|---|---|---|---|---|
| 命中预置查询图 | 200 | `ready` | `fixture` | 固定有序结果；标出“演示结果” |
| 空结果查询样例 | 200 | `ready` | `fixture` | `[]`；显示已查询但没有匹配 |
| 默认模式下的合法非样例图 | 200 | `algorithm_pending` | `none` | 保留预览，显示当前模式未接入算法 |
| LSH 模式下的样例或合法上传 | 200 | `ready` | `lsh` | 按余弦分数降序，分数相同按数字 ID 升序。没有候选时返回空数组 |
| 无效图片、字段或参数 | 400 | 不返回 | 不返回 | 只返回下述错误信封；保留重试入口 |

```json
{
  "request_id": "example-invalid_image",
  "error": {"code": "invalid_image", "message": "图片已损坏或不是有效图片。"}
}
```

稳定错误码包括 `missing_input`、`ambiguous_input`、`invalid_k`、`invalid_m`、`invalid_mode`、`unknown_image_id`、`invalid_image`、`unsupported_image_format`、`image_too_large`、`image_too_many_pixels`。服务内部故障须返回非 2xx 与可读错误，不能伪装成 `ready/results=[]`。客户端网络错误同样不等于零匹配。上传请求体超限时也返回 HTTP 400。

## 可复验样例

资源登记的唯一来源是 [manifest.json](../media/manifest.json)，其中每张图片都有 `image_id`、标题、文件名、相对 URL、宽高及文件 SHA-256。图片是由 Pillow 脚本确定性绘制的几何图，生成器与已知变体参数见 [媒体说明](../media/README.md)。媒体路由应只公开清单中的图片，不公开生成脚本与清单文件。

| 输入 | 文件 / URL | 文件 SHA-256 | 预期结果 ID |
|---|---|---|---|
| `image_id=query-hit` 或上传同一文件 | `demo/media/query-hit.png` / `/media/query-hit.png` | `34f4813d78a2b87980fcfb85eb21946a49a53dc577d98606fcbda967c6e64f3b` | `ref-02, ref-05, ref-08, ref-03, ref-09, ref-01` |
| `image_id=query-empty` 或上传同一文件 | `demo/media/query-empty.png` / `/media/query-empty.png` | `12e51c07ba17d1380a7948cdf65fd9f11b1765f2f0230d6243812d1cd7304334` | `[]`，`ready/fixture` |

`k=1` 仅返回 `ref-02`；`k=5` 返回前五项；`k=10` 返回全部六项。所有 `cosine_score` 都为 `null`。按 ID 和按原文件上传均进入同一个 `FixtureSearchProvider.search`，以原文件 SHA-256 匹配；同一画面重新编码后的文件没有登记时仍属于合法非样例图，返回 `algorithm_pending`。不能依据文件名、后缀或客户端提供的摘要认定为样例。

### C-6 只读扩展

LSH 模式的 E7 图对可增加字符串 `cluster_id`、`method`，数值 `cosine_score`、`cosine_threshold` 和布尔值 `verified`（与真值一致）。`threshold` 仅表示 pHash 汉明距离上限。两种算法按各自候选集和阈值取并集，用通过的边计算连通分量。媒体仅开放图对登记的 `duplicates/<id>.jpg`。以 `control_` 开头的攻击类型为本地生成。未配置结果时返回空数组。

若有几何校验产物，`GET /api/duplicates` 额外返回 `geometry_pairs`。原有 `pairs` 继续展示并集基线。每个变体最多保留一张原图，`support` 和 `runner` 分别表示第一名和次名的几何一致图块数。第一名至少达到 `min_support`，且不少于次名的 `margin` 倍。汉明距离仅作参考，`threshold=null`。该组只开放登记的 `duplicates/geometry/<id>.jpg`。

按桶导出的索引沿用 PR #1 的读取协议。E11 以 `source=e11` 返回 `clusters` 和 `pairs`，包含相似度阈值、分组标签与成员缩略图。未找到配套结果时返回 `source=none`。原始实验表以 `source=results` 返回每个文件的表头与行数据，服务端未开启结果目录时仍可使用固定样例。

带图库样例的索引使用 `source=csv` 提供 E1–E13。实验记录的 `exp`、`tier`、`file` 为字符串，其余列取自指定 CSV，数值为有限数。长整数投影种子以字符串传输，避免浏览器舍入。E2 在 m=0 时按 (b,r) 连接理论值。客户端可忽略未知字段。默认 fixture 模式及错误响应保持不变。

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

`SearchProvider.search(query: QueryImage, k: int = 10) -> SearchOutcome` 返回 `status`、`source`、`results: tuple[RankedHit, ...]`。`RankedHit` 含连续的 1 起始 `rank`、`image_id`、可访问 `thumbnail_url`、`cosine_score: float | None`。`SearchOutcome.to_dict(request_id)` 生成约定 JSON；空结果使用空 tuple / JSON 数组，不能使用 `None`。

未来 `LSHSearchProvider` 实现同一个 `search`，返回真实排序并设置 `source="lsh"`。算法层预留三个协议。

| 协议 | 签名 | 空值与失败语义 |
|---|---|---|
| `FeatureExtractor` | `extract(image: QueryImage) -> Sequence[float]` | 特征为非空、有限值向量；余弦重排前归一化。提取失败抛错误，不返回空向量 |
| `CandidateRetriever` | `candidates(vector: Sequence[float], index: SearchIndex) -> Sequence[str]` | 返回去重候选 ID；零候选为 `[]`。索引缺失或损坏是错误，不能当零匹配；`SearchIndex.version` 标识真实索引 |
| `Reranker` | `rerank(vector, image_ids: Sequence[str], k: int) -> Sequence[RankedHit]` | 空候选为 `[]`；最多 k 项并给出最终顺序。未计算分数为 `None`，真实余弦须为有限值且在 [-1, 1] 内 |

媒体/ID 解析与其余视图来自独立的 `ImageCatalog`：`query_from_id()`、`examples_response()`、`duplicates_response()`、`experiments_response()`。HTTP 层对检索提供者只调用 `search()`，不依赖提供者具有样例列表等方法；替换算法时不改路由。`FixtureSearchProvider` 上同名方法仅为直接检查样例提供便利委托，未来实现无需具有这些方法。HTTP 层需要替换其余视图的数据源时同样保持 JSON 契约。
