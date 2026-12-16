# 图像检索 HTTP API

Flask 在同一地址提供页面、接口和图片。JSON 使用 UTF-8，图片 URL 相对于当前服务根路径。下例使用默认的[固定样例服务](../../README.md#本地运行)。

```bash
curl -fsS http://127.0.0.1:5000/api/examples
curl -fsS -F 'image_id=query-hit' -F 'k=5' http://127.0.0.1:5000/api/search
```

| 接口 | 用途 | 主要响应字段 |
| --- | --- | --- |
| `GET /api/examples` | 列出可选查询图 | `source`、`examples` |
| `POST /api/search` | 检索一张图片 | `request_id`、`status`、`source`、`results` |
| `GET /api/duplicates` | 查看近重复图对和连通簇 | `source`、`pairs`，可选 `geometry_pairs` 或 `clusters` |
| `GET /api/experiments` | 读取实验记录 | `source`、`runs` |
| `GET /media/<filename>` | 获取已登记的图片 | 图片字节，未登记的路径返回 HTTP 404 |

## 检索请求

`POST /api/search` 使用 `multipart/form-data`。每个字段最多出现一次。`image` 和 `image_id` 必须且只能提供一个。

| 字段 | 取值和默认行为 |
| --- | --- |
| `image` | PNG、JPEG 或 WebP 文件，最大 10 MiB、2,000 万像素。服务根据解码结果识别图片格式。 |
| `image_id` | `GET /api/examples` 列出的样例 ID。样例记录还包含 `title` 和 `thumbnail_url`。 |
| `k` | 返回张数上限。默认 10，接受由 ASCII 数字组成的正整数。匹配不足时只返回实际条数。 |
| `mode` | 默认 `bands`，按分带查桶。`demo.export_gallery` 导出的图库还支持 `angular`，按压缩签名的汉明距离筛选。 |
| `m` | 每带额外探测的桶数，只接受文本 `0`、`1`、`2`，不得超过每带位数。分带检索省略时取 `--probes`，默认 0。固定样例只接受省略或 0。使用 `angular` 时须省略。 |

## 响应与排序

`request_id` 标识单次请求，与服务日志中的编号一致。[响应样例](../fixtures/)使用固定编号，实际请求各自分配新编号。

| 查询 | `status` | `source` | `results` |
| --- | --- | --- | --- |
| 内置命中样例 | `ready` | `fixture` | 预设顺序，最多 6 项 |
| 内置空结果样例 | `ready` | `fixture` | 空数组 |
| 固定样例模式下上传其他合法图片 | `algorithm_pending` | `none` | 空数组，该模式只识别已登记的样例 |
| 索引检索 | `ready` | `lsh` | 余弦相似度降序，同分按数字 ID 升序。无候选时返回空数组 |

每个结果包含从 1 开始的 `rank`、`image_id`、`thumbnail_url` 和 `cosine_score`。余弦分数范围为 −1 到 1，未计算时为 `null`。页面按服务端返回顺序展示。

索引模式可返回以下统计信息。

- `candidate_count` 是排除自身、去重后进入精排的图片数。候选率为该数值除以图库总数，改变 `k` 不影响候选数。
- `signature_scan` 仅用于 `angular`。`count` 为扫描条数，包含查询本身。`bits` 为签名位数，`radius` 为汉明距离上限，包含边界。默认 1,280 位签名的上限为 576。服务先扫描全部签名，再对通过筛选的图片做余弦重排。
- `recall_at_100` 是精确余弦前 100 名中进入候选集的比例。向图库服务传入 `--measure-recall` 才会计算。排除自身后不足 100 张时省略该字段。精确排名只用于评测。

## 错误处理

输入错误返回 HTTP 400。以下示例对应损坏的图片。

```json
{
  "request_id": "example-invalid_image",
  "error": {"code": "invalid_image", "message": "图片已损坏或不是有效图片。"}
}
```

| 错误码 | 触发条件 |
| --- | --- |
| `missing_input` | 未提交输入、只提交空 `image_id`，或请求类型不符合要求 |
| `ambiguous_input` | 同时提交 `image` 和 `image_id`（含空值），或重复提交任一输入字段 |
| `unknown_image_id` | 样例 ID 未登记或传入了文件 |
| `invalid_image` | 空文件、损坏或截断的图片，或 `image` 不是文件 |
| `unsupported_image_format` | 文件可识别，但格式不在支持范围内 |
| `image_too_large` | 图片超过 10 MiB，或请求体超过 10 MiB 加 64 KiB |
| `image_too_many_pixels` | 解码像素数超限 |
| `invalid_k`、`invalid_m` | 字段重复、为空、传入文件或超出允许范围 |
| `invalid_mode` | 模式为空、重复、传入文件、不受支持，或将 `angular` 与 `m` 一起提交 |

服务内部错误返回 HTTP 500 和 `internal_error`。只有成功响应中的 `ready` 和空结果数组表示检索完成且没有匹配。

## 固定样例

[媒体清单](../media/manifest.json)登记文件名、ID、尺寸和 SHA-256。[样例检索器](../providers/fixture.py)按原始文件摘要识别输入，上传同一文件和按 ID 查询的结果一致。重新编码可能改变摘要。图片的生成和裁剪参数见[媒体说明](../media/README.md)。

| 查询 ID | 文件 | 完整结果顺序 |
| --- | --- | --- |
| `query-hit` | [query-hit.png](../media/query-hit.png) | `ref-02, ref-05, ref-08, ref-03, ref-09, ref-01` |
| `query-empty` | [query-empty.png](../media/query-empty.png) | `[]` |

`k=1` 时命中样例只返回 `ref-02`，`k=5` 时返回前五张。完整响应见[命中](../fixtures/search_ready.json)、[空结果](../fixtures/search_empty.json)、[普通图片](../fixtures/search_algorithm_pending.json)和[错误示例](../fixtures/search_error.json)。

## 近重复图对与实验记录

图对的 `left` 和 `right` 都含 `image_id`、`title`、`thumbnail_url`。默认[演示图对](../fixtures/duplicates.json)使用 `ref-02` 和它的裁剪调色变体 `ref-05`，`hamming_distance` 与 `threshold` 均为 `null`。[默认实验记录](../fixtures/experiments.json)的 `source` 为 `none`，`runs` 为空。

### 图库索引

- E7 的 `pairs` 合并 pHash 和 SimHash 两路通过阈值的图对。`cluster_id` 标识连通簇，`method` 标识命中方法，`verified` 表示是否符合标注。`threshold` 是 pHash 汉明距离上限，`cosine_threshold` 是余弦相似度下限。以 `control_` 开头的变换类型表示本地生成的对照图。
- 导出几何校验结果后，响应增加 `geometry_pairs`，每个变体最多对应一张原图。第一名的几何一致图块数 `support` 至少达到 `min_support`，且不低于次名 `runner` 的 `margin` 倍。此时 `threshold=null`，汉明距离仅供参考。
- 实验接口以 `source=csv` 返回[支持的实验表](../providers/read_views.py)中的记录。`exp`、`tier`、`file` 标明实验、档位和文件。较长的投影种子按字符串传输。E2 的单探针实测行按 `(b, r)` 关联理论预测。

### 独立桶表索引

配置结果目录后，E11 以 `source=e11` 返回 `clusters` 和 `pairs`，包括相似度阈值、分组标签和缩略图。实验表以 `source=results` 返回文件表头与数据行。缺少对应结果时返回 `source=none` 和空数组。两种格式的启动方式见[索引接入](provider_integration.md)。

## Python 接口

[接口定义](../providers/interfaces.py)中，`QueryImage.from_bytes` 会校验和解码图片，按 EXIF 方向转正并提供 RGB 像素。`SearchProvider.search(query, k)` 返回有序的 `SearchOutcome`。下面的例子可以在项目根目录执行。

```python
from pathlib import Path
from demo.providers import FixtureSearchProvider, ImageCatalog, QueryImage

catalog = ImageCatalog()
provider = FixtureSearchProvider(catalog=catalog)
query = catalog.query_from_id("query-hit")
uploaded = QueryImage.from_bytes(Path("demo/media/query-hit.png").read_bytes())
assert provider.search(query, 5) == provider.search(uploaded, 5)
```

检索器可将特征提取、候选生成和重排分别交给 `FeatureExtractor`、`CandidateRetriever` 和 `Reranker`。特征应为非空的有限值向量。候选 ID 需要去重，索引损坏或特征提取失败时应报告错误。具体实现见[图库检索器](../providers/gallery.py)和[桶表检索器](../providers/lsh.py)。
