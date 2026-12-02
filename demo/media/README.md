# 本地图片测试资源

8 张 RGB PNG 均由 `generate.py` 用 Pillow 的几何绘图直接生成，用于检索接口和缩略图的测试。固定结果顺序是样例适配器的约定，尚未计算相似度。

从仓库根目录运行 `python demo/media/generate.py` 可重建图片与 `manifest.json`。生成器会逐张解码、校验尺寸与 SHA-256，检查文件与像素摘要互不重复，并验证裁剪调色关系。同一 Pillow/zlib 环境重建的字节一致；清单记录当前实际文件摘要。

| image_id | 尺寸 | 用途 |
|---|---|---|
| query-hit | 720 × 480 | 有结果的本地查询样例；上传同一文件应返回相同顺序 |
| query-empty | 600 × 600 | 已查询但无匹配的样例 |
| ref-02 | 960 × 600 | 蓝色山湖原图，第一项结果与去重对左图 |
| ref-05 | 420 × 520 | 上述原图的真实裁剪调色变体，第二项结果与去重对右图 |
| ref-08 | 640 × 640 | 正方形海岸灯塔 |
| ref-03 | 512 × 768 | 竖向林间小径 |
| ref-09 | 1000 × 560 | 横向沙丘落日 |
| ref-01 | 640 × 480 | 横向草地山谷 |

资源 URL 为 `/media/<image_id>.png`。清单用 `images[].image_id` 标识图片，`role` 为 `queries` 或 `results`；`queries.hit/empty` 指向两张查询图。`ordered_result_ids` 固定为 `ref-02, ref-05, ref-08, ref-03, ref-09, ref-01`。

`ref-05` 由 `ImageEnhance.Color(ref_02.crop((240, 50, 660, 570))).enhance(1.2)` 生成。Pillow 裁剪坐标右侧、底侧不包含在内；无缩放。清单的 `duplicate_pair` 保存这些参数，使用同一对资源，不新增同摘要别名。该图对仅演示已知变体，未计算汉明距离或判断阈值。
