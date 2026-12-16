# LSH 图像检索浏览器演示

## 优化模式手测

1. 打开[签名筛选](http://127.0.0.1:5056/?mode=angular)。首张样例扫描 32,098 条签名，有 871 张进入精排，召回率为 100%。将返回张数改为 1，候选数应保持不变。
2. 切回多探针，拖动滑块，再切回签名筛选。两种模式分开统计，重新上传相同文件应得到同序结果。
3. 打开[局部几何校验](http://127.0.0.1:5056/?view=duplicates&verify=geometry)。在两种匹配方式间切换，勾选“只看误匹配”查看剩余的强变换误报。几何校验的裁剪组没有误报，筛选后应提示没有符合条件的图对。
4. 在[实验记录](http://127.0.0.1:5056/?view=experiments)里选择 E3 的签名筛选查看五种投影，选择 E7 的几何校验查看开发集、留出集及原图移除实验。缺少几何图对时先按[优化复验](项目现状与待实现功能.md#优化复验)重新导出。

## 三分钟演示

已有本地数据时在项目根目录执行 `./demo/start_local.sh`，默认端口 5056。脚本需要预先导出的 S 档索引。换机器时先按 [README](../README.md#从原始图像复现) 和 [数据来源](../data_prep/download.md) 重建数据。以下数字只适用于本次 32,098 张图的 S 档索引。

| 时间 | 操作 | 核对项 |
| --- | --- | --- |
| 0:00–0:45 | 打开[以图搜图](http://127.0.0.1:5056/?k=10)，选图库样例 1，再上传同一张打包图 `Holidays-10000000.jpg` | `source=lsh`，排除自身，前两张为 10000001 和 10000002 |
| 0:45–1:20 | 固定图片，依次拖动 m 到 0、1、2，再切换 Top-1 | 候选数依次为 4,212、7,685、10,802。Recall@100 依次为 65%、80%、87%。Top-1 与原排序的第一张一致 |
| 1:20–2:15 | 打开[近重复对照](http://127.0.0.1:5056/?view=duplicates)，选强变换、簇 30000013 | 点击大图或按空格。原图 30000955 与两个变体的汉明距离为 30 和 22，余弦分别为 0.8747 和 0.9673，均由 SimHash 命中 |
| 2:15–2:35 | 勾选“只看误匹配”，选簇 20000166 | 两张仙人掌图主题相近，余弦 0.8177，来源不同。取消勾选可继续浏览 153 个有边簇 |
| 2:35–3:00 | 打开[实验记录](http://127.0.0.1:5056/?view=experiments) | E2 比较单探针理论与实测，E3 观察新增探针的代价，E4 区分合成向量和真实图库，E5 可换算法，E1 可换档，E7 可换变换类型，E6 和 E8–E13 提供算法、资源与独立对照数据。E3 选择“二次筛选”可分别查看原始候选率和重排比例 |

E2 衡量候选集对标注正例的覆盖率。E3 与在线页的 Recall@100 衡量候选集与精确检索前 100 名的重合比例。E7 的分母是每个变换类型的查询总数，图上横轴为召回率、纵轴为精确率。两路并集采用同一组配对阈值，图表下方可核对每个点的误报和漏检。

### 自动核对

在已运行真实检索服务的情况下执行。必须使用导出时的特征与打包图片。样例 JPEG 也可通过“样例 1”的媒体地址保存，使用原图重新压缩会影响特征和自身排除。

```bash
export LSH_DATA_ROOT="$PWD/data/full" LSH_FEATURES_DIR="$PWD/data/full/features"
# 本机仅为复验保留了 Holidays 查询图，完整重新打包后会直接使用 data/full/parquet。
if [ ! -d "$LSH_DATA_ROOT/parquet/holidays" ] && [ -d "$LSH_DATA_ROOT/verification/parquet/holidays" ]; then
  export LSH_DATA_ROOT="$LSH_DATA_ROOT/verification"
fi
python -m experiments.check_online --tier S --url http://127.0.0.1:5056/ --step 10 --out test-output/online
node tests/browser_multiprobe_smoke.cjs http://127.0.0.1:5056/
node tests/browser_results_smoke.cjs http://127.0.0.1:5056/
python -m tests.verify_live
```

Python 检查重新建 Spark 索引、计算精确前 100 名，并实际上传二进制图片。本轮在 PySpark 3.5.3 和 4.2.1 下分别重跑，结果相同。浏览器检查需要 Playwright 与 Chromium，必要时通过 `BROWSER_EXECUTABLE` 指定本地浏览器。

## 多探针检索手测

先按[真实图库检索](../demo/contract/provider_integration.md#真实图库检索)导出索引。需要对照召回率时，在启动命令中加上 `--measure-recall`。这会额外计算全库精确余弦前 100 名，做性能测试时请关闭。

```bash
python -m demo.app --provider lsh --index-dir data/web-s --port 5055 --measure-recall
```

1. 打开[真实检索页](http://127.0.0.1:5055/?k=10)，选择一张样例或上传一张照片。确认来源为 `source=lsh`，初始 `m=0`。
2. 在同一张图上把滑块依次调到 1 和 2。每个分带会多查 1 或 2 个相邻桶。跨桶去重并排除自身后，候选数和候选率应保持或增加。召回率@100 衡量这批候选覆盖了多少张精确前 100 名图片，分母始终为 100。
3. 保持图片和 m 不变，切换返回张数 10、5、1。核对排序前缀相同，候选数、候选率与召回率保持一致。拖回 0 应恢复第一步的指标。
4. 快速切换档位，确认只显示最后一次选择的结果。请求出错时应清空上次的数值，重试沿用原图、m 和返回张数。

配有样例、每带至少两位、排除自身后至少有 100 张图的索引可运行浏览器复验。在已配置 Playwright 和 Chromium 的环境中执行 `node tests/browser_multiprobe_smoke.cjs http://127.0.0.1:5055/`。

## 启动固定样例

在项目根目录激活虚拟环境，安装依赖后启动 Flask。

```bash
python -m demo.app --host 127.0.0.1 --port 5000
```

打开 [检索首页](http://127.0.0.1:5000/)。在 Chromium 开发者工具的「网络」面板中勾选「保留日志」，便于对照请求。其他 Linux 环境可按仓库说明创建虚拟环境。[Linux 启动说明](../README.md#本地运行)

## 桌面与窄屏

先在 1440 像素宽的浏览器窗口操作，再切到 390 像素宽复做。桌面查询图在结果左侧，窄屏查询图在结果上方。

1. 点「一键试搜样例」，再拖入或选择仓库中的 `demo/media/query-hit.png`。确认两次查询预览一致，`k=10` 时均按 `ref-02`、`ref-05`、`ref-08`、`ref-03`、`ref-09`、`ref-01` 的顺序显示，并能点开大图。切到 `k=5` 或 `k=1`，页面分别显示前五项或首项。
2. 展开两次 `POST /api/search`。点击样例提交 `image_id`，上传提交 `image`，两者都带 `k`。核对页面请求编号、JSON 的 `request_id` 和 Flask 的 `search_response` 日志。结果来源为 `fixture`，未计算的分数留空。
3. 选择「雪原空结果查询样例」，确认页面显示零匹配。上传普通照片，确认保留原图预览并显示算法待接入。上传损坏的 PNG，确认请求返回 HTTP 400 和 `invalid_image`，页面提供重试入口。
4. 保持 `k=5`，在「网络」面板切到离线，上传 `query-hit.png`。出现连接错误后恢复联网，点「按原查询重试」。确认原图和 `k=5` 保留，页面显示五张。再上传一次同一文件，确认顺序相同且响应使用新的 `request_id`。
5. 打开「近重复对照」，用原图、变体按钮或在画框聚焦时按空格，核对同一画框内的 `ref-02` 和 `ref-05`。汉明距离和阈值显示「未计算」。打开「实验记录」，确认页面显示「尚无实验记录」，接口返回 `source=none` 与 `runs=[]`。

可在另一个终端进入同一仓库根目录，生成第 3 步用到的测试文件。

```bash
sample_dir=$(mktemp -d)
python - "$sample_dir" <<'PY'
from pathlib import Path
import sys

from PIL import Image

directory = Path(sys.argv[1])
Image.new("RGB", (37, 29), "#6a9974").save(directory / "ordinary.png")
(directory / "damaged.png").write_bytes(Path("demo/media/query-hit.png").read_bytes()[:32])
print(directory)
PY
```

复验时保存两种屏宽的截图、上传请求与响应、重试后的响应，以及对应的 Flask 日志。更换检索适配器时，可用同一套步骤核对页面是否保持服务端的新排序。[测试适配器复验步骤](../demo/contract/provider_integration.md)
