# LSH 图像检索浏览器演示

## 启动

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
