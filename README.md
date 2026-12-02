# LSH-image

项目以《LSH 图像检索开发手册 v2.0》为总纲。数据集、三类 LSH 算法、Spark RDD 实现路线、实验优先级和验收指标均以手册为准。[阅读完整开发手册](docs/LSH图像检索-开发手册v2.0.md)

一个本地运行的图像检索演示，支持上传图片、按样例检索、切换返回张数和对照近重复图像。Flask 在同一地址提供页面、JSON API 和图片资源。

默认检索器通过 SHA-256 识别内置查询图。`query-hit.png` 对应六张有序结果，`query-empty.png` 对应空结果。其他合法图片会显示“真实检索算法待接入”。当前没有训练模型、LSH 索引或实验成绩。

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
| `GET /api/experiments` | 获取实验列表，目前为空 |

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

- [API 契约与错误码](demo/contract/api_contract.md)
- [检索适配器与浏览器测试](demo/contract/provider_integration.md)
- [浏览器演示步骤](docs/browser-demo.md)
- [算法设计与实验计划](docs/algorithm-design.md)
- [项目现状与待实现功能](docs/项目现状与待实现功能.md)
- [AI 编程工具贡献指南](AGENTS.md)
