# LSH-image 贡献指南

本文件供使用 AI 编程工具的贡献者在仓库根目录查阅。项目目标、算法选择和验收指标以[《开发手册 v2.0》](docs/LSH图像检索-开发手册v2.0.md)为准。挑选任务前，先查看[项目现状与待实现功能](docs/项目现状与待实现功能.md)，区分已经可以运行的演示和仍待实现的算法。

## 按任务找到入口

| 修改内容 | 实现位置 | 验证重点 |
| --- | --- | --- |
| 上传、样例查询与 HTTP 错误 | [Flask 应用](demo/app.py)、[API 契约](demo/contract/api_contract.md) | 上传文件和选择同一内置图片应走相同的检索路径。保留请求编号和约定的错误码。 |
| 接入真实检索器 | [检索协议](demo/providers/interfaces.py)、[样例实现](demo/providers/fixture.py)、[接入说明](demo/contract/provider_integration.md) | 实现 `SearchProvider.search(query, k)`，通过 `create_app(provider=...)` 注入。用反序测试检索器检查服务端和页面排序是否一致。 |
| 修改图片、近重复图对与实验视图 | [媒体清单](demo/media/manifest.json)、[响应样例](demo/fixtures/)、[媒体生成说明](demo/media/README.md) | 更新图片时核对尺寸、摘要和缩略图 URL。图对信息由资源目录提供，尚未计算的距离和阈值使用 `null`。 |
| 修改结果卡片、重试或小屏布局 | [页面模板](demo/templates/index.html)、[前端脚本](demo/static/js/)、[样式](demo/static/css/) | 在桌面和窄屏检查上传、空结果、失败重试与图片顺序。[浏览器演示步骤](docs/browser-demo.md) |

## 本地复验

在仓库根目录按 [README](README.md#本地运行) 建立虚拟环境，然后运行单元测试。

```bash
python -m unittest discover -s tests -v
```

改动路由、输入校验或读取接口时，在一个终端启动服务。

```bash
python -m demo.app --host 127.0.0.1 --port 5000
```

在另一个已激活同一虚拟环境的终端执行以下检查。JSON 结果会写入已被 Git 忽略的 `test-output/`。

```bash
mkdir -p test-output
python tests/http_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/search.json"
python tests/http_read_views_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/views.json"
```

改动提供者或页面排序时，再按[浏览器复验说明](demo/contract/provider_integration.md)运行默认与反序两个服务。两者在相同查询下应显示各自返回的顺序。

## 开发算法时

- 默认检索器按文件摘要识别样例，命中时使用 `source=fixture`。普通合法图片当前返回 `algorithm_pending` 和 `source=none`。真实索引完成查询后使用 `source=lsh`，零匹配可返回 `ready` 和空结果。
- 第一个端到端检查点是在同一批 Holidays 查询和干扰图上，对照暴力余弦与 SimHash 候选重排后的 Top-k。按手册第 8、9 节分别记录 mAP、候选召回率和候选率，连同数据规模、特征配置和随机种子保存。
- 交付新算法时，在[项目现状](docs/项目现状与待实现功能.md)中注明可复现的命令与实测结果。保留固定样例，以便复验 HTTP 接口和浏览器交互。
