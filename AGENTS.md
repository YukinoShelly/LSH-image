# 贡献指南

## 开发环境

按 [README](README.md#本地运行) 创建并激活虚拟环境。涉及特征、索引或评测时，安装完整依赖。Spark 作业另需配置 [Java 和 Spark](docs/环境与集群部署.md)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

缺少 PySpark 或部分对照库时，测试会标记为 `skipped`。修改对应模块时，请在具备相应依赖的环境中复测。

## 如何验证改动

| 改动 | 检查方法 |
| --- | --- |
| 图片上传与参数校验 | 上传 [query-hit.png](demo/media/query-hit.png)，再用 `image_id=query-hit` 查询。两者应返回相同排序，错误请求应带有[约定的错误码](demo/contract/api_contract.md)和独立请求编号。 |
| 图片和图对 | 按[媒体说明](demo/media/README.md)核对尺寸、SHA-256 和裁剪参数，检查[清单](demo/media/manifest.json)与[接口样例](demo/fixtures/)是否一致。 |
| 检索器和页面排序 | 用[反序检索器](demo/contract/provider_integration.md#默认与反序提供者复验)核对页面顺序，按[浏览器演示](docs/browser-demo.md)检查窄屏、空结果和重试。 |
| 哈希算法和分布式查询 | 用相同图片、白化参数和随机种子对照离线与在线结果。分别记录候选数、Recall@100 和 mAP，注明数据档位和参数。见[实验复现](docs/项目现状与待实现功能.md)。 |

启动默认服务后，可以在另一个终端运行 HTTP 检查。以下命令使用 Bash。

```bash
mkdir -p test-output
python tests/http_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/search.json"
python tests/http_read_views_smoke.py --base-url http://127.0.0.1:5000 --output "$PWD/test-output/views.json"
```

## 提交文件

- 提交代码、测试、固定样例、必要的图表和实验摘要。`results/` 按[路径约定](docs/路径约定.md)存放 CSV 和 JSON，保留可复现的参数和统计口径。发布前把个人主目录换成 `~`。
- 数据集、模型权重和索引放在 `data/` 或仓库外。运行日志、浏览器截图和临时测试输出放在 `test-output/`。凭据保存在本机。
- 更新离线依赖时保留对应的许可证和声明，例如 [ECharts 的 LICENSE](demo/static/js/vendor/LICENSE) 和 [NOTICE](demo/static/js/vendor/NOTICE)。
- 提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`，确认没有无关文件或整篇换行符变更。
