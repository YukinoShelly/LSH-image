# E1–E14 实验索引

按问题查找脚本和结果。命令从仓库根目录运行，例如 `python -m experiments.e03_end_to_end --help`。准备输入和环境见[复现指南](../docs/实验复现与验证.md)，结论与限制见[总报告](../docs/reports/README.md)。

## 图像检索

| 实验 | 入口脚本 | 结果 |
| --- | --- | --- |
| E1 特征选择与消融 | [特征评测](e01_feature.py) | [模型对照](../results/e01_feature_selection.csv) · [S/M](../results/metrics_e01.csv) · [MINI](../results/e01_ablation_mini.csv) · [白化](../results/e02_whitening.csv) |
| E2 分带与探针 | [理论预测](e02_simhash_params.py) · [Spark 实测](e02_measured.py) · [探针网格](e02_probe_grid.py) | [理论网格](../results/params_grid_s.csv) · [预测误差](../results/e02_params_s_report.json) · [实测](../results/e02_measured_s.csv) · [S](../results/e02_probe_grid_s.csv) · [M](../results/e02_probe_grid_m.csv) |
| E3 分带与二次筛选 | [分带查询](e03_end_to_end.py) · [二次筛选](e03_binary_filter.py) | [分带指标](../results/metrics_e03.csv) · [Spark 阶段统计](../results/spark_metrics_e03.json) · [精排比例](../results/e03_binary_filter.csv) |
| E3 全库签名扫描 | [NumPy](e03_angular.py) · [Spark](e03_angular_spark.py) | [投影结果](../results/e03_angular.csv) · [Top-100 顺序核对](../results/e03_angular_spark.csv) |
| E9 随机投影稳定性 | [多种子复测](e09_stability.py) | [五次结果](../results/e09_stability_s.csv) · [汇总](../results/e09_stability_s_report.json) |

## 分布式性能

| 实验 | 入口脚本 | 结果 |
| --- | --- | --- |
| E4 建索引规模 | [规模测试](e04_scale.py) | [真实与合成向量](../results/e04_scale_s.csv) · [合成参数](../results/synth_xl_report.json) |
| E5 并行度 | [分区与 Worker](e05_parallelism.py) | [建索引耗时](../results/e05_parallelism_s.csv) · [CPU 对照](../results/e05_cpu_probe.csv) |
| E8 大桶处理 | [桶内配对](e08_skew.py) | [桶大小](../results/e08_bucket_tail_s.csv) · [配对成本和边保留率](../results/e08_skew_s.csv) |
| E10 重排策略 | [广播与连接](e10_rerank_mode.py) | [耗时和排序](../results/e10_rerank_s.csv) |
| E14 单机与 Spark | [查询基线](e14_baselines.py) | [耗时和吞吐量](../results/e14_baselines_s.csv) · [计时范围](../docs/reports/分布式设计.md#e14-单机与-spark-的查询性能) |

E5 比较同一个 Spark 作业改变分区数和 Worker 数后的耗时。E14 比较两种执行方式处理同一批查询的耗时，两者计时范围不同。

## 算法与系统对照

| 实验 | 入口脚本 | 结果 |
| --- | --- | --- |
| E6 相似度度量 | [MinHash 与 SimHash](e06_minhash_vs_simhash.py) | [广义 Jaccard 与余弦](../results/e06_comparison_s.csv) |
| E12 建桶实现 | [计时脚本](e12_mapreduce.py) · [Java MapReduce](mapreduce/) | [耗时与通信量](../results/e12_mapreduce_s.csv) · [桶内容核对](../results/e12_mapreduce_s_report.json) |
| E13 MLlib | [距离与召回测试](e13_mllib.py) | [MINI 对照](../results/e13_mllib_mini.csv) |

## 近重复检测与聚类

| 实验 | 入口脚本 | 结果 |
| --- | --- | --- |
| E7 Copydays 副本识别 | [阈值扫描](e07_neardup.py) · [几何校验](e07_geometry.py) | [精确率与召回率](../results/e07_pr_copydays.csv) · [最佳 F1](../results/e07_summary_copydays.csv) · [校验结果](../results/e07_geometry.csv) |
| E11 连通分量 | [聚类实验](e11_cc.py) | [阈值与簇统计](../results/e11_cc_s.csv) · [MIH 聚类摘要](../results/clusters_mih_s_report.json) |

## 在线核验

按[服务验证步骤](../docs/实验复现与验证.md#接口与浏览器验证)启动真实图库。用 [check_online](check_online.py) 核对[分带检索](../results/c05_online_s.csv)，用 [check_angular](check_angular.py) 核对[签名扫描](../results/c05_angular_s.csv)。[参考实现](retrieval_reference.py)用于独立计算检索结果。
