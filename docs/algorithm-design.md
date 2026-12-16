# 图像检索与近重复检测的算法设计

图像检索先用哈希签名缩小候选集，再对候选向量计算精确余弦。近重复检测还需要判断两张图片是否来自同一原图。对于裁剪、压缩和复杂变换，模型分别利用全局向量、感知哈希和局部图块的位置关系。

[开发手册](LSH图像检索-开发手册v3.0.md)列出了各模块、数据格式和运行命令。本文解释候选生成、参数选择以及如何读懂不同实验中的召回率。

## 1. 特征空间与检索基线

在 [E1 的 S 档模型对照](../results/e01_feature_selection.csv)中，DINOv2 ViT-S/14、CLIP ViT-B/32、ResNet-50 + GeM 的全排序 mAP 分别为 0.8695、0.8388、0.8043。后续检索使用 DINOv2 的 384 维全局向量。

### PCA 白化

设每行 `x` 是一个已归一化的图像向量。拟合白化矩阵时只选取干扰图，避免将 Holidays 查询和正例用于训练。每个分区计算样本数、向量和及矩阵乘积，随后用 `treeReduce` 分别求和。

```text
n = Σ nᵢ
s = Σ Xᵢᵀ 1
S = Σ Xᵢᵀ Xᵢ
μ = s / n
C = S / n − μ μᵀ
C = U Λ Uᵀ
P = U[:, :D] · diag(1 / sqrt(max(λⱼ, 0) + ε))
z = L2((x − μᵀ) P)
```

[白化实现](../features/whiten.py)按特征值降序取前 `D = 256` 个方向，`ε = 10⁻⁶`。特征向量的正负号由绝对值最大的分量确定。查询和图库复用 `μ`、`P`，最终的点积等于余弦相似度。

白化会改变近邻顺序。[同批消融](../results/metrics_e01.csv)中，S 档 mAP 从 0.8699 升至 0.8721，M 档从 0.8520 降至 0.8502。因此衡量哈希损失时，应对同一批白化向量做暴力检索。

### 暴力检索

[eval/brute_force.py](../eval/brute_force.py) 按查询分块计算 `X_query @ X_gallery.T`，排除查询自身后排序。默认每批 64 个查询，保存前 100 名的 ID 和分数，并分别记录查询与标注正例、随机库图的余弦分布。`--faiss` 用 `IndexFlatIP` 对照近邻集合。

## 2. SimHash 与分带

### 单比特碰撞

从标准多元正态分布独立抽取法向量 `w`，令 `h(x) = 1[wᵀx ≥ 0]`。对单位向量 `x` 和 `y`，记 `s = xᵀy`，夹角 `θ = arccos(s)`。法向量在两向量张成的平面内方向均匀。使投影符号相反的两个扇区总角度为 `2θ`，因此

```text
P[h(x) ≠ h(y)] = θ / π
p(s) = P[h(x) = h(y)] = 1 − arccos(s) / π
```

### 分带候选概率

将 `b·r` 位签名切为 `b` 带，每带 `r` 位。对于独立超平面，同一带全部相同的概率为 `p(s)^r`。只要有一带相同就成为候选，因此单探针候选概率为

```text
P_cand(s) = 1 − (1 − p(s)^r)^b
```

固定 `r` 增加带数可以提高命中率，同时增加索引条目。固定 `b` 增加每带位数则会降低碰撞概率。常用的近似转折点 `b^(−1/r)` 表示单比特碰撞概率，换算成余弦需用 `s = cos(π(1−p))`。

下表列出给定余弦值时成为候选的理论概率。[单元测试](../tests/test_params.py)逐项核对这组数值。

| (b, r) | 签名位数 | s = 0 | s = 0.5 | s = 0.6 | s = 0.7 | s = 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (16, 8) | 128 | 0.061 | 0.471 | 0.634 | 0.804 | 0.938 |
| (32, 8) | 256 | 0.118 | 0.720 | 0.866 | 0.961 | 0.996 |
| (32, 10) | 320 | 0.031 | 0.429 | 0.626 | 0.831 | 0.967 |
| (64, 10) | 640 | 0.061 | 0.674 | 0.860 | 0.971 | 0.999 |
| (64, 12) | 768 | 0.016 | 0.391 | 0.621 | 0.859 | 0.985 |
| (128, 12) | 1,536 | 0.031 | 0.629 | 0.856 | 0.980 | 1.000 |

### 参数选择

[E2](../experiments/e02_simhash_params.py) 扫描 `b ∈ {16, 32, 64, 128}` 和 `r ∈ {8, 10, 12, 14}`。对 `pos_cos` 中的标注正例对计算候选概率的均值，得到预计正例召回率 `R̂`。在 `all_cos_sample` 的随机库图上做同样的计算，得到预计候选率 `Ĉ`。

[理论网格](../results/params_grid_s.csv)中的 `feasible` 只检查预计正例召回是否达到设定下限，默认 95%。在满足该条件的配置中，`(128, 10)` 的预计候选率最低。其预计正例召回率为 96.22%，候选率为 12.57%。[S 档 Spark 实测](../results/e02_measured_s.csv)分别为 95.53% 和 12.63%。两种估计的权重略有不同，理论值对图片对平均，实测值先计算每个查询的正例覆盖比例，再对查询平均。

### 多探针

[probe_keys](../lsh/multiprobe.py) 在每带内选取投影绝对值最小的 `m` 个位置。每次只翻转原码的一位，连同原码共查询 `1+m` 个桶。对 `b = 128`、`m = 2` 的查询，共生成 384 个键，图库仍只为每张图片保留 128 条索引记录。每个桶键的高位保存带号，低位保存带码，即 `(band << r) | code`。

额外探针与原码相关，不能将其视作独立带代入上面的公式。实测网格包含 `m = 0, 1, 2` 共 48 组配置。在正例召回率至少为 95% 的配置中，[S 档](../results/e02_probe_grid_s.csv)最低候选率为 6.76%（128 带、12 位、1 个额外探针），[M 档](../results/e02_probe_grid_m.csv)为 9.81%（128 带、12 位、2 个额外探针）。

[E3 的端到端对照](../results/metrics_e03.csv)固定 M 档的分带参数为 128 带、每带 10 位。额外探针从 0 增至 2 时，候选率从 12.53% 增至 32.30%，重排结果与暴力前 100 名的重合率从 70.99% 升至 94.26%。下图中间一列使用这一重合率，前面的 E2 则按标注正例统计召回。

![M 档 128 带、每带 10 位时的 mAP、前 100 名重合率和候选率](../figures/fig_e03_probes_m.png)

## 3. 两种汉明距离筛选

**桶内二次筛选。** [二次筛选实验](../experiments/e03_binary_filter.py)用 `(b, r, m) = (128, 8, 1)` 生成候选，再用独立的 4,096 位签名按汉明距离排序，最多选 `⌊N/20⌋` 张做余弦重排。M 档原始候选率为 [63.12%](../results/e03_binary_filter.csv)，每次至多重排 2,854 张。这个上限控制余弦计算量，无法减少第一步读取的桶条目。

**全库签名筛选。** [AngularIndex](../lsh/angular.py) 将 `K` 位投影符号压缩成 64 位整数数组。查询时逐行异或并统计置位数，保留距离不超过 `⌊0.45K⌋` 的签名。`K = 1,280` 时每条签名占 160 字节，半径为 576。相似度越高，两个签名之间的预期汉明距离 `K·arccos(s)/π` 越小。

[默认种子的 M 档记录](../results/e03_angular.csv)中，每次查询扫描全部 57,098 条签名，平均 1,446.2 张图片进入精排，覆盖暴力前 100 名的 99.894%。[Spark 版本](../results/e03_angular_spark.csv)在相同种子下与本地实现的 500 组 Top-100 均相符。比较检索开销时应同时报告扫描量和重排量。

## 4. MinHash 与广义 Jaccard

白化向量含有负分量。[MinHash 实现](../lsh/minhash.py)将正负分量分开，按总质量 `Q = 1,000` 量化，再把每个整数计数展开为一组互不相同的元素。

```text
v = [max(z, 0), max(−z, 0)]
cⱼ = round(Q · vⱼ / Σ v)
S(z) = { j · (Q + 1) + t  |  1 ≤ t ≤ cⱼ }
```

同一维上的元素从 1 连续编号，两个集合的交集在该维有 `min(cⱼ, dⱼ)` 个元素，并集有 `max(cⱼ, dⱼ)` 个。因此集合 Jaccard 等于量化计数向量的广义 Jaccard。

```text
J = Σ min(cⱼ, dⱼ) / Σ max(cⱼ, dⱼ)
sigᵢ(z) = min { (aᵢ e + bᵢ) mod (2³¹ − 1)  |  e ∈ S(z) }
```

理想随机排列下，并集中最小的元素等概率来自任意位置。两组签名相等当且仅当这个元素在交集中，故单次碰撞概率为 `J`。用 `K` 个独立排列的签名相等比例估计 `J`，期望为 `J`，方差为 `J(1−J)/K`。代码以线性同余哈希近似随机排列，估计误差还会受到量化和哈希族的影响。

[E6](../results/e06_comparison_s.csv)在 991 对标注正例和相同数量的随机负例上比较均方误差，签名长度依次取 32、64、128、256。检索时分别统计相对于暴力余弦和广义 Jaccard 前 100 名的覆盖率。E6 在内存中逐带比较完整元组，Spark 建桶则通过 [minhash_band_keys](../lsh/banding.py) 将元组折叠为整数。折叠可能引入额外碰撞，分析桶大小时要区分这两种实现。

## 5. pHash 和多索引哈希

对于两个 64 位感知哈希，若汉明距离为 `d`，均匀随机选一位得到相同比特的概率为 `1−d/64`。[多索引哈希](../lsh/mih.py)直接切分为 8 个互不重叠的字节。若每段都不同，距离至少为 8。因此保留所有桶时，距离不超过 7 的任意一对都能在某个桶中相遇。候选对仍需计算完整汉明距离。

这一保证仅适用于给定半径内的哈希码。图片变换可能使感知哈希的距离超过 7。提高校验阈值、截断桶或细分大桶时，不能继续假设所有满足新条件的图对都能被找回。

## 6. Copydays 匹配与几何校验

[E7](../experiments/e07_neardup.py) 将变体作为查询，在原图和干扰图组成的图库中检索。固定阈值的基线合并两组结果，分别为 pHash 汉明距离不超过 7 的图对，以及命中 SimHash 桶且余弦至少为 0.80 的图对。[阈值扫描](../results/e07_pr_copydays.csv)另行记录各方法随阈值变化的精确率和召回率。

[几何校验](../experiments/e07_geometry.py)用于包含旋转、缩放和局部裁剪的图像。它允许全局余弦低于 0.80 的 SimHash 候选进入局部比较，具体步骤如下。

1. 合并 SimHash 桶候选和 pHash 距离不超过 7 的图片，按全局余弦取前 4 张。另留 1 张供移除正确原图的对照实验使用。
2. [提取局部特征](../features/local_patches.py)时将整张图缩放至 224 × 224，在 16 × 16 的网格上取得 DINOv2 图块描述子。
3. [匹配图块](../features/geometry.py)时，仅保留互为最近邻且余弦至少为 0.5 的对应点。按相似度取前 18 对，在两张图中都相距至少 3 格的两组对应点可提出旋转、等比缩放和平移变换。
4. 对所有保留的对应点计算位置误差，误差不超过 1.5 格的点计为支持点。候选图片得分取所有变换中的最大支持数。第一名至少需要 24 个支持点，且得分达到第二名的 1.75 倍，否则不返回匹配。

[官方 strong 组](../results/e07_geometry.csv)有 229 个查询，基线命中 58 个、误报 10 个，几何校验命中 126 个、误报 1 个。几何校验至多返回一张图片，基线允许多张。移除正确原图后，在全部 1,171 次查询中仍有 40 次误认，其中 3 次来自 strong 组。裁剪和 JPEG 组为本地生成的对照数据。

## 7. RDD 流水线与计算成本

设图库有 `N` 张图，查询数为 `q`，向量维度为 `D`，签名长度为 `K`，第 `i` 个查询去重后有 `Cᵢ` 个候选。下表省略排序开销。

| 操作 | 计算量或记录数 | 主要开销 |
| --- | --- | --- |
| 暴力余弦 | `O(qND)` | 每个查询需读取所有向量 |
| SimHash 签名 | `O(NDK)` | 分区内矩阵乘法 |
| MinHash 直接展开 | `O(K · Σᵢ ‖cᵢ‖₁)` | 元素编码、哈希和求最小值 |
| 分带建桶 | `N·b` 条索引记录 | 按桶键重新分区 |
| 多探针 | `q·b·(1+m)` 个查询键 | 查询端分区、连接和候选去重 |
| 签名扫描 | `q·N·⌈K/64⌉` 个 64 位字 | 异或和置位计数 |
| 余弦重排 | `O(D · Σᵢ Cᵢ)` | 广播特征或按 ID 连接 |
| 桶内自连接 | 每桶 `n(n−1)/2` 对 | 大桶中的组合数及跨桶去重 |

### 批量查询与重排

[建桶](../pipeline/build_index.py)后缓存按键分区的索引。[批量查询](../pipeline/query_batch.py)沿用索引的分区数，将查询键与索引连接，再去掉自身和重复的 `(qid, id)`。同一查询的候选会分散到多个分区。各分区先保留局部 Top-k，再按查询合并，避免把完整候选列表集中到单个任务。

`broadcast` 在 Driver 收集特征并广播，`join` 按 ID 连接候选和库向量。对 S 档，单份 256 维 float32 特征矩阵约占 31.35 MiB。[E10](../results/e10_rerank_s.csv)中 8 个查询的 Top-50 集合完全相同，其中一个查询有相邻名次互换，最大分数差约为 1.79 × 10⁻⁷。

### 桶倾斜和连通分量

[自连接](../pipeline/near_dup.py)提供三种策略。`none` 枚举全部桶内图对，`truncate` 跳过整个超限桶，`split` 使用完整签名折叠值的低位细分大桶，再在子桶内配对。后两种策略都可能漏掉原本同桶的图片对。[E8](../results/e08_skew_s.csv)中，桶上限为 200 时，相对于完整配对的边召回率分别为 56.40% 和 93.88%。

[连通分量](../pipeline/connected_components.py)将校验通过的图对视作无向边。每轮把当前标签发给所有邻居，用收到的最小值和自己的标签取最小值，直至所有标签稳定或达到 30 轮。默认每 5 轮设置检查点。由于相似关系不具有传递性，连接同一个中间点的两张图片可能互不相似。[E11](../results/e11_cc_s.csv)同时统计最大簇、纯度和迭代轮数。

### 性能测量

[StageRecorder](../eval/spark_metrics.py) 记录每次实验前后的计数器差值。比较配置时应固定输入、查询量、分区数和缓存状态，区分任务累计时间与整个作业的墙钟时间。[E5](../results/e05_parallelism_s.csv)在 4、8、16、32 个分区下分别比较 1 个和 2 个 Worker，按相同分区数下的单 Worker 时间计算加速比 `T₁/Tₚ` 和并行效率 `T₁/(p·Tₚ)`。

## 8. 参考资料

### 哈希与近似检索

- Indyk & Motwani, [Approximate Nearest Neighbors](https://doi.org/10.1145/276698.276876), STOC 1998.
- Broder, [On the Resemblance and Containment of Documents](https://doi.org/10.1109/SEQUEN.1997.666900), 1997.
- Charikar, [Similarity Estimation Techniques from Rounding Algorithms](https://doi.org/10.1145/509907.509965), STOC 2002.
- Lv et al., [Multi-Probe LSH](https://www.vldb.org/conf/2007/papers/research/p950-lv.pdf), VLDB 2007.
- Norouzi et al., [Fast Exact Search in Hamming Space with Multi-Index Hashing](https://arxiv.org/abs/1307.2982), TPAMI.
- Ioffe, [Improved Consistent Sampling, Weighted Minhash and L1 Sketching](https://doi.org/10.1109/ICDM.2010.80), ICDM 2010.
- [Mining of Massive Datasets 第 3 章](http://infolab.stanford.edu/~ullman/mmds/ch3.pdf)讨论 MinHash、分带和候选概率曲线。

### 图像检索与特征

- Jégou & Chum, *Negative Evidences and Co-occurrences in Image Retrieval*, ECCV 2012.
- Radenović et al., [Fine-tuning CNN Image Retrieval with No Human Annotation](https://arxiv.org/abs/1711.02512), TPAMI.
- Oquab et al., [DINOv2](https://arxiv.org/abs/2304.07193), 2023.
- Jégou et al., *Hamming Embedding and Weak Geometric Consistency*, ECCV 2008. Holidays 数据集。
- Douze et al., *Evaluation of GIST Descriptors for Web-scale Image Search*, CIVR 2009. Copydays 数据集。

### 实现与数据来源

- Spark 文档包括 [RDD](https://spark.apache.org/docs/latest/rdd-programming-guide.html)、[Standalone](https://spark.apache.org/docs/latest/spark-standalone.html)、[监控](https://spark.apache.org/docs/latest/monitoring.html)、[调优](https://spark.apache.org/docs/latest/tuning.html)和 [MLlib LSH](https://spark.apache.org/docs/latest/ml-features.html#locality-sensitive-hashing)。
- 模型与图像处理参考 [DINOv2](https://github.com/facebookresearch/dinov2)、[torchvision](https://pytorch.org/vision/stable/models.html)、[OpenCLIP](https://github.com/mlfoundations/open_clip)、[CNN Image Retrieval](https://github.com/filipradenovic/cnnimageretrieval-pytorch) 和 [ImageHash](https://github.com/JohannesBuchner/imagehash)。
- 检索与评测参考 [datasketch](https://github.com/ekzhu/datasketch)、[FALCONN](https://github.com/FALCONN-LIB/FALCONN)、[FAISS](https://github.com/facebookresearch/faiss)、[ANN Benchmarks](https://github.com/erikbern/ann-benchmarks) 和 [RevisitOP](https://github.com/filipradenovic/revisitop)。
- 各数据集的原始出处、镜像、校验和与使用范围见[数据来源说明](../data_prep/download.md)。
