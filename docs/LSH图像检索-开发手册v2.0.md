# 基于 Spark RDD 的 LSH 大规模图像检索与近重复检测 · 开发手册 v2.0

| 项目 | 内容 |
|---|---|
| 课程 | 《大数据原理与技术》课程大实验 |
| 要求 | 机器学习/统计分析类算法；侧重算法分析；基于分布式计算框架实现 |
| 团队 / 周期 | 3 人 / 10 天 |
| 成员（学号） | A：（待填） B：（待填） C：（待填） |
| 计算框架 | PySpark RDD（单机 Standalone：1 Master + 2 Worker） |
| 核心算法 | LSH 三族：SimHash（随机超平面，余弦）、MinHash（多重集展开，广义 Jaccard）、Bit-sampling + 多索引哈希（汉明） |
| 文档版本 | v2.0（取代 v1.1 方案书与《图像选题对比与推荐》） |

> **v2.0 相对 v1.1 的核心变化**
> 1. **以准确率为第一目标**：主特征从 pHash/颜色直方图换成**预训练深度网络全局特征 + PCA 白化**，LSH 只负责生成候选，最后用精确余弦重排。
> 2. **LSH 族与特征一一匹配**：SimHash 对应余弦，MinHash 对应广义 Jaccard（通过多重集展开把向量变成集合），Bit-sampling/多索引哈希对应 pHash 的汉明距离。
> 3. **(b, r) 参数按族分别设计**，并用"候选数 / 召回的理论预测 vs 实测"作为算法分析主线。
> 4. **数据改为"真实基准 + 大量干扰图"**，不再用几百倍增强去堆规模。
> 5. **算子链补全**：写清全部 3 次 Shuffle、批量查询用 co-partitioned join、截断大桶处理倾斜。
> 6. 按 Must / Should / Could 划分范围，**不搭局域网集群**（见附录 C）。

---

## 目录

1. 目标与验收标准
2. 总体架构
3. 技术栈与环境
4. 数据
5. 特征层
6. 算法层：三族 LSH（含推导要点）
7. 分布式实现：RDD 算子链与关键代码
8. 评测体系
9. 实验矩阵（按优先级）
10. 工程规范与目录结构
11. 10 天 × 3 人开发计划
12. 风险与降级
13. 报告与答辩结构
14. 参考开源项目、数据集、论文（含链接）
15. 附录 A：公式速查　附录 B：常见坑　附录 C：局域网集群评估

---

## 1. 目标与验收标准

### 1.1 要解决的问题

- **检索**：给一张查询图，从几万到十几万张图的库里返回 Top-k 相似图（基准：INRIA Holidays，加干扰图）。
- **近重复检测**：找出库内被裁剪、压缩、调色过的副本，并把它们聚成簇（基准：INRIA Copydays，加干扰图）。
- **要回答的算法问题**：
  - 三族 LSH 的碰撞概率怎么来；
  - (b, r) 怎么选；
  - 召回和候选数能否事先**理论预测**，预测和实测差多少；
  - 分布式成本（Shuffle、倾斜、并行度）花在哪里。

### 1.2 验收指标（目标值，以实测为准）

| 指标 | 定义 | 目标 |
|---|---|---|
| 特征上限 mAP（Holidays） | 暴力余弦检索的 mAP | 尽量高，由特征选型实验决定（文献中预训练深度全局特征在 Holidays 上常见 0.8～0.9 量级） |
| **LSH mAP 损失** | 暴力 mAP − LSH+重排 mAP | **≤ 0.01** |
| LSH Recall@100 | LSH 候选中覆盖暴力 Top-100 的比例 | ≥ 0.95 |
| 候选率 | 平均候选数 / 库大小 | ≤ 5%（库 ≥ 5 万时） |
| 近重复（Copydays，crop+jpeg） | Precision ≥ 0.95 时的 Recall | ≥ 0.90（strong 攻击单独报告） |
| 理论预测误差 | 预测召回 / 候选数 vs 实测 | 相对误差 ≤ 10%，偏差来源要能解释 |

> **准确率 = 特征质量 × LSH 召回 × 重排。** 重排用的是精确余弦，所以只要真正的近邻进了候选集，LSH 的结果就和暴力检索一致。提高准确率的抓手有两个：**特征上限**（第 5 节）和 **LSH 召回**（第 6 节的参数选择 + 多探针）。

---

## 2. 总体架构

```mermaid
flowchart TD
    A["原始图像 Holidays / Copydays / 干扰集"] --> B["预处理: EXIF 转正 + 缩放 + 打包 Parquet(id, group, bytes)"]
    B --> C["mapPartitions 特征提取: 深度全局特征 + pHash"]
    C --> D["分布式 PCA 白化 (treeAggregate 协方差) + L2 归一化"]
    D --> E1["SimHash 签名"]
    D --> E2["MinHash 签名 (多重集展开)"]
    C --> E3["pHash 多索引分段"]
    E1 --> F["flatMap 分带 → partitionBy 建索引 (Shuffle 1)"]
    E2 --> F
    E3 --> F
    F --> G1["批量查询: 查询带键 join 索引 (Shuffle 2) → distinct"]
    G1 --> H1["精确余弦重排 Top-k (broadcast 特征 或 join 特征 Shuffle 3)"]
    H1 --> I1["mAP / Recall / 候选率"]
    F --> G2["自连接: 桶内生成候选对(截断大桶) → distinct"]
    G2 --> H2["校验 → 边 → 迭代连通分量"]
    H2 --> I2["近重复簇 / P-R"]
    F --> J["导出桶表 → Flask Demo 在线查询"]
```

**分工原则**：Spark 负责离线的特征提取、建索引、批量查询、全量评测；Flask 负责在线 Demo，加载导出的桶表和特征。

---

## 3. 技术栈与环境

### 3.1 版本矩阵（全组必须一致）

| 组件 | 版本 | 用途 |
|---|---|---|
| OS | **WSL2 Ubuntu 22.04**（或课程用过的 Linux 虚拟机） | Windows 原生跑 PySpark 需要 winutils，Standalone 启动脚本也只有 bash 版，**不建议原生 Windows** |
| Java | OpenJDK 17 | Spark 运行时 |
| Spark | 3.5.x（`pip install pyspark==3.5.*` 并下载同版本二进制包用于 Standalone） | 计算框架 |
| Python | 3.10 / 3.11 | 主语言 |
| NumPy / Pandas / PyArrow | 最新稳定版 | 分区内向量运算、Parquet 读写 |
| PyTorch + torchvision（CPU 版即可，有 GPU 更好） | 2.x | **仅用于特征提取** |
| Pillow / opencv-python-headless | 最新 | 图像解码、增强、pHash（手写 DCT） |
| Flask + ECharts | 3.x / 5.x | Demo 与实验看板 |
| matplotlib | 最新 | 报告图表 |
| 仅作对照（不进主流程） | datasketch、imagehash、faiss-cpu、scikit-learn、Spark MLlib LSH | 单元测试交叉验证 |

`requirements.txt` 参考：

```text
pyspark==3.5.*
numpy
pandas
pyarrow
pillow
opencv-python-headless
torch
torchvision
pyyaml
requests
tqdm
matplotlib
flask
# ---- 仅测试/对照 ----
datasketch
imagehash
faiss-cpu
scikit-learn
pytest
```

### 3.2 "手写"边界（写进报告的"实现说明"）

| 允许使用库 | 必须手写 |
|---|---|
| 图像解码、预训练网络前向（特征提取属于预处理） | PCA 白化的分布式协方差统计 |
| NumPy 做分区内矩阵乘法 | SimHash / MinHash / Bit-sampling 签名、分带、建桶、多探针 |
| DataFrame **仅用于** Parquet 读写 | 批量查询 join、候选去重、重排、Top-k |
| MLlib / datasketch / FAISS / sklearn **仅用于**正确性对照 | 连通分量、评测指标、Spark 指标采集 |

### 3.3 Spark 运行模式

- **开发调试**：`local[*]`。
- **分布式实验**：单机 Standalone，1 Master + 2 Worker，每个 Worker 分 `cores = 物理核数 / 2`。启动命令：

```bash
$SPARK_HOME/sbin/start-master.sh
SPARK_WORKER_INSTANCES=2 SPARK_WORKER_CORES=4 SPARK_WORKER_MEMORY=6g \
  $SPARK_HOME/sbin/start-worker.sh spark://localhost:7077   # 一条命令起 2 个 Worker
# 浏览器打开 http://localhost:8080 确认 2 个 Worker 均为 ALIVE
```

- 公共配置（`conf/spark.yaml`，由代码读取）：

```python
spark = (SparkSession.builder.appName("lsh-image")
         .master(cfg.master)                          # local[*] 或 spark://localhost:7077
         .config("spark.driver.memory", "6g")
         .config("spark.executor.memory", "5g")
         .config("spark.executorEnv.PYTHONHASHSEED", "0")   # 固定 Python 哈希种子
         .config("spark.eventLog.enabled", "true")          # 留存 Stage/Shuffle 指标
         .config("spark.eventLog.dir", "file:///tmp/spark-events")
         .getOrCreate())
sc = spark.sparkContext
```

---

## 4. 数据

### 4.1 数据集与角色

| 数据集 | 规模 | 角色 | 获取 |
|---|---|---|---|
| **INRIA Holidays** | 1,491 张 / 500 组（每组首张为查询） | **检索主基准**（mAP） | HF 镜像：https://huggingface.co/datasets/galilai-group/INRIA-holidays ；原始页：http://lear.inrialpes.fr/~jegou/data.php（可能已迁移） |
| **INRIA Copydays** | 157 张原图 + 裁剪 / JPEG / strong 攻击变体 | **近重复主基准** | HF 镜像：https://huggingface.co/datasets/galilai-group/INRIA-CopyDays |
| Caltech-256 | 30,607 张 | 干扰图（必需） | https://data.caltech.edu/records/nyy15-4j048 |
| MIRFLICKR-25K | 25,000 张 | 干扰图（必需，Flickr 生活照，与 Holidays 风格接近） | https://press.liacs.nl/mirflickr/ |
| COCO train2017 | 118,287 张（约 18 GB） | 干扰图（扩展档，有时间再下） | https://cocodataset.org/#download |
| 合成特征 | 10⁶ 条 | **只用于性能/规模曲线**，不评准确率 | 由真实特征加扰动生成（4.3 节） |

**规模档位**：

| 档位 | 组成 | 规模 |
|---|---|---|
| S | Holidays + Copydays + Caltech-256 | 约 3.5 万 |
| M | S + MIRFLICKR-25K | 约 6 万 |
| L | M + COCO train2017 | 约 18 万 |
| XL | 合成特征 | 10⁶，仅测性能 |

### 4.2 预处理规范

1. **转正**：先用 `PIL.ImageOps.exif_transpose`。Holidays 里有不少侧躺的图，如果找到人工转正版（rotated/upright 版本）就优先使用；找不到的话，查询端用 4 方向（0/90/180/270°）提特征并取最大相似度（见 5.3 节）。
2. **缩放**：短边缩到 256 后再存，L 档的磁盘占用可控制在约 5 GB。
3. **打包**：所有图片打包成 Parquet，字段为 `id:long, src:string, group:int, is_query:bool, bytes:binary`，每个文件 128～256 MB。**避免 `binaryFiles` 直接读大量小文件**（报告里可以联系 HDFS 小文件问题）。
4. **ground truth**：
   - Holidays：文件名前 4 位是组号，末两位为 `00` 的是查询图，同组其余图为正例；
   - Copydays：变体与原图同组；
   - 干扰图一律设 `group = -1`。
5. **id 规则**：`id = 数据集前缀 × 10^7 + 序号`，全局唯一的 long，方便做整数键。

### 4.3 规模合成（只测性能）

```text
对 L 档的真实白化特征 X（约 18 万 × 256）：
  x' = normalize(x + σ·ε),  ε ~ N(0, I)，σ 取 0.3～0.5
重复生成到 10⁶ 条，并保证每个原向量的副本数 ≤ 5，避免产生人造巨桶
```

报告中注明："XL 档只用于时间、Shuffle 随规模变化的曲线，不参与准确率评估。"

---

## 5. 特征层

### 5.1 主特征选型（D2 用小实验决定，按 Holidays 暴力 mAP 选）

| 候选 | 维度 | 获取方式 | 备注 |
|---|---|---|---|
| **DINOv2 ViT-S/14**（默认首选） | 384 | `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')` | 自监督特征，实例检索能力强；CPU 计算量与 ResNet-50 相当 |
| ResNet-50 + GeM 池化（p=3） | 2048 | torchvision ImageNet 权重，去掉 fc 层，对最后的卷积特征图做 GeM | 经典检索基线，输出非负 |
| CLIP ViT-B/32 | 512 | open_clip | 语义性强，对"同一地点"类检索可能偏语义 |

**选型流程**：在 Holidays（1,491 张）上对每个候选做 "提特征 → L2 → 暴力余弦 → mAP"，每个候选约 5～10 分钟（CPU），选 mAP 最高的。**之后整个项目固定使用这一个特征。**

### 5.2 后处理：PCA 白化（手写分布式，加分点）

```text
x ← L2(x)
μ = mean(x),  C = E[(x−μ)(x−μ)ᵀ]          ← RDD treeAggregate 分布式求和
C = U Λ Uᵀ（在 driver 端用 numpy.linalg.eigh 分解）
P = U_D · Λ_D^(−1/2)                      取前 D 维（D = 256）
x̂ = L2((x − μ) · P)
```

- **白化在干扰集上学习**（Caltech + MIRFLICKR），**不能用 Holidays 学**，否则会有数据泄漏。
- 白化之后特征以 0 为中心，SimHash 碰撞概率才有区分度（未中心化时每位的碰撞概率都 ≥ 0.5）。
- 文献表明白化通常能明显提升检索 mAP（Jégou & Chum 2012；Radenović 2018），**需要做消融对比**。

### 5.3 准确率增强（按性价比排序，都要做消融）

| 手段 | 做法 | 成本 |
|---|---|---|
| PCA 白化 | 见 5.2 | 低 |
| 多尺度特征 | 输入缩放 {1, 1/√2, √2}，三个特征取平均后再 L2 | 特征提取时间 ×3（只对 Holidays/Copydays 和干扰集的子集做也可以） |
| 查询端 4 方向 | 查询图旋转 0/90/180/270° 各算一次相似度，取最大值 | 查询 ×4，库端不变 |
| αQE 查询扩展 | 用 Top-n（n = 2～5）结果按相似度^α 加权与查询平均，重新检索一次 | 查询 ×2 |
| 精确重排 | LSH 候选按精确余弦排序 | 必做 |

### 5.4 辅助特征：pHash（近重复专用）

- 手写 DCT pHash：缩到 32×32 灰度 → 2D-DCT → 取左上 8×8 → 以中位数二值化，得到 64 bit，存成 `long`。
- 用 `imagehash.phash` 对照，单元测试要求逐位一致率 ≥ 99%（插值实现上的差异允许少量不一致）。
- 用途：Copydays 上"便宜但不鲁棒"的基线，以及多索引哈希的精确检索演示。

### 5.5 分布式特征提取

```python
def extract_partition(rows):
    import torch, io
    from PIL import Image, ImageOps
    torch.set_num_threads(1)                     # 每个 task 只用 1 线程，避免与 Spark 并行冲突
    model = load_model()                         # 每个分区只加载一次模型
    batch_ids, batch_imgs = [], []
    for r in rows:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.bytes))).convert("RGB")
        batch_ids.append(r.id); batch_imgs.append(preprocess(img))
        if len(batch_ids) == 32:
            yield from infer(model, batch_ids, batch_imgs); batch_ids, batch_imgs = [], []
    if batch_ids:
        yield from infer(model, batch_ids, batch_imgs)

feats = images_df.rdd.repartition(cfg.n_parts).mapPartitions(extract_partition)  # -> (id, np.float32[d])
```

- L 档（约 18 万张）在 8 核 CPU 上估计需要 2～3 小时，**安排夜间跑**，结果落盘为 `features/*.parquet`。
- 降级方案：如果 Spark 内跑 torch 不稳定，就用同一套函数写成单机多进程脚本离线提取，报告里如实说明。

---

## 6. 算法层：三族 LSH

### 6.1 通用框架：分带（AND-OR 构造）

```text
签名长度 k = b · r：分成 b 个带，每带 r 位/行
单个哈希函数的碰撞概率为 p(s)
带内全部相同（AND）：p^r
任一带相同即成为候选（OR）：P_cand(s) = 1 − (1 − p(s)^r)^b
近似阈值：t ≈ (1/b)^(1/r)
```

### 6.2 SimHash / 随机超平面 LSH（主线，对应余弦）

```text
w_i ~ N(0, I_D),  h_i(x) = 1[w_iᵀx ≥ 0]
P[h_i(x) = h_i(y)] = 1 − θ(x, y)/π,   θ = arccos(cos(x, y))      (Charikar 2002)
```

**推导要点（写进报告）**：随机超平面把 x、y 分到两侧的概率，等于该超平面法向量的投影落在两向量夹角所对应的扇区内的概率，即 θ/π。

**参数的理论表**（白化后随机对的 cos ≈ 0，即 p = 0.5）：

| (b, r) | k | 随机对候选率 | cos 0.5 | cos 0.6 | cos 0.7 | cos 0.8 |
|---|---|---|---|---|---|---|
| (16, 8) | 128 | 6.1% | 0.471 | 0.634 | 0.804 | 0.938 |
| (32, 8) | 256 | 11.8% | 0.720 | 0.866 | 0.961 | 0.996 |
| (32, 10) | 320 | 3.1% | 0.429 | 0.626 | 0.831 | 0.967 |
| (64, 10) | 640 | 6.1% | 0.674 | 0.860 | 0.971 | 0.999 |
| (64, 12) | 768 | 1.6% | 0.391 | 0.621 | 0.859 | 0.985 |
| (128, 12) | 1536 | 3.1% | 0.629 | 0.856 | 0.980 | 1.000 |

**参数选择方法（核心分析点）**：

1. 在 S 档上用暴力检索求出：每个查询与其真实 Top-100 近邻的余弦分布 F_pos，以及与全库的余弦分布 F_all；
2. 理论召回 `R̂(b,r) = E_{s~F_pos}[P_cand(s)]`，理论候选率 `Ĉ(b,r) = E_{s~F_all}[P_cand(s)]`；
3. 在网格 r ∈ {8, 10, 12, 14}、b ∈ {16, 32, 64, 128} 上，**取满足 R̂ ≥ 0.95 且 Ĉ 最小的 (b, r)**；
4. 实测 R 和 C，与预测值画在同一张图上（"理论 vs 实测"图是报告里最有分量的图之一）。

**多探针（Multi-probe，提召回不加表）**：对每个带，找出该带 r 位中 |w_iᵀx| 最小（最接近超平面、最可能翻转）的 m 位，逐个翻转生成 m 个额外探测键。每次查询的探测数从 b 变为 b·(1+m)。实验 m ∈ {0, 1, 2}，对比"加带 vs 加探针"的成本：加带会增大索引和 Shuffle，加探针只增加查询端的工作量。

### 6.3 MinHash（保留，对应广义 Jaccard）

**把实向量变成集合（多重集展开）**：

```text
非负化：v = [max(x̂,0), max(−x̂,0)]（2D 维）；若用 ResNet-GeM 原始特征则天然非负，可省去此步
量化：c_j = round(Q · v_j / Σv)，Q = 1000
集合：S(x) = {(j, t) : 1 ≤ t ≤ c_j}，编码为整数 e = j · Q_max + t
性质：|S(x) ∩ S(y)| = Σ min(c_x, c_y)，|S(x) ∪ S(y)| = Σ max(c_x, c_y)
    ⇒ J(S(x), S(y)) = Σmin / Σmax = 广义 Jaccard（加权 Jaccard）
```

**签名**：

```text
h_i(e) = (a_i · e + b_i) mod p,  p = 2^31 − 1，a_i ∈ [1, p)，b_i ∈ [0, p)
sig_i(x) = min_{e ∈ S(x)} h_i(e)
P[sig_i(x) = sig_i(y)] = J(x, y)        (Broder 1997)
Ĵ = (1/k) Σ 1[sig_i(x) = sig_i(y)],  E[Ĵ] = J,  Var[Ĵ] = J(1 − J)/k
```

- **分析点 1**：画出 k ∈ {32, 64, 128, 256} 时估计误差与理论标准差 sqrt(J(1−J)/k) 的对照。
- **分析点 2（相似度失配）**：评测的 ground truth 用的是余弦，而 MinHash 逼近的是广义 Jaccard。要分别报告"MinHash 相对 Jaccard-暴力 Top-k 的召回"和"相对余弦-暴力 Top-k 的召回"，用这个差值解释 MinHash 为什么不如 SimHash（或者结论相反）。这个分析正是"两族对决"的价值所在。
- **参数**：广义 Jaccard 的取值普遍比余弦低，r 取 3～6，b 用 6.2 节同样的方法来选。

### 6.4 Bit-sampling + 多索引哈希（对应 pHash 汉明距离，近重复专用）

```text
Bit-sampling：h_i(x) = x[随机位 i]，P[碰撞] = 1 − d_H(x, y)/64
多索引哈希（鸽笼原理）：64 位切成 m+1 段，若 d_H ≤ m，则至少有一段完全相同
    ⇒ 对 d_H ≤ m 的查询召回 = 100%（精确）
```

- 取 m = 7，即 8 段 × 8 位，配合 6.2 节的概率型 LSH 做"**精确 vs 近似**"对照。
- 局限要写清楚：64 位容量有限，随机对每段的碰撞率为 1/256，库到 10⁶ 级时候选数会急剧上升。

### 6.5 复杂度与通信量

| 环节 | 计算量 | Shuffle 记录数 |
|---|---|---|
| SimHash 签名 | O(n · k · D) | 0 |
| MinHash 签名 | O(n · k · Q) | 0 |
| 建索引（分带 + partitionBy） | O(n · b) | n · b |
| 批量查询 | O(q · b(1+m)) 次探测 + O(Σ 候选) 次重排（每次 O(D)） | q · b(1+m) + 匹配对数 |
| 自连接候选对 | Σ_桶 \|B\|²/2（截断大桶后有上界） | 候选对数 |
| 暴力检索（对照） | 单查询 O(n · D)；全对 O(n² · D) | — |

**候选数理论预测**：`E[候选对数] = Σ_{i<j} P_cand(s_ij)`。用 S 档上抽样得到的相似度直方图做数值积分，与实测比较。

---

## 7. 分布式实现：RDD 算子链与关键代码

### 7.1 Stage 与 Shuffle 全景

| # | 算子 | 依赖 | 说明 |
|---|---|---|---|
| 1 | `mapPartitions(extract)` | 窄 | 特征提取 |
| 2 | `mapPartitions(stats) → treeReduce` | 窄 + 树形聚合 | 白化统计（结果直接回到 driver，不经过 Shuffle） |
| 3 | `mapPartitions(sign)` → `flatMap(band_keys)` | 窄 | 签名、分带 |
| 4 | `partitionBy(P).cache()` | **宽（Shuffle 1）** | 建索引，之后复用 |
| 5 | 查询端 `flatMap → partitionBy(P)` → `join(index)` | **宽（Shuffle 2，只 shuffle 查询端）** | 索引已按同一分区器分区，形成 co-partitioned join |
| 6 | `distinct` | 宽 | (qid, id) 跨带去重 |
| 7 | 重排：`groupByKey(qid)` + broadcast 特征；或 `join(feats)` | 宽（Shuffle 3） | 库特征 ≤ 约 200 MB 时用 broadcast，否则用 join，**两种都测** |
| 8 | 自连接：`groupByKey(bandKey)` → `flatMap(pairs)` → `distinct` | 宽 | 近重复模式 |
| 9 | 连通分量迭代 `join + reduceByKey(min)` | 宽（每轮） | 体现 Spark 迭代计算的优势 |

### 7.2 分布式 PCA 白化

```python
def part_stats(it):
    X = np.asarray([v for _, v in it], dtype=np.float64)
    if X.size == 0:
        return
    yield (X.shape[0], X.sum(0), X.T @ X)

n, s, S = (train_feats.mapPartitions(part_stats)
           .treeReduce(lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]), depth=2))
mu = s / n
C = S / n - np.outer(mu, mu)
lam, U = np.linalg.eigh(C)
idx = np.argsort(lam)[::-1][:D]
P = U[:, idx] / np.sqrt(lam[idx] + 1e-6)
bmu, bP = sc.broadcast(mu.astype(np.float32)), sc.broadcast(P.astype(np.float32))

def whiten(v):
    z = (v - bmu.value) @ bP.value
    return z / (np.linalg.norm(z) + 1e-12)

wfeats = feats.mapValues(whiten).cache()
```

### 7.3 SimHash 签名与分带键

```python
rng = np.random.default_rng(cfg.seed)
bW = sc.broadcast(rng.standard_normal((D, B * R)).astype(np.float32))
POW = (1 << np.arange(R)).astype(np.int64)

def simhash_part(it):
    rows = list(it)
    if not rows:
        return
    ids = [i for i, _ in rows]
    X = np.stack([v for _, v in rows])
    proj = X @ bW.value                                       # n × (B·R)
    codes = ((proj >= 0).reshape(-1, B, R) * POW).sum(-1)     # n × B，每带一个整数
    for i, c in zip(ids, codes):
        yield i, c

def band_keys(codes):
    # 整数键：带号放高位、带码放低位，避免字符串哈希的随机性
    return [(b << R) | int(c) for b, c in enumerate(codes)]

sigs = wfeats.mapPartitions(simhash_part)
index = (sigs.flatMap(lambda kv: [(k, kv[0]) for k in band_keys(kv[1])])
             .partitionBy(cfg.n_parts)          # Shuffle 1
             .cache())
```

### 7.4 多探针键生成（查询端）

```python
def probe_keys(x, m):
    proj = (x @ bW.value).reshape(B, R)
    keys = []
    for b in range(B):
        bits = (proj[b] >= 0).astype(np.int64)
        code = int((bits * POW).sum())
        keys.append((b << R) | code)
        for j in np.argsort(np.abs(proj[b]))[:m]:          # 最接近超平面的 m 位
            keys.append((b << R) | (code ^ (1 << int(j))))
    return keys
```

### 7.5 批量查询 + 重排（co-partitioned join）

```python
qkeys = (qfeats.flatMap(lambda kv: [(k, kv[0]) for k in probe_keys(kv[1], cfg.m)])
               .partitionBy(cfg.n_parts))                       # 与 index 使用同一分区器
cands = (qkeys.join(index)                                      # (key, (qid, id))，只 shuffle 查询端
              .map(lambda kv: kv[1])
              .distinct())                                      # 跨带 / 跨探针去重

# 方案 1：库特征可 broadcast（S/M 档）
bF = sc.broadcast(db_feat_dict)                                 # {id: vec}
bQ = sc.broadcast(q_feat_dict)
def rerank(kv):
    qid, ids = kv
    ids = list(ids)
    M = np.stack([bF.value[i] for i in ids])
    s = M @ bQ.value[qid]
    top = np.argsort(-s)[:cfg.topk]
    return qid, [(ids[t], float(s[t])) for t in top], len(ids)  # 同时返回候选数，用于统计候选率
results = cands.groupByKey().map(rerank)

# 方案 2：L 档改用 join：cands.map(swap).join(wfeats) → 按 qid 聚合打分
```

### 7.6 MinHash 签名（向量化）

```python
P31 = (1 << 31) - 1
A = rng.integers(1, P31, K, dtype=np.int64)
Bc = rng.integers(0, P31, K, dtype=np.int64)

def minhash(v_nonneg):
    c = np.round(Q * v_nonneg / v_nonneg.sum()).astype(np.int64)
    j = np.repeat(np.arange(len(c)), c)                     # 维度号
    t = np.arange(len(j)) - np.repeat(np.cumsum(c) - c, c)  # 维内序号
    e = j * QMAX + t                                        # QMAX > max(c)，保证 e < 2^31
    h = (A[:, None] * e[None, :] + Bc[:, None]) % P31       # K × |S|，乘积 < 2^62，不会溢出
    return h.min(axis=1)
# 分带键：(b, tuple(sig[b*r:(b+1)*r]))，整数元组的哈希是确定的
```

### 7.7 自连接（近重复）与倾斜控制

```python
buckets = index.groupByKey().mapValues(list)
stats = buckets.map(lambda kv: len(kv[1]))              # 桶大小分布：P50 / P99 / max

def pairs(kv, M=cfg.bucket_cap):
    ids = sorted(kv[1])
    if len(ids) > M:                                     # 截断大桶：类似倒排索引的停用词
        return []                                        # 用累加器记录被截断的桶数和涉及的图数
    return [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]

cand_pairs = buckets.flatMap(pairs).distinct()
edges = cand_pairs.filter(lambda p: verify(p, bF, tau))   # 余弦 ≥ τ（或汉明 ≤ d）
```

**倾斜对策对比实验**（报告中做"优化前 / 后"对比）：

1. 不处理（基线）；
2. 截断大桶（M ∈ {200, 500, 1000}），量化召回损失；
3. 自适应细分：对超过 M 的桶，在桶内再取额外 r' 位二次分桶，召回损失更小；
4. 说明：预聚合（combiner）对"拼接桶列表"基本不减少数据量；简单加盐在相似连接中需要额外做子桶间的交叉比较，所以不采用。

### 7.8 连通分量（近重复成簇）

```python
nbr = edges.flatMap(lambda e: [e, (e[1], e[0])]).partitionBy(P).cache()
labels = nbr.keys().distinct().map(lambda v: (v, v))
for it in range(30):
    new = nbr.join(labels).map(lambda kv: (kv[1][0], kv[1][1])) \
             .union(labels).reduceByKey(min)
    changed = new.join(labels).filter(lambda kv: kv[1][0] != kv[1][1]).count()
    labels = new.cache()
    if it % 5 == 4:
        labels.checkpoint()        # 截断血缘，防止 DAG 过长（需先 sc.setCheckpointDir）
    if changed == 0:
        break
```

- 要讨论**链式传递**问题（A~B、B~C，但 A 与 C 不相似）：对比阈值 τ 取不同值时簇的纯度，或者在簇内加中心点约束。
- 报告中记录迭代轮数与图直径的关系。

### 7.9 Spark 指标采集

```python
import requests
base = "http://localhost:4040/api/v1/applications"
app = requests.get(base).json()[0]["id"]
stages = requests.get(f"{base}/{app}/stages").json()
rows = [(s["stageId"], s["name"], s["numTasks"], s["executorRunTime"],
         s["shuffleReadBytes"], s["shuffleWriteBytes"]) for s in stages]
```

每个实验跑完后自动写入 `results/metrics_<exp>.csv`。字段为：实验名、参数、规模、分区数、Worker 数、阶段耗时、Shuffle 读写字节、候选数、召回、mAP。

---

## 8. 评测体系

### 8.1 三层评估（报告里分开写）

| 层 | 比较对象 | 指标 | 回答的问题 |
|---|---|---|---|
| ① 特征 | 暴力检索 vs 人工 ground truth | mAP（Holidays）、P/R（Copydays） | 特征的上限 |
| ② LSH | LSH 候选 vs **同一特征**的暴力 Top-k | Recall@k、候选率、理论预测误差 | 近似损失了多少 |
| ③ 端到端 | LSH + 重排 vs 人工 ground truth | mAP、mAP 损失 | 最终效果 |
| ④ 成本 | — | 各 Stage 耗时、Shuffle 字节、查询吞吐 | 用多少代价换多少准确率 |

### 8.2 指标定义

```python
def average_precision(ranked_ids, positives):
    """ranked_ids：按得分降序排列，已排除查询自身；未进候选的正例视为排在最后，贡献为 0"""
    hits, s = 0, 0.0
    for rank, i in enumerate(ranked_ids, 1):
        if i in positives:
            hits += 1
            s += hits / rank
    return s / max(len(positives), 1)
```

- Holidays 的官方评测脚本使用插值 AP，报告中统一使用一种并注明（可参考 revisitop 的 `compute_map` 实现）。
- Recall@k（LSH 层）= |LSH 候选 ∩ 暴力 Top-k| / k。
- 近重复：在 τ 网格上画 P-R 曲线，报告 P ≥ 0.95 时的 R，以及 F1 最高时的阈值。
- 统计严谨性：随机投影矩阵、哈希种子各取 5 个，报告均值 ± 标准差。

### 8.3 暴力检索（ground truth 生成）

- S/M 档：用 RDD 分块矩阵乘法（查询块广播，库按分区计算），同时用 `faiss.IndexFlatIP` 交叉验证结果一致。
- 结果缓存到 `results/gt_topk_<档位>.npy`，所有实验共用。

---

## 9. 实验矩阵（按优先级）

| 优先级 | 实验 | 设置 | 产出图表 |
|---|---|---|---|
| **Must** | E1 特征选型 + 消融 | 3 个候选特征；± 白化、± 多尺度、± 4 方向、± αQE | 特征 mAP 表（消融表） |
| **Must** | E2 SimHash 参数 | (b, r) 网格 × m ∈ {0, 1, 2} | S 曲线；**理论 vs 实测的召回 / 候选率**；召回-候选率 Pareto 图 |
| **Must** | E3 端到端准确率 | 最优参数 × S/M 档 | 暴力 mAP vs LSH mAP；mAP 损失 |
| **Must** | E4 规模 | S → M → L →（XL 合成） | 时间-规模、Shuffle-规模曲线 |
| **Must** | E5 并行度 | 分区数 {4, 8, 16, 32} × Worker {1, 2} | 加速比、并行效率 E_p = T₁/(p·T_p)、Task 数 |
| **Should** | E6 MinHash 对决 | k ∈ {32…256}、(b, r) 网格 | 估计误差 vs 理论方差；SimHash vs MinHash vs 暴力的精度-成本表；相似度失配分析 |
| **Should** | E7 近重复（Copydays） | pHash-MIH vs SimHash vs 二者并集；τ 扫描 | 按攻击类型分的 P-R 曲线 |
| **Should** | E8 倾斜 | 桶大小分布；截断 M、自适应细分 | 长尾图、优化前后耗时与召回 |
| **Should** | E9 稳定性 | 5 个种子 | 均值 ± 标准差 |
| **Could** | E10 broadcast vs join 重排 | S/M/L 档 | 交叉点分析 |
| **Could** | E11 连通分量成簇 | τ 网格 | 簇大小分布、纯度、迭代轮数 |
| **Could** | E12 MapReduce 对照 | 改写实验 1 的 InvertedIndex 实现建桶 | Spark vs MapReduce 耗时、IO |
| **Could** | E13 MLlib 对照 | `BucketedRandomProjectionLSH` / `MinHashLSH` | 正确性与耗时参考 |

> **E12 的叙事价值**：LSH 建桶本质上就是倒排索引（key 为带签名，posting list 为图片 id 列表），和实验 1 的 [InvertedIndex.java](InvertedIndex.java) 结构同构。只需把 Mapper 改成输出 `<bandKey, imgId>`，读入预先算好的签名文本即可。

---

## 10. 工程规范与目录结构

```text
lsh-image/
├── conf/
│   ├── config.yaml          # 数据路径、档位、D、B、R、K、Q、m、bucket_cap、seed、n_parts
│   └── spark.yaml
├── data_prep/
│   ├── download.md          # 各数据集下载命令与校验
│   ├── pack_parquet.py      # 转正、缩放、打包，生成 ground truth
│   └── synth_features.py    # XL 档合成
├── features/
│   ├── extract.py           # mapPartitions 深度特征
│   ├── phash.py             # 手写 DCT pHash
│   └── whiten.py            # 分布式 PCA 白化
├── lsh/
│   ├── simhash.py  minhash.py  mih.py   # 三族签名
│   ├── banding.py  multiprobe.py
│   └── params.py            # 理论 R̂ / Ĉ 计算与 (b, r) 优选
├── pipeline/
│   ├── build_index.py  query_batch.py
│   ├── near_dup.py  connected_components.py
├── eval/
│   ├── brute_force.py  metrics.py  spark_metrics.py
├── experiments/             # e01_feature.py … e13_mllib.py，每个脚本输出 CSV
├── demo/
│   ├── export_index.py      # 桶表与特征导出为 npz/SQLite
│   ├── app.py               # Flask：上传 → 特征 → 探针查桶 → 重排 → Top-k
│   └── templates/ static/   # ECharts 看板
├── tests/                   # 碰撞概率、无偏性、MIH 精确性、与 datasketch/MLlib 对照
├── results/  figures/
├── requirements.txt
└── README.md
```

**规范**：

- 所有随机量都由 `config.seed` 派生，实验脚本可一键复现：`python experiments/e02_simhash_params.py --tier S`。
- **单元测试是硬门槛**：
  1. SimHash：10⁵ 对随机向量的实测碰撞率与 1 − θ/π 的绝对误差 < 0.01；
  2. MinHash：Ĵ 的均值误差 < 0.01，方差与 J(1−J)/k 吻合；
  3. MIH：d_H ≤ 7 的对 100% 召回；
  4. 分带键无冲突。
- Git 使用 main + 个人 feature 分支，每天 21:00 合并一次，CSV 结果文件也提交。
- 所有图表由 `figures/make_figs.py` 从 CSV 生成，不手工作图。

---

## 11. 10 天 × 3 人开发计划

**角色**：

- **A（算法）**：LSH 三族、理论计算、参数优选、评测指标；
- **B（Spark）**：环境、算子链、索引与查询、性能与倾斜、指标采集；
- **C（数据 / 特征 / 展示）**：数据下载打包、特征提取与消融、近重复、Demo、图表。

| 天 | 里程碑 | A | B | C |
|---|---|---|---|---|
| D1 | 环境与数据 | SimHash / MinHash 的 numpy 原型 + 碰撞率单元测试 | WSL2 + Spark Standalone（2 Worker）+ 项目骨架 + 配置读取 | 下载 Holidays / Copydays / Caltech-256 / MIRFLICKR-25K，打包 Parquet，生成 ground truth |
| D2 | **特征选型** | `params.py`（理论 S 曲线、R̂ / Ĉ） | RDD 签名 + 分带 + `partitionBy` 索引（玩具数据） | 3 个候选特征在 Holidays 上的暴力 mAP → **确定主特征**；pHash |
| D3 | 全量特征 | 暴力 Top-k ground truth（S 档）+ 余弦分布统计 | 分布式白化 + 批量查询 join + 重排 | 晚上跑 S/M 档全量特征提取；评测模块（mAP、Recall@k） |
| D4 | **检查点 1：端到端** | 参数优选 → 首组 (b, r) | 打通 Holidays + 干扰集的 LSH 检索 | 首个 mAP 对比（暴力 vs LSH） |
| D5 | 召回提升 | 多探针；理论 vs 实测对比 | 指标自动采集；桶大小统计 | 准确率增强消融（白化 / 多尺度 / 4 方向 / αQE） |
| D6 | **检查点 2：参数与规模** | E2 参数网格全量跑 | E4 规模（S → M → L）、E5 并行度 | 下载 COCO（如时间允许）、提 L 档特征；Copydays 管线 |
| D7 | 对决与倾斜 | E6 MinHash 对决 + 方差分析 | E8 倾斜优化 | E7 近重复 P-R |
| D8 | 稳定性与展示 | E9 多种子 | E10 broadcast vs join；（Could）E11 / E12 | Demo（检索 + 去重看板 + 实验看板） |
| D9 | 报告 | 算法推导、实验分析章节 | 分布式设计与性能章节 | 图表、数据章节、README |
| D10 | 收尾 | 答辩 PPT 算法部分 | 演示联调 | 整合报告；上午彩排、下午缓冲 |

**检查点规则**：

- **D4 未打通端到端**：放弃 MinHash 和 COCO，只保留 SimHash + S/M 档。
- **D6 主线指标达标**（mAP 损失 ≤ 0.01）：开始做 Could 项。
- **D2 特征提取太慢**（单图 > 0.2 s）：改用 ResNet-50 单尺度，或只在 S 档上做全部准确率实验。

---

## 12. 风险与降级

| 风险 | 概率 | 对策 |
|---|---|---|
| CPU 特征提取太慢 | 中 | 夜间跑；有 GPU 的组员负责提取；降级为 ResNet-50 单尺度；L 档可选 |
| torch 在 Spark executor 中不稳定（内存、线程） | 中 | `set_num_threads(1)`、减小 batch、减少分区并发；降级为离线脚本提取 |
| Holidays 旋转图拉低 mAP | 高 | 用转正版或查询端 4 方向；报告中单列说明 |
| LSH 召回不到 0.95 | 中 | 加多探针（m=2）→ 增大 b → 适当降低 r；以理论表为依据 |
| 自连接候选对爆炸 | 中 | 截断大桶 + 先用 S 档调好 τ 和参数 |
| WSL2 内存不足 | 中 | 在 `.wslconfig` 中设置 memory=12GB 以上；executor 内存不超过一半 |
| 工期超支 | 中 | 严格按 Must → Should → Could 推进；D9 冻结实验 |

---

## 13. 报告与答辩结构

1. 问题定义与应用场景（以图搜图、图库去重）；
2. 数据（基准 + 干扰集 + 合成档的用途边界）；
3. 特征（选型实验 + 白化推导 + 消融）；
4. **算法**：分带框架 → SimHash 碰撞概率推导 → MinHash 无偏性与方差 → 多重集展开的等价性证明 → MIH 鸽笼原理 → 参数优选的理论模型 → 多探针；
5. **复杂度与通信量**；
6. **分布式设计**（Stage 图、3 次 Shuffle、co-partitioned join、broadcast vs join、倾斜、迭代连通分量）；
7. **实验**：三层评估 → 理论 vs 实测 → 参数 / 规模 / 并行度 → 两族对决 → 近重复；
8. 结论、局限（单机 Standalone、合成档的边界、特征对旋转敏感）与展望。

**答辩 Demo 脚本（3 分钟）**：

1. 上传一张 Holidays 查询图，展示 Top-10 结果和相似度；
2. 拖动 m（多探针）滑块，展示候选数和召回的实时变化；
3. 打开去重看板，展示 Copydays 的副本簇；
4. 打开实验看板，展示"理论 vs 实测"图。

---

## 14. 参考开源项目、数据集、论文

### 14.1 计算框架与文档

| 名称 | 用途 | 链接 |
|---|---|---|
| Spark RDD 编程指南 | 算子、持久化、广播、累加器 | https://spark.apache.org/docs/latest/rdd-programming-guide.html |
| Spark Standalone 模式 | Master / Worker 部署 | https://spark.apache.org/docs/latest/spark-standalone.html |
| Spark 监控与 REST API | Stage / Shuffle 指标采集 | https://spark.apache.org/docs/latest/monitoring.html |
| Spark 调优指南 | 序列化、内存、并行度 | https://spark.apache.org/docs/latest/tuning.html |
| Spark MLlib LSH | **仅对照** | https://spark.apache.org/docs/latest/ml-features.html#locality-sensitive-hashing |
| WSL 安装 | Windows 下的 Linux 环境 | https://learn.microsoft.com/windows/wsl/install |

### 14.2 LSH 与近似检索

| 项目 | 用途 | 链接 |
|---|---|---|
| MMDS 第 3 章 | MinHash、分带、S 曲线的权威教材 | http://infolab.stanford.edu/~ullman/mmds/ch3.pdf |
| datasketch | MinHash / LSH 参考实现，参数优选函数可对照 | https://github.com/ekzhu/datasketch |
| FALCONN | 余弦 LSH（超平面 / 交叉多面体）+ 多探针参考实现 | https://github.com/FALCONN-LIB/FALCONN |
| FAISS | 暴力 ground truth 交叉验证（IndexFlatIP）、IndexLSH 对照 | https://github.com/facebookresearch/faiss |
| ann-benchmarks | 召回-吞吐评测方法论 | https://github.com/erikbern/ann-benchmarks |
| GraphFrames | 连通分量算法参考（不调用） | https://github.com/graphframes/graphframes |

### 14.3 图像特征与检索

| 项目 | 用途 | 链接 |
|---|---|---|
| DINOv2 | 主特征候选 | https://github.com/facebookresearch/dinov2 |
| torchvision 模型库 | ResNet-50 预训练权重 | https://pytorch.org/vision/stable/models.html |
| open_clip | CLIP 特征候选 | https://github.com/mlfoundations/open_clip |
| timm | 其他骨干网络 | https://github.com/huggingface/pytorch-image-models |
| cnnimageretrieval-pytorch | GeM 池化、白化、αQE、检索评测参考 | https://github.com/filipradenovic/cnnimageretrieval-pytorch |
| revisitop | 检索 mAP 评测代码参考 | https://github.com/filipradenovic/revisitop |
| imagehash | pHash 对照 | https://github.com/JohannesBuchner/imagehash |
| imagededup | 图像去重工程参考（哈希 + CNN） | https://github.com/idealo/imagededup |
| Flask / ECharts | Demo 与看板 | https://github.com/pallets/flask ・ https://github.com/apache/echarts |

### 14.4 数据集

| 数据集 | 链接 |
|---|---|
| INRIA Holidays | https://huggingface.co/datasets/galilai-group/INRIA-holidays （原始页：http://lear.inrialpes.fr/~jegou/data.php） |
| INRIA Copydays | https://huggingface.co/datasets/galilai-group/INRIA-CopyDays |
| Caltech-256 | https://data.caltech.edu/records/nyy15-4j048 |
| MIRFLICKR-25K / 1M | https://press.liacs.nl/mirflickr/ |
| COCO 2017 | https://cocodataset.org/#download |

> 使用前阅读各数据集的许可与学术使用条款，并在报告中注明来源。

### 14.5 论文（报告引用）

| 论文 | 对应内容 | 链接 |
|---|---|---|
| Indyk & Motwani, *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality*, STOC 1998 | LSH 定义 | https://doi.org/10.1145/276698.276876 |
| Broder, *On the Resemblance and Containment of Documents*, 1997 | MinHash | https://doi.org/10.1109/SEQUEN.1997.666900 |
| Charikar, *Similarity Estimation Techniques from Rounding Algorithms*, STOC 2002 | SimHash：1 − θ/π | https://doi.org/10.1145/509907.509965 |
| Lv et al., *Multi-Probe LSH*, VLDB 2007 | 多探针 | https://www.vldb.org/conf/2007/papers/research/p950-lv.pdf |
| Norouzi et al., *Fast Exact Search in Hamming Space with Multi-Index Hashing*, TPAMI | 多索引哈希 | https://arxiv.org/abs/1307.2982 |
| Ioffe, *Improved Consistent Sampling, Weighted Minhash and L1 Sketching*, ICDM 2010 | 加权 MinHash（拓展阅读） | https://doi.org/10.1109/ICDM.2010.80 |
| Jégou & Chum, *Negative Evidences and Co-occurrences in Image Retrieval*, ECCV 2012 | PCA 白化 | 通过标题检索 |
| Radenović et al., *Fine-tuning CNN Image Retrieval with No Human Annotation*, TPAMI 2018 | GeM、αQE、白化 | https://arxiv.org/abs/1711.02512 |
| Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023 | 主特征 | https://arxiv.org/abs/2304.07193 |
| Jégou et al., *Hamming Embedding and Weak Geometric Consistency*, ECCV 2008 | Holidays 数据集出处 | 通过标题检索 |
| Douze et al., *Evaluation of GIST Descriptors for Web-scale Image Search*, CIVR 2009 | Copydays 数据集出处 | 通过标题检索 |

---

## 附录 A：公式速查

```text
分带候选概率      P_cand(s) = 1 − (1 − p(s)^r)^b,   t ≈ (1/b)^(1/r)
SimHash          p = 1 − arccos(cos(x,y))/π
MinHash          P[sig_i(x) = sig_i(y)] = J,  Var[Ĵ] = J(1−J)/k
多重集展开        J(S(x), S(y)) = Σ min(c_x, c_y) / Σ max(c_x, c_y)
Bit-sampling     p = 1 − d_H/64；MIH：d_H ≤ m ⇒ m+1 段中至少一段相等
理论召回         R̂ = E_{s~F_pos}[P_cand(s)]
理论候选率       Ĉ = E_{s~F_all}[P_cand(s)]
多探针探测数     b·(1+m)
索引 Shuffle     n·b 条记录
并行效率         E_p = T₁ / (p·T_p)
```

## 附录 B：常见坑

1. **字符串当键**：Python 3 的字符串哈希是随机化的，必须设置 `PYTHONHASHSEED`；本项目统一使用整数键。
2. **未中心化就做 SimHash**：每位碰撞率 ≥ 0.5，候选集会爆炸。必须先白化（或至少减均值）。
3. **在 Holidays 上学白化**：属于数据泄漏，要在干扰集上学。
4. **逐行计算外积**：分区内应先 stack 成矩阵再做 `X.T @ X`，速度相差百倍以上。
5. **迭代算法不做 checkpoint**：血缘过长会导致栈溢出或越跑越慢。
6. **broadcast 过大**：超过约 1 GB 时改用 join。
7. **MinHash 整数溢出**：p 取 2^31−1，并保证 a 与 e 都 < 2^31。
8. **把"近似"写成"错误"**：报告中的正确性 = 可预测、可解释的召回曲线 + 单元测试。
9. **WSL 访问 `/mnt/c` 很慢**：数据要放在 WSL 的 ext4 文件系统内（如 `~/data`）。

## 附录 C：局域网集群评估（结论：不做）

| 维度 | 评估 |
|---|---|
| 搭建难度 | 中等偏高。三台机器要统一 Java / Spark / Python / torch 版本；Worker 要能互相访问（WSL2 默认是 NAT，需要配置端口转发或改用镜像网络模式）；每台机器上数据路径一致或使用共享存储；校园网常有 AP 隔离，防火墙也要放行。预计耗时 0.5～1.5 天，失败风险不低 |
| 收益 | 只体现在"分布式说服力"上，**对算法展示和准确率没有任何提升** |
| 结论 | 不放在关键路径上。课程重点是算法和准确率，单机 Standalone（2 Worker）已足够展示 Stage、Shuffle、分区并行等全部分布式概念。如果 D8 时 Must 和 Should 项都已完成且有余力，可作为加分项尝试，并在报告里单独成节 |
