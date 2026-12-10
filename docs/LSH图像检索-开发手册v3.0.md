# 基于 Spark RDD 的 LSH 大规模图像检索与近重复检测 · 开发手册 v3.0（三人分工版）

| 项目 | 内容 |
|---|---|
| 课程 | 《大数据原理与技术》课程大实验 |
| 要求 | 机器学习/统计分析类算法；侧重算法分析；基于分布式计算框架实现 |
| 团队 | 3 人：A（算法与评测）、B（Spark 分布式与性能）、C（数据、特征、近重复与演示） |
| 成员（学号） | A：（待填） B：（待填） C：（待填） |
| 代码仓库 | https://github.com/YukinoShelly/LSH-image |
| 计算框架 | PySpark RDD（单机 Standalone：1 Master + 2 Worker） |
| 核心算法 | LSH 三族：SimHash（随机超平面，余弦）、MinHash（多重集展开，广义 Jaccard）、Bit-sampling + 多索引哈希（汉明） |
| 文档版本 | v3.0（在 v2.0 基础上结合仓库现状重写，按人分工、按模块拆分任务） |

> **v3.0 相对 v2.0 的变化**
> 1. 新增“现有基础”一节：仓库已完成的 Flask 演示、API 契约和检索协议直接沿用，后续只做真实算法接入。
> 2. 每个模块、每个文件、每个实验都指定唯一负责人，并写明输入、输出、验收标准。
> 3. 新增“跨成员接口契约”和“任务依赖关系”，三人可按契约并行开发。
> 4. 报告与答辩内容按人拆分。

---

## 目录

1. 目标与验收标准
2. 总体架构
3. 现有基础（仓库已完成内容）
4. 技术栈、环境与手写边界
5. 数据
6. 特征层
7. 算法层：三族 LSH
8. 分布式实现：RDD 算子链
9. 评测体系
10. 实验矩阵
11. 目录结构与代码所有权
12. 三人分工总览
13. 成员 A：算法与评测
14. 成员 B：Spark 分布式与性能
15. 成员 C：数据、特征、近重复与演示
16. 跨成员接口契约
17. 任务依赖关系
18. 协作与提交规范
19. 风险与降级
20. 报告与答辩分工
21. 参考资料
附录 A 公式速查　附录 B 常见坑

---

## 1. 目标与验收标准

### 1.1 要解决的问题

- **检索**：给一张查询图，从几万到十几万张图的库中返回 Top-k 相似图（基准：INRIA Holidays + 干扰图）。
- **近重复检测**：找出库内被裁剪、压缩、调色过的副本并聚成簇（基准：INRIA Copydays + 干扰图）。
- **要回答的算法问题**：
  - 三族 LSH 的碰撞概率如何推导；
  - (b, r) 如何选择；
  - 召回和候选数能否事先理论预测，预测与实测相差多少；
  - 分布式成本（Shuffle、倾斜、并行度）花在哪里。

### 1.2 验收指标

| 指标 | 定义 | 目标 | 负责人 |
|---|---|---|---|
| 特征上限 mAP（Holidays） | 暴力余弦检索的 mAP | 由特征选型实验决定（文献中预训练深度全局特征常见 0.8～0.9 量级） | C |
| **LSH mAP 损失** | 暴力 mAP − LSH+重排 mAP | **≤ 0.01** | A |
| LSH Recall@100 | LSH 候选覆盖暴力 Top-100 的比例 | ≥ 0.95 | A |
| 候选率 | 平均候选数 / 库大小 | ≤ 5%（库 ≥ 5 万） | A |
| 近重复（Copydays，crop+jpeg） | Precision ≥ 0.95 时的 Recall | ≥ 0.90（strong 攻击单独报告） | C |
| 理论预测误差 | 预测召回/候选数 vs 实测 | 相对误差 ≤ 10%，偏差可解释 | A |
| 分布式成本 | 各 Stage 耗时、Shuffle 字节、加速比、并行效率 | 全部实验有自动采集的 CSV | B |

> **准确率 = 特征质量 × LSH 召回 × 重排。** 重排使用精确余弦，只要真正的近邻进入候选集，LSH 结果就与暴力检索一致。提高准确率的抓手是**特征上限**（C 负责）和 **LSH 召回**（A 负责参数与多探针，B 负责在 Spark 上正确实现）。

---

## 2. 总体架构

```mermaid
flowchart TD
    A["原始图像 Holidays / Copydays / 干扰集"] --> B["预处理: EXIF 转正 + 缩放 + 打包 Parquet (C)"]
    B --> C["mapPartitions 特征提取: 深度全局特征 + pHash (C)"]
    C --> D["分布式 PCA 白化 treeAggregate + L2 归一化 (B)"]
    D --> E1["SimHash 签名 (A)"]
    D --> E2["MinHash 签名 多重集展开 (A)"]
    C --> E3["pHash 多索引分段 (A)"]
    E1 --> F["flatMap 分带 → partitionBy 建索引 Shuffle 1 (B)"]
    E2 --> F
    E3 --> F
    F --> G1["批量查询: co-partitioned join Shuffle 2 → distinct (B)"]
    G1 --> H1["精确余弦重排 Top-k: broadcast 或 join Shuffle 3 (B)"]
    H1 --> I1["mAP / Recall / 候选率 (A)"]
    F --> G2["自连接: 桶内候选对 + 截断大桶 → distinct (B)"]
    G2 --> H2["校验 → 边 → 迭代连通分量 (B)"]
    H2 --> I2["近重复簇 / P-R (C)"]
    F --> J["导出索引 → Flask Demo 在线查询 (C)"]
```

括号内为负责人。Spark 负责离线特征提取、建索引、批量查询和全量评测；Flask 负责在线演示，加载导出的索引和特征。

---

## 3. 现有基础（仓库已完成内容）

仓库 `main` 分支已经交付一套可本地运行的检索演示，**后续开发直接沿用，不重写**。

| 已有内容 | 位置 | 说明 |
|---|---|---|
| Flask 服务 | `demo/app.py` | 同源提供页面、JSON API、图片资源；`create_app(provider=..., catalog=...)` 支持注入检索器 |
| 检索协议 | `demo/providers/interfaces.py` | `QueryImage`、`RankedHit`、`SearchOutcome`、`SearchProvider`，以及 `FeatureExtractor`、`CandidateRetriever`、`Reranker`、`SearchIndex` 四个算法协议 |
| 样例检索器 | `demo/providers/fixture.py` | 按文件 SHA-256 识别内置查询图，返回固定顺序结果，`source=fixture` |
| API 契约 | `demo/contract/api_contract.md` | `GET /api/examples`、`POST /api/search`、`GET /api/duplicates`、`GET /api/experiments`、`GET /media/<file>`，以及 8 个稳定错误码 |
| 接入说明 | `demo/contract/provider_integration.md` | 替换检索器的步骤、反序测试检索器、浏览器复验脚本 |
| 前端页面 | `demo/templates/`、`demo/static/` | Same Energy 风格：以图搜图、近重复对照、实验记录三个视图；k 切换、错误重试、窄屏布局 |
| 演示资源 | `demo/media/`、`demo/fixtures/` | 确定性生成的几何图、清单 `manifest.json`、各场景响应样例 |
| 测试 | `tests/` | 单元测试、HTTP 冒烟、读取接口冒烟、检索器替换测试、浏览器复验脚本 |

**状态语义（所有新代码必须遵守）**：

| 场景 | `status` | `source` |
|---|---|---|
| 命中内置样例 | `ready` | `fixture` |
| 真实 LSH 检索完成（含零匹配） | `ready` | `lsh` |
| 算法未接入 | `algorithm_pending` | `none` |
| 输入错误 | HTTP 400 + `error{code, message}` | — |

`null` 表示未计算，不能显示为 0；服务端返回的顺序即最终顺序，前端不重排。

**尚未开始的部分**：`conf/`、`data_prep/`、`features/`、`lsh/`、`pipeline/`、`eval/`、`experiments/`、`figures/`、真实 `LSHSearchProvider`、索引导出、实验看板。这些就是本手册第 13～15 节的分工内容。

---

## 4. 技术栈、环境与手写边界

### 4.1 版本矩阵（全组一致）

| 组件 | 版本 | 用途 |
|---|---|---|
| OS | WSL2 Ubuntu 22.04 或 Linux | 不使用原生 Windows 跑 Spark |
| Java | OpenJDK 17 | Spark 运行时 |
| Spark | 3.5.x（`pyspark==3.5.*` + 同版本二进制包） | 计算框架 |
| Python | 3.10 / 3.11 | 主语言 |
| NumPy / Pandas / PyArrow | 最新稳定版 | 分区内向量运算、Parquet 读写 |
| PyTorch + torchvision | 2.x | **仅用于特征提取** |
| Pillow / opencv-python-headless | 最新 | 图像解码、预处理、pHash |
| Flask + ECharts | 3.x / 5.x | 演示与实验看板（Flask 已在仓库中） |
| matplotlib | 最新 | 报告图表 |
| 仅作对照 | datasketch、imagehash、faiss-cpu、scikit-learn、Spark MLlib LSH | 单元测试交叉验证 |

`requirements.txt`（由 B 在现有 Flask、Pillow 基础上扩充）：

```text
Flask==3.1.3
Pillow==12.3.0
pyspark==3.5.*
numpy
pandas
pyarrow
opencv-python-headless
torch
torchvision
pyyaml
requests
tqdm
matplotlib
# ---- 仅测试/对照 ----
datasketch
imagehash
faiss-cpu
scikit-learn
pytest
```

### 4.2 手写边界（写进报告的“实现说明”）

| 允许使用库 | 必须手写 |
|---|---|
| 图像解码、预训练网络前向（属于预处理） | PCA 白化的分布式协方差统计 |
| NumPy 做分区内矩阵乘法 | SimHash / MinHash / Bit-sampling 签名、分带、建桶、多探针 |
| DataFrame **仅用于** Parquet 读写 | 批量查询 join、候选去重、重排、Top-k |
| MLlib / datasketch / FAISS / sklearn **仅用于**正确性对照 | 连通分量、评测指标、Spark 指标采集 |

### 4.3 Spark 运行模式

- 调试：`local[*]`。
- 分布式实验：单机 Standalone，1 Master + 2 Worker，每个 Worker 分配 `物理核数 / 2` 个核。

```bash
$SPARK_HOME/sbin/start-master.sh
SPARK_WORKER_INSTANCES=2 SPARK_WORKER_CORES=4 SPARK_WORKER_MEMORY=6g \
  $SPARK_HOME/sbin/start-worker.sh spark://localhost:7077
# 打开 http://localhost:8080 确认 2 个 Worker 均为 ALIVE
```

公共 SparkSession（`conf/spark.yaml` 由代码读取）：

```python
spark = (SparkSession.builder.appName("lsh-image")
         .master(cfg.master)
         .config("spark.driver.memory", "6g")
         .config("spark.executor.memory", "5g")
         .config("spark.executorEnv.PYTHONHASHSEED", "0")
         .config("spark.eventLog.enabled", "true")
         .config("spark.eventLog.dir", "file:///tmp/spark-events")
         .getOrCreate())
sc = spark.sparkContext
```

---

## 5. 数据

### 5.1 数据集与角色

| 数据集 | 规模 | 角色 | 获取 |
|---|---|---|---|
| **INRIA Holidays** | 1,491 张 / 500 组（每组首张为查询） | **检索主基准**（mAP） | https://huggingface.co/datasets/galilai-group/INRIA-holidays |
| **INRIA Copydays** | 157 张原图 + crop / jpeg / strong 变体 | **近重复主基准** | https://huggingface.co/datasets/galilai-group/INRIA-CopyDays |
| Caltech-256 | 30,607 张 | 干扰图（必需） | https://data.caltech.edu/records/nyy15-4j048 |
| MIRFLICKR-25K | 25,000 张 | 干扰图（必需） | https://press.liacs.nl/mirflickr/ |
| COCO train2017 | 118,287 张 | 干扰图（扩展档） | https://cocodataset.org/#download |
| 合成特征 | 10⁶ 条 | **只用于性能/规模曲线** | 由真实特征加扰动生成 |

**规模档位**：

| 档位 | 组成 | 规模 |
|---|---|---|
| S | Holidays + Copydays + Caltech-256 | 约 3.5 万 |
| M | S + MIRFLICKR-25K | 约 6 万 |
| L | M + COCO train2017 | 约 18 万 |
| XL | 合成特征 | 10⁶，仅测性能 |

### 5.2 预处理规范

1. **转正**：`PIL.ImageOps.exif_transpose`；Holidays 优先使用转正版，否则查询端用 4 方向取最大相似度。
2. **缩放**：短边缩到 256 后存储。
3. **打包**：Parquet，每个文件 128～256 MB；不用 `binaryFiles` 直接读大量小文件（可联系 HDFS 小文件问题）。
4. **ground truth**：Holidays 文件名前 4 位为组号，末两位 `00` 为查询；Copydays 变体与原图同组并记录攻击类型；干扰图 `group = -1`。
5. **id 规则**：`id = 数据集前缀 × 10^7 + 序号`（Holidays=1，Copydays=2，Caltech=3，MIRFLICKR=4，COCO=5）。

### 5.3 规模合成（只测性能）

```text
对 L 档（或 M 档）真实白化特征 X：
  x' = normalize(x + σ·ε),  ε ~ N(0, I)，σ ∈ [0.3, 0.5]
生成到 10⁶ 条，每个原向量的副本数 ≤ 5，避免人造巨桶
```

报告注明：XL 档只用于运行成本随规模变化的曲线，不参与准确率评估。

---

## 6. 特征层

### 6.1 主特征选型

| 候选 | 维度 | 获取方式 | 备注 |
|---|---|---|---|
| **DINOv2 ViT-S/14**（默认首选） | 384 | `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')` | 自监督特征，实例检索能力强 |
| ResNet-50 + GeM（p=3） | 2048 | torchvision ImageNet 权重，去 fc，GeM 池化 | 经典检索基线 |
| CLIP ViT-B/32 | 512 | open_clip | 语义性强 |

在 Holidays 上对每个候选做“提特征 → L2 → 暴力余弦 → mAP”，选 mAP 最高者，**之后全组固定使用这一个特征**。

### 6.2 PCA 白化（手写分布式）

```text
x ← L2(x)
μ = mean(x),  C = E[(x−μ)(x−μ)ᵀ]          ← RDD treeAggregate 分布式求和
C = U Λ Uᵀ（driver 端 numpy.linalg.eigh）
P = U_D · Λ_D^(−1/2)，D = 256
x̂ = L2((x − μ) · P)
```

- **只在干扰集（Caltech + MIRFLICKR）上学习**，不能用 Holidays，否则数据泄漏。
- 白化后特征以 0 为中心，SimHash 碰撞概率才有区分度。

### 6.3 准确率增强（全部做消融）

| 手段 | 做法 |
|---|---|
| PCA 白化 | 见 6.2 |
| 多尺度特征 | 输入缩放 {1, 1/√2, √2}，三个特征平均后 L2 |
| 查询端 4 方向 | 查询图旋转 0/90/180/270°，取最大相似度 |
| αQE 查询扩展 | Top-n（n=2～5）按相似度^α 加权与查询平均后重查 |
| 精确重排 | LSH 候选按精确余弦排序（必做） |

### 6.4 辅助特征：pHash

- 手写 DCT pHash：32×32 灰度 → 2D-DCT → 左上 8×8 → 中位数二值化 → 64 bit `long`。
- 与 `imagehash.phash` 对照，逐位一致率 ≥ 99%。
- 用途：Copydays 的低成本基线，以及多索引哈希精确检索演示。

### 6.5 分布式特征提取

```python
def extract_partition(rows):
    import torch, io
    from PIL import Image, ImageOps
    torch.set_num_threads(1)
    model = load_model()                         # 每分区只加载一次
    batch_ids, batch_imgs = [], []
    for r in rows:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.bytes))).convert("RGB")
        batch_ids.append(r.id); batch_imgs.append(preprocess(img))
        if len(batch_ids) == 32:
            yield from infer(model, batch_ids, batch_imgs); batch_ids, batch_imgs = [], []
    if batch_ids:
        yield from infer(model, batch_ids, batch_imgs)

feats = images_df.rdd.repartition(cfg.n_parts).mapPartitions(extract_partition)
```

降级方案：Spark 内跑 torch 不稳定时，用同一套预处理与推理函数写成单机多进程脚本离线提取，报告如实说明。

---

## 7. 算法层：三族 LSH

### 7.1 通用框架：分带（AND-OR 构造）

```text
签名长度 k = b · r：b 个带，每带 r 位
单个哈希碰撞概率 p(s)
带内全同（AND）：p^r
任一带相同即为候选（OR）：P_cand(s) = 1 − (1 − p(s)^r)^b
近似阈值：t ≈ (1/b)^(1/r)
```

### 7.2 SimHash / 随机超平面（主线，余弦）

```text
w_i ~ N(0, I_D),  h_i(x) = 1[w_iᵀx ≥ 0]
P[h_i(x) = h_i(y)] = 1 − θ(x, y)/π,   θ = arccos(cos(x, y))      (Charikar 2002)
```

推导要点：随机超平面把 x、y 分到两侧的概率等于法向量投影落在两向量夹角对应扇区的概率，即 θ/π。

**理论参数表**（白化后随机对 cos ≈ 0，p = 0.5）：

| (b, r) | k | 随机对候选率 | cos 0.5 | cos 0.6 | cos 0.7 | cos 0.8 |
|---|---|---|---|---|---|---|
| (16, 8) | 128 | 6.1% | 0.471 | 0.634 | 0.804 | 0.938 |
| (32, 8) | 256 | 11.8% | 0.720 | 0.866 | 0.961 | 0.996 |
| (32, 10) | 320 | 3.1% | 0.429 | 0.626 | 0.831 | 0.967 |
| (64, 10) | 640 | 6.1% | 0.674 | 0.860 | 0.971 | 0.999 |
| (64, 12) | 768 | 1.6% | 0.391 | 0.621 | 0.859 | 0.985 |
| (128, 12) | 1536 | 3.1% | 0.629 | 0.856 | 0.980 | 1.000 |

**参数选择方法（核心分析点）**：

1. 在 S 档用暴力检索得到查询与真实 Top-100 的余弦分布 F_pos，以及与全库的余弦分布 F_all；
2. 理论召回 `R̂(b,r) = E_{s~F_pos}[P_cand(s)]`，理论候选率 `Ĉ(b,r) = E_{s~F_all}[P_cand(s)]`；
3. 网格 r ∈ {8, 10, 12, 14}、b ∈ {16, 32, 64, 128}，取 R̂ ≥ 0.95 且 Ĉ 最小的 (b, r)；
4. 实测 R、C 与预测值画在同一张图上。

**多探针**：每个带取 |w_iᵀx| 最小的 m 位逐个翻转生成额外探测键，探测数从 b 变为 b·(1+m)。实验 m ∈ {0, 1, 2}，对比“加带”（增大索引和 Shuffle）与“加探针”（只增加查询端工作量）。

### 7.3 MinHash（广义 Jaccard）

**多重集展开**：

```text
非负化：v = [max(x̂,0), max(−x̂,0)]（2D 维）
量化：c_j = round(Q · v_j / Σv)，Q = 1000
集合：S(x) = {(j, t) : 1 ≤ t ≤ c_j}，编码 e = j · Q_max + t
⇒ J(S(x), S(y)) = Σ min(c_x, c_y) / Σ max(c_x, c_y) = 广义 Jaccard
```

**签名**：

```text
h_i(e) = (a_i · e + b_i) mod p,  p = 2^31 − 1
sig_i(x) = min_{e ∈ S(x)} h_i(e)
P[sig_i(x) = sig_i(y)] = J(x, y)        (Broder 1997)
E[Ĵ] = J,  Var[Ĵ] = J(1 − J)/k
```

- 分析点 1：k ∈ {32, 64, 128, 256} 时估计误差与理论标准差 sqrt(J(1−J)/k) 对照。
- 分析点 2（相似度失配）：分别报告 MinHash 相对 Jaccard-暴力 Top-k 与相对余弦-暴力 Top-k 的召回，用差值解释两族优劣。
- 参数：r 取 3～6，b 用 7.2 同样方法选择。

### 7.4 Bit-sampling + 多索引哈希（汉明，近重复专用）

```text
Bit-sampling：h_i(x) = x[随机位 i]，P[碰撞] = 1 − d_H(x, y)/64
多索引哈希：64 位切成 m+1 段，若 d_H ≤ m，则至少一段完全相同 ⇒ 召回 100%
```

- 取 m = 7（8 段 × 8 位），与概率型 LSH 做“精确 vs 近似”对照。
- 局限：随机对每段碰撞率 1/256，库到 10⁶ 级时候选数急剧上升。

### 7.5 复杂度与通信量

| 环节 | 计算量 | Shuffle 记录数 |
|---|---|---|
| SimHash 签名 | O(n · k · D) | 0 |
| MinHash 签名 | O(n · k · Q) | 0 |
| 建索引 | O(n · b) | n · b |
| 批量查询 | O(q · b(1+m)) 探测 + O(Σ候选 · D) 重排 | q · b(1+m) + 匹配对数 |
| 自连接候选对 | Σ_桶 \|B\|²/2（截断后有上界） | 候选对数 |
| 暴力检索 | 单查询 O(n · D)；全对 O(n² · D) | — |

候选数理论预测：`E[候选对数] = Σ_{i<j} P_cand(s_ij)`，用抽样相似度直方图做数值积分并与实测比较。

---

## 8. 分布式实现：RDD 算子链

### 8.1 Stage 与 Shuffle 全景

| # | 算子 | 依赖 | 说明 |
|---|---|---|---|
| 1 | `mapPartitions(extract)` | 窄 | 特征提取 |
| 2 | `mapPartitions(stats) → treeReduce` | 窄 + 树形聚合 | 白化统计，结果回 driver |
| 3 | `mapPartitions(sign) → flatMap(band_keys)` | 窄 | 签名、分带 |
| 4 | `partitionBy(P).cache()` | **宽（Shuffle 1）** | 建索引并复用 |
| 5 | 查询端 `flatMap → partitionBy(P) → join(index)` | **宽（Shuffle 2）** | co-partitioned join，只 shuffle 查询端 |
| 6 | `distinct` | 宽 | (qid, id) 跨带去重 |
| 7 | `groupByKey(qid)` + broadcast 特征，或 `join(feats)` | **宽（Shuffle 3）** | 两种重排都测 |
| 8 | `groupByKey(bandKey) → flatMap(pairs) → distinct` | 宽 | 近重复自连接 |
| 9 | 迭代 `join + reduceByKey(min)` | 宽（每轮） | 连通分量 |

### 8.2 分布式 PCA 白化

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

### 8.3 SimHash 签名与分带键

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
    proj = X @ bW.value
    codes = ((proj >= 0).reshape(-1, B, R) * POW).sum(-1)
    for i, c in zip(ids, codes):
        yield i, c

def band_keys(codes):
    return [(b << R) | int(c) for b, c in enumerate(codes)]

sigs = wfeats.mapPartitions(simhash_part)
index = (sigs.flatMap(lambda kv: [(k, kv[0]) for k in band_keys(kv[1])])
             .partitionBy(cfg.n_parts)          # Shuffle 1
             .cache())
```

### 8.4 多探针键

```python
def probe_keys(x, m):
    proj = (x @ bW.value).reshape(B, R)
    keys = []
    for b in range(B):
        bits = (proj[b] >= 0).astype(np.int64)
        code = int((bits * POW).sum())
        keys.append((b << R) | code)
        for j in np.argsort(np.abs(proj[b]))[:m]:
            keys.append((b << R) | (code ^ (1 << int(j))))
    return keys
```

### 8.5 批量查询 + 重排

```python
qkeys = (qfeats.flatMap(lambda kv: [(k, kv[0]) for k in probe_keys(kv[1], cfg.m)])
               .partitionBy(cfg.n_parts))
cands = qkeys.join(index).map(lambda kv: kv[1]).distinct()

bF = sc.broadcast(db_feat_dict)
bQ = sc.broadcast(q_feat_dict)
def rerank(kv):
    qid, ids = kv
    ids = list(ids)
    M = np.stack([bF.value[i] for i in ids])
    s = M @ bQ.value[qid]
    top = np.argsort(-s)[:cfg.topk]
    return qid, [(ids[t], float(s[t])) for t in top], len(ids)
results = cands.groupByKey().map(rerank)
# 大库：cands.map(swap).join(wfeats) → 按 qid 聚合打分
```

### 8.6 MinHash 签名（向量化）

```python
P31 = (1 << 31) - 1
A = rng.integers(1, P31, K, dtype=np.int64)
Bc = rng.integers(0, P31, K, dtype=np.int64)

def minhash(v_nonneg):
    c = np.round(Q * v_nonneg / v_nonneg.sum()).astype(np.int64)
    j = np.repeat(np.arange(len(c)), c)
    t = np.arange(len(j)) - np.repeat(np.cumsum(c) - c, c)
    e = j * QMAX + t
    h = (A[:, None] * e[None, :] + Bc[:, None]) % P31
    return h.min(axis=1)
```

### 8.7 自连接与倾斜控制

```python
buckets = index.groupByKey().mapValues(list)

def pairs(kv, M=cfg.bucket_cap):
    ids = sorted(kv[1])
    if len(ids) > M:
        return []                      # 累加器记录被截断的桶数和图片数
    return [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]

cand_pairs = buckets.flatMap(pairs).distinct()
edges = cand_pairs.filter(lambda p: verify(p, bF, tau))
```

倾斜对策对比：① 不处理；② 截断大桶 M ∈ {200, 500, 1000}，量化召回损失；③ 自适应细分（超 M 的桶再取 r' 位二次分桶）；④ 说明 combiner 与简单加盐不适用的原因。

### 8.8 连通分量

```python
nbr = edges.flatMap(lambda e: [e, (e[1], e[0])]).partitionBy(P).cache()
labels = nbr.keys().distinct().map(lambda v: (v, v))
for it in range(30):
    new = nbr.join(labels).map(lambda kv: (kv[1][0], kv[1][1])) \
             .union(labels).reduceByKey(min)
    changed = new.join(labels).filter(lambda kv: kv[1][0] != kv[1][1]).count()
    labels = new.cache()
    if it % 5 == 4:
        labels.checkpoint()
    if changed == 0:
        break
```

讨论链式传递（A~B、B~C 但 A≁C）：对比不同 τ 下簇纯度，或加中心点约束；记录迭代轮数与图直径的关系。

### 8.9 Spark 指标采集

```python
base = "http://localhost:4040/api/v1/applications"
app = requests.get(base).json()[0]["id"]
stages = requests.get(f"{base}/{app}/stages").json()
rows = [(s["stageId"], s["name"], s["numTasks"], s["executorRunTime"],
         s["shuffleReadBytes"], s["shuffleWriteBytes"]) for s in stages]
```

每个实验结束自动写入 `results/metrics_<exp>.csv`（字段见 16.5）。

---

## 9. 评测体系

### 9.1 四层评估

| 层 | 比较对象 | 指标 | 回答的问题 |
|---|---|---|---|
| ① 特征 | 暴力检索 vs 人工 ground truth | mAP、P/R | 特征上限 |
| ② LSH | LSH 候选 vs 同一特征暴力 Top-k | Recall@k、候选率、理论预测误差 | 近似损失 |
| ③ 端到端 | LSH + 重排 vs 人工 ground truth | mAP、mAP 损失 | 最终效果 |
| ④ 成本 | — | Stage 耗时、Shuffle 字节、查询吞吐 | 代价与收益 |

### 9.2 指标定义

```python
def average_precision(ranked_ids, positives):
    """ranked_ids 已排除查询自身；未进候选的正例贡献为 0"""
    hits, s = 0, 0.0
    for rank, i in enumerate(ranked_ids, 1):
        if i in positives:
            hits += 1
            s += hits / rank
    return s / max(len(positives), 1)
```

- AP 口径（插值/非插值）全组统一一种并在报告注明。
- Recall@k = |LSH 候选 ∩ 暴力 Top-k| / k。
- 近重复：τ 网格上画 P-R 曲线，报告 P ≥ 0.95 时的 R 与 F1 最高阈值。
- 随机投影矩阵与哈希种子各取 5 个，报告均值 ± 标准差。

### 9.3 暴力检索真值

- S/M 档用 RDD 分块矩阵乘法（查询块广播，库按分区计算），用 `faiss.IndexFlatIP` 交叉验证。
- 结果缓存为 `results/gt_topk_<档位>.npz`，全组共用。

---

## 10. 实验矩阵

| 优先级 | 实验 | 设置 | 产出图表 | 负责人 | 协作 |
|---|---|---|---|---|---|
| **Must** | E1 特征选型 + 消融 | 3 个候选特征；± 白化、± 多尺度、± 4 方向、± αQE | 特征 mAP 消融表 | **C** | B（白化）、A（mAP） |
| **Must** | E2 SimHash 参数 | (b, r) 网格 × m ∈ {0, 1, 2} | S 曲线；理论 vs 实测；召回-候选率 Pareto | **A** | B（Spark 运行） |
| **Must** | E3 端到端准确率 | 最优参数 × S/M 档 | 暴力 mAP vs LSH mAP | **A** | B、C |
| **Must** | E4 规模 | S → M → L → XL | 运行成本-规模、Shuffle-规模曲线 | **B** | C（数据档） |
| **Must** | E5 并行度 | 分区 {4, 8, 16, 32} × Worker {1, 2} | 加速比、并行效率 E_p = T₁/(p·T_p) | **B** | — |
| **Should** | E6 MinHash 对决 | k ∈ {32…256}、(b, r) 网格 | 误差 vs 理论方差；精度-成本表；相似度失配 | **A** | B |
| **Should** | E7 近重复（Copydays） | pHash-MIH vs SimHash vs 并集；τ 扫描 | 按攻击类型的 P-R 曲线 | **C** | A（MIH）、B（自连接） |
| **Should** | E8 倾斜 | 桶大小分布；截断 M、自适应细分 | 长尾图、优化前后成本与召回 | **B** | A（召回计算） |
| **Should** | E9 稳定性 | 5 个种子 | 均值 ± 标准差 | **A** | B |
| **Could** | E10 broadcast vs join 重排 | S/M/L 档 | 交叉点分析 | **B** | — |
| **Could** | E11 连通分量成簇 | τ 网格 | 簇大小分布、纯度、迭代轮数 | **B** | C（簇展示） |
| **Could** | E12 MapReduce 对照 | 改写实验 1 的 InvertedIndex 建桶 | Spark vs MapReduce 成本、IO | **B** | — |
| **Could** | E13 MLlib 对照 | `BucketedRandomProjectionLSH` / `MinHashLSH` | 正确性与成本参考 | **A** | B |

> E12 叙事：LSH 建桶本质是倒排索引（key 为带签名，posting list 为图片 id 列表），与实验 1 的 [InvertedIndex.java](InvertedIndex.java) 同构，只需把 Mapper 改为输出 `<bandKey, imgId>`。

---

## 11. 目录结构与代码所有权

```text
LSH-image/
├── conf/                         [B]
│   ├── config.yaml               # 路径、档位、D、B、R、K、Q、m、bucket_cap、seed、n_parts
│   └── spark.yaml
├── common/                       [B]
│   ├── config.py                 # 读取 config.yaml，派生全部随机种子
│   └── spark_session.py          # 统一创建 SparkSession
├── data_prep/
│   ├── download.md               [C]
│   ├── pack_parquet.py           [C]
│   └── synth_features.py         [B]
├── features/
│   ├── extract.py                [C]
│   ├── phash.py                  [C]
│   └── whiten.py                 [B]
├── lsh/                          [A]（纯 NumPy，不依赖 PySpark）
│   ├── simhash.py  minhash.py  mih.py
│   ├── banding.py  multiprobe.py
│   └── params.py
├── pipeline/                     [B]
│   ├── build_index.py  query_batch.py
│   └── near_dup.py  connected_components.py
├── eval/
│   ├── brute_force.py  metrics.py   [A]
│   └── spark_metrics.py             [B]
├── experiments/                  e01…e13，负责人见第 10 节
├── demo/                         （已有）
│   ├── app.py  providers/fixture.py  providers/interfaces.py  contract/   [保持兼容，改动需三人确认]
│   ├── providers/lsh.py          [C]  真实 LSHSearchProvider
│   ├── export_index.py           [C]
│   └── templates/  static/       [C]  m 滑块、ECharts 看板
├── tests/
│   ├── test_simhash.py test_minhash.py test_mih.py test_banding.py   [A]
│   ├── test_whiten.py test_pipeline_local.py                         [B]
│   ├── test_phash.py test_pack_parquet.py test_lsh_provider.py       [C]
│   └── 已有测试                                                      [全员保持通过]
├── results/  figures/            figures/make_figs.py [C]
├── requirements.txt              [B]
└── README.md                     [C]
```

规范：

- 所有随机量由 `config.seed` 派生，实验一键复现：`python experiments/e02_simhash_params.py --tier S`。
- 所有图表由 `figures/make_figs.py` 从 CSV 生成，不手工作图。
- `lsh/` 内函数不导入 PySpark，B 在 `mapPartitions` 中调用、C 在 Flask 中复用、A 的单测无需启动 Spark。

---

## 12. 三人分工总览

| 角色 | 定位 | 负责目录 | 主导实验 | 硬门槛 |
|---|---|---|---|---|
| **A** | 算法与评测核心 | `lsh/`、`eval/metrics.py`、`eval/brute_force.py`、算法单测 | E2、E3、E6、E9、E13 | 三族单测全过；理论预测误差 ≤ 10%；mAP 损失 ≤ 0.01 |
| **B** | Spark 分布式引擎与性能 | `conf/`、`common/`、`features/whiten.py`、`pipeline/`、`eval/spark_metrics.py`、`data_prep/synth_features.py` | E4、E5、E8、E10、E11、E12 | 双 Worker 跑通；3 次 Shuffle 与倾斜治理有实测 CSV；手写边界合规 |
| **C** | 数据、特征、近重复与演示 | `data_prep/`（除合成）、`features/extract.py`、`features/phash.py`、`demo/` 真实接入、`figures/` | E1、E7 | S/M 档数据与特征产出；pHash 一致率 ≥ 99%；真实索引接回现有页面 |

---

## 13. 成员 A：算法与评测

**职责边界**：A 写出“正确、可证明、可预测”的 LSH 算法与评测口径；不负责 Spark 调度与数据准备，但对端到端准确率指标负责。

### A-1 SimHash 签名（`lsh/simhash.py`）· Must

| 项 | 内容 |
|---|---|
| 输入 | 白化特征矩阵 `X: float32[n, D]`、`B`、`R`、`seed` |
| 输出 | `make_hyperplanes(D, B, R, seed) -> float32[D, B·R]`；`sign_batch(X, W, B, R) -> int64[n, B]`（每带一个整数码）；`project(X, W) -> float32[n, B·R]`（供多探针使用） |
| 要求 | 批量矩阵运算，不逐行循环；同一 seed 结果完全一致 |
| 验收 | `tests/test_simhash.py`：10⁵ 对随机向量实测碰撞率与 1 − θ/π 绝对误差 < 0.01 |

### A-2 分带与多探针（`lsh/banding.py`、`lsh/multiprobe.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | `band_keys(codes, R) -> list[int]`，键为 `(b << R) | code`；`probe_keys(proj_row, B, R, m) -> list[int]` |
| 要求 | 只用整数键；MinHash 分带键用 `(b, tuple(...))` 再映射为确定性整数 |
| 验收 | `tests/test_banding.py`：不同 (带号, 码) 不冲突；m ∈ {0,1,2} 时探测键数恰为 b·(1+m) 且无重复；翻转位确为 |proj| 最小的 m 位 |

### A-3 理论模型与参数优选（`lsh/params.py`）· Must

| 项 | 内容 |
|---|---|
| 输入 | `results/gt_topk_<tier>.npz` 中的 `pos_cos`、`all_cos_sample` |
| 输出 | `p_simhash(cos)`、`p_cand(p, b, r)`、`predict_recall(pos_cos, b, r)`、`predict_cand_rate(all_cos, b, r)`、`choose_params(...)` 返回最优 (b, r) 和完整网格表 |
| 交付 | `results/params_grid_<tier>.csv`（b, r, k, R̂, Ĉ），S 曲线数据 |
| 验收 | 能复现 7.2 节理论参数表；网格结果与 E2 实测对比误差 ≤ 10% 或给出偏差解释（如特征分布非独立、多探针相关性） |

### A-4 MinHash（`lsh/minhash.py`）· Should

| 项 | 内容 |
|---|---|
| 输出 | `to_multiset_counts(x, Q)`、`minhash_signature(counts, A, Bc, QMAX) -> int64[K]`、`generalized_jaccard(x, y)` |
| 要求 | p = 2^31 − 1，保证 a、e < 2^31，乘积不溢出 int64 |
| 验收 | `tests/test_minhash.py`：与 datasketch 对照；Ĵ 均值误差 < 0.01；实测方差与 J(1−J)/k 吻合；多重集 Jaccard 与 Σmin/Σmax 数值一致 |

### A-5 Bit-sampling 与多索引哈希（`lsh/mih.py`）· Should

| 项 | 内容 |
|---|---|
| 输出 | `bit_sample_keys(h64, idx, B, R)`；`mih_keys(h64, segments=8) -> list[int]`；`hamming(a, b)` |
| 验收 | `tests/test_mih.py`：d_H ≤ 7 的样本对 100% 召回；Bit-sampling 实测碰撞率 ≈ 1 − d_H/64 |

### A-6 暴力真值（`eval/brute_force.py`）· Must

| 项 | 内容 |
|---|---|
| 输入 | `features/white_<model>_<tier>.parquet`、查询 id 列表 |
| 输出 | `results/gt_topk_<tier>.npz`（字段见 16.4）；广义 Jaccard 暴力 Top-100（供 E6） |
| 要求 | 分块矩阵乘法；排除查询自身；与 `faiss.IndexFlatIP` 交叉验证 Top-k 一致 |

### A-7 评测指标（`eval/metrics.py`）· Must

| 函数 | 说明 |
|---|---|
| `average_precision` / `mean_ap` | 固定口径，排除查询自身 |
| `recall_at_k(cands, gt_topk, k)` | LSH 层召回 |
| `candidate_rate(cand_counts, n_db)` | 候选率 |
| `pr_curve(scores, labels, taus)` | 近重复 P-R，返回 P ≥ 0.95 的最大 R、最佳 F1 阈值 |
| `mean_std(values)` | 多种子统计 |

所有成员计算指标时**只调用本模块**，不各自实现。

### A-8 主导实验

| 实验 | 脚本 | 产出 |
|---|---|---|
| E2 | `experiments/e02_simhash_params.py` | (b, r) × m 网格的理论与实测召回、候选率 CSV |
| E3 | `experiments/e03_end2end.py` | S/M 档暴力 mAP、LSH mAP、mAP 损失 |
| E6 | `experiments/e06_minhash_vs_simhash.py` | 估计误差 vs 理论方差；两族精度-成本表；Jaccard/余弦双口径召回 |
| E9 | `experiments/e09_stability.py` | 5 种子均值 ± 标准差 |
| E13 | `experiments/e13_mllib.py` | 与 MLlib LSH 的结果一致性与成本参考 |

### A-9 文档

报告“算法”与“复杂度”章节、E2/E3/E6/E9/E13 实验分析、附录 A 公式。

---

## 14. 成员 B：Spark 分布式与性能

**职责边界**：B 把 A 的纯函数算法和 C 的数据/特征放到 Spark 上高效、可复现地跑起来，并量化分布式成本；不改算法数学定义。

### B-1 环境与公共配置 · Must

| 项 | 内容 |
|---|---|
| 交付 | Spark 3.5.x Standalone（1 Master + 2 Worker）安装说明；`conf/config.yaml`、`conf/spark.yaml`；`common/config.py`、`common/spark_session.py`；扩充 `requirements.txt` |
| 要求 | `PYTHONHASHSEED=0`；开启 eventLog；`local[*]` 与 `spark://localhost:7077` 一键切换 |
| 验收 | Web UI 显示 2 个 Worker 均 ALIVE；同一配置重跑结果一致；环境自检脚本输出 Java/Spark/Python 版本 |

### B-2 分布式 PCA 白化（`features/whiten.py`）· Must

| 项 | 内容 |
|---|---|
| 输入 | `features/raw_<model>_<tier>.parquet`；训练集仅限 Caltech + MIRFLICKR（group = −1 且非 Copydays） |
| 输出 | `results/whiten_params.npz`（`mu`、`P`、训练集 id 清单摘要）；`features/white_<model>_<tier>.parquet` |
| 要求 | `mapPartitions` 内先 stack 成矩阵再 `X.T @ X`；`treeReduce(depth=2)`；broadcast `mu`、`P` |
| 验收 | `tests/test_whiten.py`：小数据上与 sklearn PCA(whiten=True) 结果一致（符号无关）；白化后协方差近似单位阵 |

### B-3 建索引（`pipeline/build_index.py`）· Must

| 项 | 内容 |
|---|---|
| 输入 | 白化特征 / pHash；签名族参数（simhash / minhash / mih） |
| 输出 | `partitionBy(P).cache()` 的 `(band_key, id)` 索引 RDD；桶大小分布（P50/P90/P99/max）写入 CSV；可选落盘 `results/index_<algo>_<tier>/` |
| 要求 | 调用 `lsh/` 中的函数，不复制算法代码 |

### B-4 批量查询与重排（`pipeline/query_batch.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | 每个查询的 `(qid, [(id, score)...topk], cand_count)`，写入 `results/query_<algo>_<tier>.parquet` |
| 要求 | 查询端与索引使用同一分区器形成 co-partitioned join；`distinct` 跨带/跨探针去重；实现 broadcast 与 join 两种重排 |
| 验收 | `tests/test_pipeline_local.py`：`local[*]` 小数据上与纯 NumPy 结果逐项一致 |

### B-5 近重复自连接与倾斜治理（`pipeline/near_dup.py`）· Should

| 项 | 内容 |
|---|---|
| 输出 | 候选对、校验后的边 `results/edges_<algo>_<tier>.parquet`；被截断桶数与涉及图片数（累加器） |
| 要求 | 支持“不处理 / 截断 M / 自适应细分”三种模式；校验支持余弦 ≥ τ 与汉明 ≤ d |

### B-6 连通分量（`pipeline/connected_components.py`）· Could

迭代 `join + reduceByKey(min)`，每 5 轮 checkpoint；输出 `results/clusters_<tier>.parquet`、迭代轮数、簇大小分布。

### B-7 Spark 指标采集（`eval/spark_metrics.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | `collect_stage_metrics(exp_name, params) -> 追加到 results/metrics_<exp>.csv` |
| 要求 | 通过 REST API（`:4040`）或 eventLog 读取 numTasks、executorRunTime、shuffleReadBytes、shuffleWriteBytes；所有实验脚本统一调用 |

### B-8 合成特征（`data_prep/synth_features.py`）· Must

按 5.3 节生成 XL 档 10⁶ 条，副本数 ≤ 5，仅供 E4。

### B-9 主导实验

| 实验 | 脚本 | 产出 |
|---|---|---|
| E4 | `experiments/e04_scale.py` | S→M→L→XL 运行成本与 Shuffle 字节曲线 |
| E5 | `experiments/e05_parallelism.py` | 分区 × Worker 的加速比、并行效率、Task 数 |
| E8 | `experiments/e08_skew.py` | 桶大小长尾图；三种模式的成本与召回 |
| E10 | `experiments/e10_rerank_mode.py` | broadcast vs join 交叉点 |
| E11 | `experiments/e11_cc.py` | τ 网格下簇纯度、迭代轮数 |
| E12 | `experiments/e12_mapreduce.py` + 改写的 InvertedIndex | Spark vs MapReduce 成本与 IO |

### B-10 文档

报告“分布式设计”章节（Stage 图、3 次 Shuffle、co-partitioned join、broadcast vs join、倾斜、迭代连通分量）、E4/E5/E8/E10–E12 分析、环境部署说明。

---

## 15. 成员 C：数据、特征、近重复与演示

**职责边界**：C 提供干净可追溯的数据和高质量特征，负责近重复实验的结论，并把真实算法接回仓库已有的演示页面；不重写已有 Flask 路由与页面框架。

### C-1 数据下载与校验（`data_prep/download.md`）· Must

| 项 | 内容 |
|---|---|
| 交付 | 各数据集下载命令、文件数量、校验和、许可说明 |
| 要求 | 数据放在 Linux 文件系统（如 `~/data`），不放 `/mnt/c` |

### C-2 预处理与打包（`data_prep/pack_parquet.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | `data/parquet/<dataset>/*.parquet`（Schema 见 16.1）；`results/gt_holidays.json`（查询 → 正例）；`results/gt_copydays.json`（原图 → 变体及攻击类型）；`data/tiers/{S,M,L}.txt` 档位清单；缩略图目录与 `id → 文件` 映射 |
| 要求 | EXIF 转正、短边 256、128～256 MB 分片、全局唯一整数 id |
| 验收 | `tests/test_pack_parquet.py`：数量与官方一致；每个 Holidays 查询至少一个正例；id 无重复 |

### C-3 深度特征提取（`features/extract.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | `features/raw_<model>_<tier>.parquet`（`id`、`vec`）；模型名、权重版本、预处理参数写入同目录 `meta.json` |
| 要求 | 支持 DINOv2 ViT-S/14、ResNet-50+GeM、CLIP ViT-B/32；Spark `mapPartitions` 版与单机多进程版共用同一预处理和推理函数；支持多尺度与 4 方向选项 |
| 验收 | 两种提取方式对同一批图结果一致（数值误差 < 1e-4） |

### C-4 pHash（`features/phash.py`）· Must

| 项 | 内容 |
|---|---|
| 输出 | `phash64(img) -> int`；`features/phash_<tier>.parquet`（`id`、`h64`） |
| 验收 | `tests/test_phash.py`：与 `imagehash.phash` 逐位一致率 ≥ 99% |

### C-5 真实检索器接入（`demo/providers/lsh.py`、`demo/export_index.py`）· Must

| 组件 | 实现协议（`demo/providers/interfaces.py`） | 说明 |
|---|---|---|
| `DeepFeatureExtractor` | `FeatureExtractor` | 与离线提取同模型、同预处理，加载 `whiten_params.npz` 做白化与 L2 |
| `SimHashCandidateRetriever` | `CandidateRetriever` | 加载导出的超平面与桶表，调用 `lsh/` 的签名与多探针函数 |
| `CosineReranker` | `Reranker` | 精确余弦，分数在 [−1, 1]，返回连续 rank |
| `LoadedIndex` | `SearchIndex` | `version` 标识参数与数据档位 |
| `LSHSearchProvider` | `SearchProvider` | 返回 `status=ready`、`source=lsh`；通过 `create_app(provider=...)` 注入 |

`export_index.py` 把桶表、超平面 W、白化参数、库特征、`id → 缩略图` 映射导出为 `npz + SQLite`。

验收：

- 已有测试（单元、HTTP 冒烟、读取接口、检索器替换）全部继续通过；默认仍为 `FixtureSearchProvider`。
- 新增 `tests/test_lsh_provider.py`：小索引上与离线 `query_batch` 结果一致。
- 启动参数可切换：`python -m demo.app --provider fixture|lsh --index-dir ...`。
- 上传 Holidays 查询图能返回真实 Top-k 与真实余弦分数。

### C-6 演示扩展（`demo/templates/`、`demo/static/`）· Should

| 功能 | API 变化（向后兼容） | 页面 |
|---|---|---|
| 多探针滑块 | `POST /api/search` 增加可选 `m`（默认 0，取 0/1/2）；响应增加可选 `candidate_count` | 工具栏滑块，实时显示候选数 |
| 真实去重簇 | `GET /api/duplicates` 读取 E7/E11 结果，填入真实 `hamming_distance`、`threshold` | 原图与变体同位切换，按簇浏览 |
| 实验看板 | `GET /api/experiments` 读取 `results/metrics_*.csv` 与实验 CSV | ECharts 展示理论 vs 实测、规模、并行度曲线 |

API 契约变更先更新 `demo/contract/api_contract.md` 并经 A、B 确认；新字段缺省时保持原有行为。

### C-7 图表（`figures/make_figs.py`）· Must

从 `results/*.csv` 批量生成报告所需全部图表；图表编号与报告一致。

### C-8 主导实验

| 实验 | 脚本 | 产出 |
|---|---|---|
| E1 | `experiments/e01_feature.py` | 3 模型 Holidays 暴力 mAP（确定主特征）；± 白化 / 多尺度 / 4 方向 / αQE 消融表 |
| E7 | `experiments/e07_neardup.py` | Copydays 按 crop / jpeg / strong 分列，pHash-MIH vs SimHash vs 并集的 P-R 曲线 |

### C-9 文档

报告“数据”“特征”“近重复”“系统实现与演示”章节、README、演示脚本、报告统稿（套用学院实验报告模板）。

---

## 16. 跨成员接口契约

以下契约是三人并行开发的前提，任何修改须三人确认后提交。

### 16.1 图像 Parquet Schema（C 提供）

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | int64 | `前缀 × 10^7 + 序号` |
| `src` | string | 数据集名 |
| `group` | int32 | 组号，干扰图为 −1 |
| `is_query` | bool | 是否查询图 |
| `attack` | string | Copydays 攻击类型（crop/jpeg/strong），其余为空 |
| `bytes` | binary | 缩放后图像字节 |

### 16.2 特征文件（C 提供原始，B 提供白化）

- 原始：`features/raw_<model>_<tier>.parquet`，列 `id: int64`、`vec: array<float32>`。
- 白化：`features/white_<model>_<tier>.parquet`，同 Schema，已 L2 归一化。
- 白化参数：`results/whiten_params.npz`，含 `mu`、`P`。
- pHash：`features/phash_<tier>.parquet`，列 `id: int64`、`h64: int64`。

### 16.3 LSH 纯函数（A 提供）

- `lsh/` 只依赖 NumPy 与标准库。
- 函数签名见 A-1～A-5；输入输出均为 NumPy 数组或 Python 整数列表。
- 所有随机参数由 `(config.seed, 族名, 参数)` 派生，B 与 C 加载同一配置即得到同一超平面/哈希系数。

### 16.4 暴力真值（A 提供）

`results/gt_topk_<tier>.npz`：

| 字段 | 类型 |
|---|---|
| `qids` | int64[Q] |
| `topk_ids` | int64[Q, 100] |
| `topk_scores` | float32[Q, 100] |
| `pos_cos` | float32[...] |
| `all_cos_sample` | float32[...] |

### 16.5 实验 CSV 统一表头（B 制定，全员遵守）

```text
exp, tier, algo, feature, b, r, m, k_sig, seed, n_parts, workers,
brute_map, lsh_map, map_loss, recall_at_100, cand_rate,
pred_recall, pred_cand_rate, stage_time_s, shuffle_read_bytes, shuffle_write_bytes, notes
```

不适用的字段留空，不填 0。

### 16.6 演示 API（已有，C 维护）

以 `demo/contract/api_contract.md` 为准；新增字段只能是可选字段，状态语义见第 3 节。

---

## 17. 任务依赖关系

```mermaid
flowchart LR
    B1["B-1 环境与配置"] --> B2["B-2 白化"]
    C2["C-2 数据打包"] --> C3["C-3 特征提取"]
    C2 --> C4["C-4 pHash"]
    C3 --> E1["E1 特征选型 (C)"]
    E1 --> B2
    B2 --> A6["A-6 暴力真值"]
    A1["A-1 SimHash"] --> A2["A-2 分带/多探针"]
    A6 --> A3["A-3 参数优选"]
    A2 --> B3["B-3 建索引"]
    B2 --> B3
    B3 --> B4["B-4 批量查询/重排"]
    A3 --> E2["E2/E3 (A)"]
    B4 --> E2
    A7["A-7 指标"] --> E2
    B4 --> E45["E4/E5 (B)"]
    B7["B-7 指标采集"] --> E45
    A5["A-5 MIH"] --> B5["B-5 自连接"]
    C4 --> B5
    B3 --> B5
    B5 --> E7["E7 近重复 (C)"]
    B5 --> E8["E8 倾斜 (B)"]
    A4["A-4 MinHash"] --> E6["E6 (A)"]
    B3 --> E6
    B4 --> C5["C-5 真实检索器"]
    C5 --> C6["C-6 演示扩展"]
    E2 --> C6
    E7 --> C6
```

可立即并行开展、无前置依赖的任务：A-1、A-2、A-4、A-5、A-7（用随机向量开发与测试）；B-1、B-7（用玩具 RDD 开发）；C-1、C-2、C-4。

---

## 18. 协作与提交规范

- **分支**：`main` + 个人分支 `feat/algo-eval`（A）、`feat/spark-pipeline`（B）、`feat/data-feature-demo`（C）；通过 Pull Request 合入，至少一名其他成员审阅。
- **合入前必须通过**：`python -m unittest discover -s tests -v`；改动 `demo/` 时额外跑 `tests/http_smoke.py` 与 `tests/http_read_views_smoke.py`。
- **目录所有权**：只改自己负责的目录；需改他人目录时在 PR 中 @ 对方审阅。
- **结果文件**：实验 CSV 提交到仓库；大文件（Parquet、特征、索引）不入库，在 `data_prep/download.md` 或 README 中写明生成命令。
- **结果登记**：每交付一项可复现结果，在 `docs/项目现状与待实现功能.md` 中登记命令、参数、数据档位、种子与实测值。
- **不虚构数据**：未计算的指标保持 `null`/空；演示页面必须区分 `fixture` 与 `lsh`。

---

## 19. 风险与降级

| 风险 | 负责人 | 对策 |
|---|---|---|
| CPU 特征提取慢 | C | 有 GPU 的机器负责提取；降级为 ResNet-50 单尺度；L 档可选 |
| torch 在 executor 中不稳定 | C、B | `set_num_threads(1)`、减小 batch 与并发；降级为单机脚本提取 |
| Holidays 旋转图拉低 mAP | C | 使用转正版或查询端 4 方向；报告单列说明 |
| LSH 召回不到 0.95 | A | 加多探针（m=2）→ 增大 b → 适当降低 r；以理论表为依据 |
| 自连接候选对爆炸 | B | 截断大桶 + 先在 S 档调好 τ 和参数 |
| WSL2 内存不足 | B | `.wslconfig` 设 memory ≥ 12GB；executor 内存不超过一半 |
| 主线指标未达标 | 全员 | 收缩范围：保留 SimHash + S/M 档 + E1～E5 + 演示，暂停 MinHash、COCO 与 Could 项 |
| 范围过大 | 全员 | 严格按 Must → Should → Could 推进 |

---

## 20. 报告与答辩分工

### 20.1 报告结构与执笔人

| 章节 | 内容 | 执笔 |
|---|---|---|
| 1 | 问题定义与应用场景（以图搜图、图库去重） | C |
| 2 | 数据（基准 + 干扰集 + 合成档的用途边界） | C |
| 3 | 特征（选型实验、白化推导、消融） | C（白化推导 B） |
| 4 | **算法**：分带框架 → SimHash 推导 → MinHash 无偏性与方差 → 多重集展开等价性 → MIH 鸽笼原理 → 参数优选理论模型 → 多探针 | A |
| 5 | **复杂度与通信量** | A |
| 6 | **分布式设计**：Stage 图、3 次 Shuffle、co-partitioned join、broadcast vs join、倾斜、迭代连通分量 | B |
| 7 | **实验**：三层评估 → 理论 vs 实测 → 参数 / 规模 / 并行度 → 两族对决 → 近重复 | A（E2/E3/E6/E9/E13）、B（E4/E5/E8/E10–E12）、C（E1/E7） |
| 8 | 系统实现与演示 | C |
| 9 | 结论、局限（单机 Standalone、合成档边界、特征旋转敏感）与展望 | 三人共同 |
| — | 统稿、格式、作者信息 | C |

### 20.2 答辩

| 部分 | 内容 | 负责人 |
|---|---|---|
| PPT 算法页 | 碰撞概率、S 曲线、理论 vs 实测 | A |
| PPT 分布式页 | Stage 图、Shuffle、倾斜、加速比 | B |
| PPT 数据与特征页 | 数据组成、特征消融、近重复结果 | C |
| 现场演示 | 见下 | C 操作，B 保障运行环境 |

**演示脚本**：

1. 上传一张 Holidays 查询图，展示真实 Top-10 与余弦分数（`source=lsh`）；
2. 拖动多探针 m 滑块，展示候选数与召回变化；
3. 打开近重复视图，展示 Copydays 副本簇；
4. 打开实验看板，展示“理论 vs 实测”图。

---

## 21. 参考资料

### 21.1 计算框架

| 名称 | 链接 |
|---|---|
| Spark RDD 编程指南 | https://spark.apache.org/docs/latest/rdd-programming-guide.html |
| Spark Standalone | https://spark.apache.org/docs/latest/spark-standalone.html |
| Spark 监控与 REST API | https://spark.apache.org/docs/latest/monitoring.html |
| Spark 调优 | https://spark.apache.org/docs/latest/tuning.html |
| Spark MLlib LSH（仅对照） | https://spark.apache.org/docs/latest/ml-features.html#locality-sensitive-hashing |
| WSL 安装 | https://learn.microsoft.com/windows/wsl/install |

### 21.2 LSH 与近似检索

| 名称 | 链接 |
|---|---|
| MMDS 第 3 章 | http://infolab.stanford.edu/~ullman/mmds/ch3.pdf |
| datasketch | https://github.com/ekzhu/datasketch |
| FALCONN | https://github.com/FALCONN-LIB/FALCONN |
| FAISS | https://github.com/facebookresearch/faiss |
| ann-benchmarks | https://github.com/erikbern/ann-benchmarks |
| GraphFrames（仅参考） | https://github.com/graphframes/graphframes |

### 21.3 图像特征与检索

| 名称 | 链接 |
|---|---|
| DINOv2 | https://github.com/facebookresearch/dinov2 |
| torchvision 模型库 | https://pytorch.org/vision/stable/models.html |
| open_clip | https://github.com/mlfoundations/open_clip |
| cnnimageretrieval-pytorch | https://github.com/filipradenovic/cnnimageretrieval-pytorch |
| revisitop | https://github.com/filipradenovic/revisitop |
| imagehash | https://github.com/JohannesBuchner/imagehash |
| imagededup | https://github.com/idealo/imagededup |
| Flask / ECharts | https://github.com/pallets/flask ・ https://github.com/apache/echarts |
| Same Energy（界面参考） | https://same.energy/ |

### 21.4 论文

| 论文 | 对应内容 |
|---|---|
| Indyk & Motwani, STOC 1998 | LSH 定义 |
| Broder, 1997 | MinHash |
| Charikar, STOC 2002 | SimHash：1 − θ/π |
| Lv et al., Multi-Probe LSH, VLDB 2007 | 多探针 |
| Norouzi et al., Multi-Index Hashing, TPAMI | 多索引哈希 |
| Ioffe, ICDM 2010 | 加权 MinHash（拓展） |
| Jégou & Chum, ECCV 2012 | PCA 白化 |
| Radenović et al., TPAMI 2018 | GeM、αQE、白化 |
| Oquab et al., DINOv2, 2023 | 主特征 |
| Jégou et al., ECCV 2008 | Holidays 数据集 |
| Douze et al., CIVR 2009 | Copydays 数据集 |

数据集使用前阅读许可条款，并在报告中注明来源。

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

| # | 问题 | 相关成员 |
|---|---|---|
| 1 | 字符串当键：Python 字符串哈希随机化，必须设 `PYTHONHASHSEED`，本项目统一整数键 | A、B |
| 2 | 未中心化就做 SimHash：每位碰撞率 ≥ 0.5，候选集爆炸 | A、B |
| 3 | 在 Holidays 上学白化：数据泄漏 | B、C |
| 4 | 逐行计算外积：分区内先 stack 再 `X.T @ X` | B |
| 5 | 迭代算法不做 checkpoint：血缘过长 | B |
| 6 | broadcast 过大（> 约 1 GB）：改用 join | B |
| 7 | MinHash 整数溢出：p 取 2^31−1，a、e < 2^31 | A |
| 8 | 把“近似”写成“错误”：正确性 = 可预测、可解释的召回曲线 + 单元测试 | A |
| 9 | WSL 访问 `/mnt/c` 很慢：数据放 ext4 | B、C |
| 10 | 在线与离线特征不一致：Flask 端必须复用同一预处理、同一白化参数、同一超平面 | C |
| 11 | 演示把样例当实测：`fixture` 与 `lsh` 必须在界面和响应中区分 | C |

## 附录 C：局域网集群评估（结论：不做）

| 维度 | 评估 |
|---|---|
| 搭建难度 | 三台机器统一 Java / Spark / Python / torch 版本；WSL2 默认 NAT 需端口转发或镜像网络；数据路径一致或共享存储；校园网 AP 隔离与防火墙。失败风险不低 |
| 收益 | 只增加“分布式说服力”，对算法展示和准确率无提升 |
| 结论 | 不放在关键路径上。单机 Standalone（2 Worker）已能展示 Stage、Shuffle、分区并行等全部分布式概念。Must 与 Should 项全部完成后可作为加分项，报告单独成节 |
