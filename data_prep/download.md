# 数据来源与下载记录

本文件记录实际使用的数据源、可复现的下载命令，以及原始来源失效后的替代方案。数据本体不入库（`data/` 已在 `.gitignore` 中）。

## 已下载

数据落在 `~/data/raw/`，打包产物落在 `~/data/parquet/s/`。

### Holidays（检索主基准）

INRIA 原始站点已失效：`lear.inrialpes.fr/~jegou/data/jpg1.zip` 与 `.../data.php` 均返回 301 → 404（2026-12 实测）。手册推荐的 Hugging Face 镜像 `galilai-group/INRIA-holidays` 只有加载脚本，脚本内部转向 Kaggle。

实际使用的源：

```bash
kaggle datasets download -d vadimshabashov/inria-holidays -p ~/data/raw/holidays --unzip
# 2.7 GB / 1491 张 jpg / 自带 groundtruth.json（500 组查询+相似图）
```

目录结构：`images/*.jpg` + `groundtruth.json`。**用 `groundtruth.json` 作分组依据**，不解析文件名。

### Caltech-256（干扰图）

```bash
kaggle datasets download -d jessicali9530/caltech256 -p ~/data/raw/caltech256 --unzip
# 2.3 GB；解压后含 256_ObjectCategories/ 与 256_objectcategories/ 两个内容相同的目录
```

⚠️ 解压后有两个大小写不同的同名目录，各 1.2 GB、内容重复。打包脚本自动只取 `256_ObjectCategories/`，另一个可以删掉省 1.2 GB：

```bash
rm -rf ~/data/raw/caltech256/256_objectcategories
```

官方的 `data.caltech.edu` 源同样可用（1.18 GB），但实测只有 **0.15 MB/s**，比 Kaggle 慢 20 倍（Kaggle 约 3–13 MB/s）。

### Copydays（近重复基准）— 未获取

四处来源全部失效，已决定**跳过 E7 近重复实验**，只做检索主线：

| 源 | 结果 |
| --- | --- |
| INRIA 原站 `copydays_original.zip` | 404 |
| HF `galilai-group/INRIA-CopyDays` | 只有加载脚本，无数据文件 |
| HF `Saketh1706/INRIA-CopyDays` | 同上 |
| Kaggle（`copydays` / `inria` / `near duplicate`） | 无此数据集 |

如果以后拿到压缩包，放到 `~/data/raw/copydays/` 即可补跑 E7；`features/phash.py` 与 `lsh/mih.py` 已经实现并通过单元测试，随时可以接上。

### 尚未下载（M / L 档可选）

| 数据集 | 源 | 备注 |
| --- | --- | --- |
| MIRFLICKR-25K | Kaggle `matteocastrignano/mirflickr`（3 GB） | 官方站 `press.liacs.nl` 从本机不可达；M 档约 6 万张时再加 |
| COCO train2017 | `cocodataset.org`（18 GB） | L 档可选，当前不做 |

## 打包

```bash
cd ~/LSH-image
~/venvs/lsh/bin/python -m data_prep.pack_parquet \
    --holidays ~/data/raw/holidays \
    --caltech  ~/data/raw/caltech256 \
    --out      ~/data/parquet/s \
    --workers 8
```

产出：Parquet 分片（`id:long, src:string, group:int, is_query:bool, bytes:binary`）+ `manifest.json`（行数、字节数、分组统计、参数）。验收看三件事：

1. `total_rows` 应等于 Holidays 1491 + Caltech-256 张数；
2. `datasets.holidays.queries` 应为 500；
3. `datasets.caltech256.background_class` 为 1（`257.clutter` 背景类）。
