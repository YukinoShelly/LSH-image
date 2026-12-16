# 数据来源、校验与复现

以下命令在项目根目录的 Bash 终端中执行。原始压缩包放在 `data/raw/`，检索库、消融实验和近重复检测分别使用 `data/full/`、`data/mini/` 和 `data/copydays/`。校验值对应下表所列镜像的实验版本。镜像重新打包后摘要可能会变，使用其他版本时需重新核对图片清单和数量。

## 检索数据

| 数据集 | 图片数 | 来源和用途 |
| --- | ---: | --- |
| [INRIA Holidays](https://thoth.inrialpes.fr/~jegou/data.php.html) | 1,491 张 | 以镜像自带的 groundtruth.json 定义 500 个查询和 991 个正例 |
| [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) | 30,607 张 | 只读 256_ObjectCategories 目录，含背景类，跳过另一份重复目录 |
| [MIRFLICKR-25K](https://press.liacs.nl/mirflickr/) | 25,000 张 | M 档额外干扰图，只取 mirflickr 目录中的 im*.jpg |
| [COCO train2017](https://cocodataset.org/#download) | 扩展项 | L 档可选数据，约 18 GB。打包时传入 `--coco train2017`，现有 S、M 档实验未使用 |

仓库只提供打包脚本、样例和实验记录。下载和使用原图时，请查阅各数据集的使用条件，逐张核对 Flickr 图片的授权与署名，分别核对 COCO 图片和标注的授权。

```bash
mkdir -p data/raw
cd data/raw
for slug in vadimshabashov/inria-holidays jessicali9530/caltech256 matteocastrignano/mirflickr
do
  curl -fL --retry 3 "https://api.kaggle.com/v1/datasets/download/$slug" -o "${slug##*/}.zip"
done
sha256sum -c <<'CHECKSUMS'
d6d4c62b438105106bcfe841481352bef5f1b705a224394aa6a6273b54f8bc33  inria-holidays.zip
bf63cd9115c8e1c75f2fc60a101ee3728b515cf6f5b28072dcf61a1ef39ad9d2  caltech256.zip
970da2b80f07a462b081fce027ab52115410806f7bfa94b8e03e48f948ae230a  mirflickr.zip
CHECKSUMS
unzip -q inria-holidays.zip -d holidays
unzip -q caltech256.zip '256_ObjectCategories/*' -d caltech256
unzip -q mirflickr.zip 'mirflickr25k/mirflickr/im*.jpg' -d mir
cd ../..
python -m data_prep.pack_parquet --holidays data/raw/holidays --caltech data/raw/caltech256 \
  --mirflickr data/raw/mir/mirflickr25k/mirflickr --data-root data/full --results-root data/full --workers 5 --thumb-side 224
```

若 Kaggle 要求登录，可用已配置的 Kaggle CLI 执行 `kaggle datasets download -d <slug> -p data/raw`。不要将凭据加入仓库。

打包程序按 EXIF 信息校正方向，将短边超过 256 像素的图片等比例缩小，再写入 Parquet 并生成缩略图。检查 `data/full/` 中的 `parquet/manifest.json`、`thumbnails_map.json`、`gt_holidays.json` 和 `tiers/{S,M}.txt`。S 档有 32,098 张图，M 档有 57,098 张。

全局 ID 的千万位前缀分别为 Holidays 1、Caltech-256 2、Copydays 3、MIRFLICKR 4 和 COCO 5。Copydays 用于独立评测。详细字段见[开发手册](../docs/LSH图像检索-开发手册v3.0.md)。

## MINI 特征消融

MINI 固定取 33 个 Holidays 小组的 74 张图，以及 38 个 Caltech 类别各 40 张。该样本用于单因素消融，结果与 S、M 档分开报告。E7 只使用其中的 Caltech 干扰图。运行前请按 [README](../README.md#从原始图像复现) 配置 DINOv2 源码和权重。

```bash
python -m data_prep.prepare_mini --holidays data/raw/holidays --caltech data/raw/caltech256 --out data/mini
python -m features.extract --parquet data/mini/parquet/{holidays,caltech256} \
  --out data/mini/features --tier MINI --model dinov2
python -m features.extract --parquet data/mini/parquet/{holidays,caltech256} \
  --out data/mini/multiscale --tier MINI --model dinov2 --scales 1.0,0.7071067812,1.4142135624
python - <<'PY'
import pathlib, yaml
p = pathlib.Path("data/mini").resolve()
cfg = yaml.safe_load(pathlib.Path("conf/config.yaml").read_text())
cfg["tiers"]["MINI"] = ["holidays", "caltech256"]
cfg["tier"] = "MINI"
cfg["paths"].update(data_root=str(p), features_dir=str(p / "features"), results_root=str(p / "results"))
(p / "config.yaml").write_text(yaml.safe_dump(cfg))
PY
python -m features.whiten --config data/mini/config.yaml --tier MINI --local
python -m experiments.e01_feature --features data/mini/features --ground-truth data/mini/parquet \
  --models dinov2 --tier MINI --out test-output --four-rotations data/mini/parquet/holidays \
  --multiscale data/mini/multiscale/raw_dinov2_mini.parquet
```

命令将结果写入 `test-output/e01_ablation_mini.csv`，可与[已记录的 MINI 数据](../results/e01_ablation_mini.csv)对照。四方向按查询与各张图库图片的最大相似度分别排序。查询扩展取前三个非自身近邻，用非负余弦的三次方加权，和原查询向量相加后归一化。

## 近重复检测

[INRIA 协议](https://thoth.inrialpes.fr/~jegou/data.php.html)列出裁剪、缩放加 JPEG 和强变换三类。通过 [Copydays 加载脚本](https://huggingface.co/datasets/Saketh1706/INRIA-CopyDays/blob/main/INRIA-CopyDays.py)定位 VISSL 镜像。实验使用 157 张官方原图和 229 张官方强变换图。官方 crop、jpeg 组未参与评测，下面的 `--controls` 会从原图生成两组对照图。

```bash
mkdir -p data/raw/copydays
cd data/raw
for name in original strong
do
  curl -fL --retry 3 "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_${name}.tar.gz" -o "copydays_${name}.tar.gz"
done
sha256sum -c <<'CHECKSUMS'
8b85b7914fd0145bc258bde3440f6a622243ca91ee085fe2025ce7bdeb0bfb8e  copydays_original.tar.gz
7852c64aa4a37e8329ce08159fc947c16f09c66737db0a2479a90fc9ae40760c  copydays_strong.tar.gz
CHECKSUMS
for name in original strong
do
  mkdir -p "copydays/$name"
  tar -xzf "copydays_${name}.tar.gz" -C "copydays/$name"
done
cd ../..
python -m data_prep.prepare_copydays --raw data/raw/copydays --out data/copydays --controls
python -m features.extract --parquet data/copydays/parquet/copydays --out data/copydays/features \
  --tier copydays --model dinov2 --threads 6 --batch-size 24
python -m experiments.e07_neardup --data data/copydays --distractors data/mini --out test-output
```

`--controls` 只补缺失的类型。将原图长边限制为 640，再做中心裁剪（宽、高各去掉 10%、25%、40%）或 JPEG 重编码（质量 15、40、65）。各有 471 张，标为 `control_crop`、`control_jpeg`，与官方样本区分。若有官方包，将其解压到 crop 和 jpeg 子目录，去掉该选项，重新打包、提取与测量。原图和变体的 ID 以新清单为准。

E7 使用 1,171 个变体各查一次，库内为 157 张原图和 MINI 中 1,520 张 Caltech 干扰图。省略 `--distractors` 能在仅有原图的图库上运行，精确率不可与带干扰图的结果直接比较。扫描时未入桶的正例也算漏检。示例图对的阈值固定为汉明距离不超过 7 或余弦相似度至少 0.80，各自须先命中相应候选集。连通分量由通过验证的所有边生成，未使用标注筛掉误报。
