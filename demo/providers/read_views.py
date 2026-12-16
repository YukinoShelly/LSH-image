"""Bounded, read-only views of the project CSVs and E7's registered JPEGs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re

TABLES = {
    "metrics_e01.csv": ("e01", "feature tier", "brute_map"),
    "e01_ablation_mini.csv": ("e01", "feature tier", "brute_map"),
    "e02_measured_s.csv": ("e02", "", "b r m recall cand_rate"),
    "e02_probe_grid_s.csv": ("e02", "", "b r m recall cand_rate pareto"),
    "e02_probe_grid_m.csv": ("e02", "", "b r m recall cand_rate pareto"),
    "e03_angular.csv": ("e03", "tier seed", "bits radius library signatures_scanned cand_rate max_rate recall_at_100 map_at_100 map_loss median_search_ms"),
    "e03_binary_filter.csv": ("e03", "tier", "bits raw_cand_rate raw_recall_at_100 rerank_rate recall_at_100 map_at_100"),
    "metrics_e03.csv": ("e03", "algo tier", "b r m lsh_map recall_at_100 cand_rate"),
    "e04_scale_s.csv": ("e04", "source label tier", "records median_s"),
    "e05_parallelism_s.csv": ("e05", "algo tier", "workers partitions median_s"),
    "e06_comparison_s.csv": ("e06", "algo tier", "hashes b r recall_cosine recall_jaccard map_at_k cand_rate candidate_s"),
    "e08_skew_s.csv": ("e08", "algo tier mode", "edges recall_vs_none elapsed_s"),
    "e09_stability_s.csv": ("e09", "algo tier", "seed_base m map recall cand_rate"),
    "e10_rerank_s.csv": ("e10", "label tier rerank", "records partitions median_s min_topk_overlap"),
    "e11_cc_s.csv": ("e11", "algo tier", "threshold largest clusters iterations purity_multi"),
    "e12_mapreduce_s.csv": ("e12", "engine tier", "input_pairs buckets median_s"),
    "e13_mllib_mini.csv": ("e13", "algo tier", "compared max_distance_error recall build_s query_s"),
    "e07_geometry.csv": ("e07", "attack method split", "queries tp fp fn precision recall absent_false_accepts"),
    "e07_pr_copydays.csv": ("e07", "attack method tier source", "precision recall f1 tp fp fn"),
}


def read_csv(path, labels, metrics):
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            try:
                row = {name: record[name].strip() for name in labels.split()}
                if not all(row.values()):
                    continue
                for key in metrics.split():
                    value = float(record[key])
                    if not math.isfinite(value):
                        raise ValueError(key)
                    row[key] = int(value) if value.is_integer() else value
                for key in ("hd_max", "cos_min", "mse", "theory_mse", "cap", "sub_bits"):
                    if record.get(key) and math.isfinite(float(record[key])):
                        row[key] = float(record[key])
                yield row
            except (KeyError, ValueError, TypeError, AttributeError):
                continue


def experiments(directory):
    runs = []
    if directory:
        root = Path(directory)
        predicted = {(row["b"], row["r"]): row
                     for row in read_csv(root / "params_grid_s.csv", "", "b r R_hat C_hat")}
        for filename, (exp, labels, metrics) in TABLES.items():
            if filename == "metrics_e03.csv" and not (root / filename).exists():
                filename = "metrics_e03_s.csv"
            for row in read_csv(root / filename, labels, metrics):
                if exp == "e02":
                    if filename == "e02_measured_s.csv":
                        if row["m"] != 0:
                            continue
                        row.update(predicted.get((row["b"], row["r"]), {}))
                        row["group"] = "S · Spark / m=0"
                    else:
                        row["tier"] = "M" if filename.endswith("_m.csv") else "S"
                        row["group"] = f"{row['tier']} · 本机 / m={row['m']}"
                if filename == "e07_geometry.csv":
                    row["tier"] = "Copydays"
                row.setdefault("tier", "S")
                runs.append(dict(row, file=filename, exp=exp))
    return {"source": "csv" if runs else "none", "runs": runs}


class DuplicateGallery:
    def __init__(self, directory=None):
        self.response = {"source": "lsh", "pairs": []}
        self.files = {}
        if directory is None:
            return
        root = Path(directory).resolve()
        self.response["pairs"] = self._register(root, "duplicates/")
        geometry = root / "geometry"
        if not geometry.is_symlink() and (geometry / "pairs.json").is_file():
            self.response["geometry_pairs"] = self._register(geometry, "duplicates/geometry/")

    def _register(self, root, prefix):
        payload = json.loads((root / "pairs.json").read_text(encoding="utf-8"))
        for pair in payload["pairs"]:
            for side in ("left", "right"):
                photo = pair[side]
                image_id = photo["image_id"]
                if not re.fullmatch(r"[0-9]{1,19}", image_id):
                    raise ValueError("invalid duplicate image id")
                path = root / f"{image_id}.jpg"
                filename = f"{prefix}{path.name}"
                if photo["thumbnail_url"] != "/media/" + filename or path.is_symlink() or not path.is_file():
                    raise ValueError(f"invalid E7 thumbnail for {image_id}")
                self.files[filename] = path
        return payload["pairs"]
