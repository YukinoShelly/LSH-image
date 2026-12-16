"""Check real gallery responses, invalid requests, and labelled Copydays negatives."""
from collections import Counter
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
import argparse
import json

from tests.http_smoke import NoRedirects, local_base, multipart


def confusion(pairs, truth, gallery):
    """Count every query/gallery pair once, including positives missed by the buckets."""
    expected = {}
    for original, variants in truth.items():
        for variant, attack in variants.items():
            if variant in expected or original not in gallery:
                raise ValueError("duplicate query or missing original")
            expected[variant] = (original, attack)
    found = set()
    stats = {}
    for original, attack in expected.values():
        row = stats.setdefault(attack, Counter(tp=0, fp=0, tn=0, fn=0))
        row["fn"] += 1
        row["tn"] += len(gallery) - 1
    for pair in pairs:
        original = pair["left"]["image_id"]
        variant = pair["right"]["image_id"]
        if (variant, original) in found or original not in gallery or variant not in expected:
            raise ValueError("unknown or duplicate prediction")
        found.add((variant, original))
        target, attack = expected[variant]
        valid = target == original
        if attack != pair["variant_type"] or valid is not pair["verified"]:
            raise ValueError("UI label disagrees with independent ground truth")
        row = stats[attack]
        row["tp" if valid else "fp"] += 1
        row["fn" if valid else "tn"] -= 1
    return stats


def verify(url, root):
    url = local_base(url)
    opener = build_opener(ProxyHandler({}), NoRedirects())
    def get(path):
        with opener.open(url + path, timeout=30) as res:
            return res.read()

    cases = []
    request_ids = set()

    def submit(name, fields=(), files=(), error=None):
        raw, kind = multipart(fields, files)
        req = Request(url + "/api/search", raw, {"Content-Type": kind})
        try:
            with opener.open(req, timeout=90) as res:
                code, obj = res.status, json.load(res)
        except HTTPError as exc:
            with exc:
                code, obj = exc.code, json.load(exc)
        rid = obj["request_id"]
        if not rid or rid in request_ids:
            raise AssertionError("missing or reused request id")
        request_ids.add(rid)
        if error:
            if code != 400 or obj.get("error", {}).get("code") != error or "results" in obj:
                raise AssertionError((name, code, obj))
        elif code != 200 or obj["source"] != "lsh" or obj["status"] != "ready":
            raise AssertionError((name, code, obj))
        cases.append(dict(case=name, http=code, result=error or "ready"))
        return obj

    example = json.loads(get("/api/examples"))["examples"][0]
    qid = example["image_id"]
    photo = ("image","query.jpg","image/jpeg",get(example["thumbnail_url"]))
    form = [("image_id", qid)]
    pos = set(map(str, json.loads((root / "full/gt_holidays.json").read_text())[qid]))
    prev = -1
    for m in range(3):
        controls = [("m", str(m)), ("k", "10")]
        by_id = submit(f"example-{m}", form + controls)
        by_file = submit(f"upload-{m}", controls, [photo])
        ids = [r["image_id"] for r in by_file["results"]]
        if len(set(ids)) != 10 or qid in ids or not pos.intersection(ids[:2]):
            raise AssertionError("missing expected neighbor, duplicate hit, or self-match")
        if by_id["results"] != by_file["results"] or by_file["candidate_count"] < prev:
            raise AssertionError("upload, example, or probe monotonicity mismatch")
        prev = by_file["candidate_count"]
    angular = [("mode", "angular")]
    scanned = submit("angular-example", form + angular)
    uploaded = submit("angular-upload", angular, [photo])
    if (scanned["results"] != uploaded["results"] or not scanned["results"]
            or scanned["results"][0]["image_id"] not in pos
            or any(hit["image_id"] == qid for hit in scanned["results"])
            or scanned["signature_scan"] != uploaded["signature_scan"]
            or not 0 < scanned["candidate_count"] <= scanned["signature_scan"]["count"]):
        raise AssertionError("signature search did not produce a valid example/upload match")
    for name, bad in (("unknown", [("mode","other")]), ("empty", [("mode","")]),
                      ("repeat", angular*2), ("probe-conflict", angular+[("m","0")])):
        submit("mode-"+name, form + bad, error="invalid_mode")
    submit("mode-file", form, [("mode","bad.txt","text/plain",b"angular")], error="invalid_mode")
    if submit("angular-recovery", form+angular+[("k","1")])["results"] != scanned["results"][:1]:
        raise AssertionError("signature search failed to recover")
    for value in ("-1","3","00","1.0","１","9"*5000):
        submit("invalid-m-" + (value if len(value)<5 else "long"), form+[("m",value)], error="invalid_m")
    submit("extra-probe", form+[("m","1"),("m","2")], error="invalid_m")
    submit("zero-k", form+[("k","0")], error="invalid_k")
    submit("invalid-id", [("image_id","missing")], error="unknown_image_id")
    submit("two-sources", form, [photo], "ambiguous_input")
    submit("no-source", error="missing_input")
    submit("broken-jpeg", files=[("image","bad.jpg","image/jpeg",b"not-a-jpeg")],error="invalid_image")
    submit("empty-image", files=[("image","empty.jpg","image/jpeg",b"")],error="invalid_image")
    submit("oversize",files=[("image","big.jpg","image/jpeg",bytes(10*1024*1024+1))],error="image_too_large")
    if submit("recovery",form+[("k","1")])["results"] != submit("prefix",form)["results"][:1]:
        raise AssertionError("ranking changed after invalid requests")
    catalogue = json.loads(get("/api/duplicates"))
    pairs = catalogue["pairs"]
    truth = json.loads((root / "copydays/gt_copydays.json").read_text())
    import pyarrow.parquet as pq
    distractors = pq.read_table(root / "mini/parquet/caltech256", columns=["id"])["id"].to_pylist()
    gallery = set(truth).union(map(str,distractors))
    matrix = confusion(pairs,truth,gallery)
    geometry = catalogue.get("geometry_pairs", [])
    extra = {}
    if geometry:
        if (len({p["right"]["image_id"] for p in geometry}) != len(geometry)
                or any(p["support"] < max(p["min_support"], p["margin"]*p["runner"]) for p in geometry)):
            raise AssertionError("invalid spatial evidence or duplicate query")
        extra = dict(geometry=confusion(geometry,truth,gallery), geometry_pairs=len(geometry))
        for side in ("left","right"):
            if not get(geometry[0][side]["thumbnail_url"]).startswith(b"\xff\xd8"):
                raise AssertionError("geometry thumbnail is not a JPEG")
    runs = json.loads(get("/api/experiments"))["runs"]
    for r in runs:
        if r["file"] == "e07_geometry.csv" and r["split"] == "all":
            checked = matrix if r["method"] == "union" else extra["geometry"]
            if any(checked[r["attack"]][k] != r[k] for k in ("tp", "fp", "fn")):
                raise AssertionError("dashboard metrics disagree with served predictions")
    exps = Counter(r["exp"] for r in runs)
    if set(exps) != {f"e{i:02}" for i in range(1,14)}:
        raise AssertionError("missing dashboard experiment")
    return dict(http=cases, experiments=exps, gallery=len(gallery), copydays=matrix, **extra,
                pairs=len(pairs), clusters=len({p["cluster_id"] for p in pairs}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:5056")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("test-output/verification.json"))
    args = p.parse_args()
    result = verify(args.url, args.data)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(len(result["http"]), "HTTP cases passed", result["copydays"])
