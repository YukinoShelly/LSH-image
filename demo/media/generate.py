#!/usr/bin/env python3
"""Generate original deterministic geometric fixtures using only Pillow.

Run this file from any directory. All outputs stay next to the generator.
No downloads, external images, fonts, model weights, or random state are used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance


ROOT = Path(__file__).resolve().parent
ORDERED_RESULT_IDS = ["ref-02", "ref-05", "ref-08", "ref-03", "ref-09", "ref-01"]
CROP_BOX = (240, 50, 660, 570)
COLOR_FACTOR = 1.2


def sky(size, top, bottom):
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for y in range(height):
        color = tuple((a * (height - 1 - y) + b * y) // (height - 1)
                      for a, b in zip(top, bottom))
        draw.line((0, y, width - 1, y), fill=color)
    return image


def mountains(size, *, blue=False):
    width, height = size
    image = sky(size, (79, 128, 156) if blue else (217, 163, 130),
                (211, 229, 209) if blue else (247, 223, 174))
    draw = ImageDraw.Draw(image)
    draw.ellipse((width * 69 // 100, height // 8, width * 81 // 100,
                  height // 8 + width * 12 // 100), fill=(250, 232, 176))
    draw.polygon([(0, height * 60 // 100), (width * 15 // 100, height * 26 // 100),
                  (width * 29 // 100, height * 49 // 100),
                  (width * 49 // 100, height * 20 // 100),
                  (width * 75 // 100, height * 52 // 100), (width, height * 37 // 100),
                  (width, height), (0, height)], fill=(101, 135, 142) if blue else (153, 133, 141))
    draw.polygon([(0, height * 77 // 100), (width * 27 // 100, height * 44 // 100),
                  (width * 43 // 100, height * 68 // 100),
                  (width * 64 // 100, height * 35 // 100), (width, height * 78 // 100),
                  (width, height), (0, height)], fill=(43, 88, 100) if blue else (99, 110, 123))
    draw.polygon([(0, height * 82 // 100), (width * 48 // 100, height * 73 // 100),
                  (width, height * 85 // 100), (width, height), (0, height)],
                 fill=(130, 183, 177) if blue else (119, 158, 153))
    for line in range(5):
        y = height * (85 + line * 3) // 100
        draw.line((width * (18 + line * 2) // 100, y, width * (74 - line * 3) // 100, y),
                  fill=(181, 212, 197), width=2)
    return image


def coast():
    image = sky((640, 640), (113, 171, 192), (230, 220, 183))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 330, 639, 639), fill=(76, 135, 147))
    for row in range(6):
        draw.line((0, 360 + row * 34, 639, 360 + row * 34), fill=(136, 183, 183), width=2)
    draw.polygon([(0, 520), (160, 440), (310, 495), (450, 640), (0, 640)], fill=(94, 111, 96))
    draw.polygon([(160, 360), (165, 230), (213, 230), (220, 360)], fill=(243, 227, 191))
    draw.rectangle((158, 215, 221, 236), fill=(110, 76, 68))
    draw.polygon([(153, 215), (189, 182), (226, 215)], fill=(146, 82, 66))
    draw.rectangle((181, 251, 199, 276), fill=(71, 108, 116))
    draw.rectangle((181, 327, 199, 360), fill=(71, 108, 116))
    return image


def forest():
    image = sky((512, 768), (114, 155, 144), (211, 220, 175))
    draw = ImageDraw.Draw(image)
    draw.ellipse((330, 60, 420, 150), fill=(238, 221, 167))
    draw.polygon([(0, 570), (130, 420), (310, 530), (512, 400), (512, 768), (0, 768)], fill=(100, 142, 119))
    for x, y, height, width in ((64, 550, 240, 120), (171, 600, 330, 155),
                                (335, 560, 290, 145), (451, 690, 370, 170)):
        draw.rectangle((x - 7, y - 40, x + 7, y + 40), fill=(99, 88, 69))
        draw.polygon([(x, y - height), (x - width // 2, y), (x + width // 2, y)], fill=(42, 91, 79))
    draw.polygon([(210, 768), (251, 606), (272, 606), (320, 768)], fill=(205, 191, 146))
    return image


def dunes():
    image = sky((1000, 560), (173, 183, 178), (244, 225, 187))
    draw = ImageDraw.Draw(image)
    draw.ellipse((735, 67, 822, 154), fill=(250, 231, 184))
    draw.polygon([(0, 410), (235, 240), (470, 410), (710, 250), (1000, 400),
                  (1000, 560), (0, 560)], fill=(199, 160, 112))
    draw.polygon([(0, 470), (300, 335), (670, 510), (1000, 370),
                  (1000, 560), (0, 560)], fill=(168, 125, 89))
    draw.polygon([(0, 520), (280, 450), (610, 560), (0, 560)], fill=(230, 190, 129))
    return image


def meadow():
    image = sky((640, 480), (133, 179, 183), (225, 230, 192))
    draw = ImageDraw.Draw(image)
    draw.ellipse((72, 52, 156, 136), fill=(246, 225, 158))
    draw.polygon([(0, 330), (180, 220), (420, 360), (640, 245), (640, 480), (0, 480)], fill=(125, 158, 111))
    draw.polygon([(0, 400), (290, 310), (640, 420), (640, 480), (0, 480)], fill=(72, 124, 102))
    draw.polygon([(242, 480), (345, 348), (366, 352), (333, 480)], fill=(213, 204, 150))
    for x, y in ((95, 405), (139, 440), (488, 417), (552, 450)):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(236, 207, 130))
    return image


def empty_query():
    image = sky((600, 600), (176, 193, 202), (245, 245, 231))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 370), (148, 332), (332, 380), (600, 321), (600, 600), (0, 600)], fill=(239, 239, 224))
    draw.polygon([(0, 480), (280, 432), (600, 473), (600, 600), (0, 600)], fill=(216, 226, 218))
    draw.line((375, 324, 375, 460), fill=(93, 113, 111), width=4)
    draw.polygon([(378, 328), (432, 347), (378, 369)], fill=(184, 109, 88))
    return image


def verify(manifest):
    digests = set()
    pixel_digests = set()
    for record in manifest["images"]:
        path = ROOT / record["filename"]
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as decoded:
            decoded.load()
            assert decoded.mode == "RGB"
            assert decoded.size == (record["width"], record["height"])
            pixel_digest = hashlib.sha256(decoded.tobytes()).hexdigest()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == record["sha256"]
        assert digest not in digests and pixel_digest not in pixel_digests
        digests.add(digest)
        pixel_digests.add(pixel_digest)
    with Image.open(ROOT / "ref-02.png") as original, Image.open(ROOT / "ref-05.png") as variant:
        expected = ImageEnhance.Color(original.crop(CROP_BOX)).enhance(COLOR_FACTOR)
        assert ImageChops.difference(expected, variant).getbbox() is None


def main():
    original = mountains((960, 600), blue=True)
    fixtures = [
        ("query-hit", "暖色山湖查询样例", "queries", mountains((720, 480))),
        ("query-empty", "雪原空结果查询样例", "queries", empty_query()),
        ("ref-02", "蓝色山湖原图", "results", original),
        ("ref-05", "蓝色山湖裁剪调色变体", "results", ImageEnhance.Color(original.crop(CROP_BOX)).enhance(COLOR_FACTOR)),
        ("ref-08", "海岸灯塔", "results", coast()),
        ("ref-03", "林间小径", "results", forest()),
        ("ref-09", "沙丘落日", "results", dunes()),
        ("ref-01", "草地山谷", "results", meadow()),
    ]
    manifest = {
        "images": [],
        "queries": {"hit": "query-hit", "empty": "query-empty"},
        "ordered_result_ids": ORDERED_RESULT_IDS,
        "duplicate_pair": {
            "left_id": "ref-02", "right_id": "ref-05", "variant_type": "crop_and_color",
            "crop_box": list(CROP_BOX), "color_factor": COLOR_FACTOR,
        },
    }
    for image_id, title, role, image in fixtures:
        filename = image_id + ".png"
        path = ROOT / filename
        image.save(path, format="PNG", optimize=False, compress_level=9)
        manifest["images"].append({
            "image_id": image_id, "title": title, "filename": filename,
            "thumbnail_url": "/media/" + filename, "width": image.width,
            "height": image.height, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "role": role,
        })
    verify(manifest)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated and decoded {len(fixtures)} distinct PNG fixtures; crop/color relation verified.")


if __name__ == "__main__":
    main()
