# -*- coding: utf-8 -*-
"""Compose the six SHAP waterfall plots into one paper-ready figure."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
SOURCE_DIR = ROOT / "experiment" / "outputs" / "figures" / "shap_examples"
OUT_DIR = ROOT / "experiment" / "outputs" / "figures"

TITLE = "图 13  典型病例SHAP瀑布图"
TITLE_FONT_SIZE = 30
PANEL_FONT_SIZE = 23
POSITIVE_COLOR = np.array([0x7F, 0xC8, 0xA9], dtype=float)
NEGATIVE_COLOR = np.array([0x1F, 0x5F, 0xA8], dtype=float)
FONT_CANDIDATES = {
    False: [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ],
    True: [
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ],
}

CASES = [
    (
        "(a)",
        "气阴两虚",
        "470455",
        "figure_shap_waterfall_01_qiyin.png",
    ),
    (
        "(b)",
        "痰热互结",
        "463298",
        "figure_shap_waterfall_02_tanre.png",
    ),
    (
        "(c)",
        "肝肾阴虚",
        "449302",
        "figure_shap_waterfall_03_ganshen.png",
    ),
    (
        "(d)",
        "热盛伤津",
        "475071",
        "figure_shap_waterfall_04_reshang.png",
    ),
    (
        "(e)",
        "肝胃郁热",
        "419162",
        "figure_shap_waterfall_05_ganwei.png",
    ),
    (
        "(f)",
        "阴阳两虚",
        "431925",
        "figure_shap_waterfall_06_yinyang.png",
    ),
]


def load_font(size, bold=False):
    for path in FONT_CANDIDATES[bold] + FONT_CANDIDATES[False]:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError(
        "No CJK font found. Add a font path to FONT_CANDIDATES before running."
    )


def draw_centered_text(draw, box, text, font, fill="#111111"):
    left, top, right, bottom = box
    text_box = draw.textbbox((0, 0), text, font=font)
    width = text_box[2] - text_box[0]
    height = text_box[3] - text_box[1]
    x = left + (right - left - width) / 2 - text_box[0]
    y = top + (bottom - top - height) / 2 - text_box[1]
    draw.text((x, y), text, font=font, fill=fill)


def recolor_shap_panel(image):
    """Replace default red/blue SHAP colors with the paper's cool palette."""
    image = image.convert("RGBA")
    pixels = np.asarray(image).copy()
    rgb = pixels[..., :3].astype(float) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_channel = rgb.max(axis=2)
    min_channel = rgb.min(axis=2)
    delta = max_channel - min_channel
    safe_delta = np.where(delta > 0, delta, 1.0)
    saturation = np.divide(
        delta,
        max_channel,
        out=np.zeros_like(delta),
        where=max_channel > 0,
    )

    hue = np.zeros_like(max_channel)
    nonzero = delta > 0
    red_max = nonzero & (max_channel == r)
    green_max = nonzero & (max_channel == g)
    blue_max = nonzero & (max_channel == b)
    hue[red_max] = ((g - b) / safe_delta)[red_max] % 6
    hue[green_max] = ((b - r) / safe_delta)[green_max] + 2
    hue[blue_max] = ((r - g) / safe_delta)[blue_max] + 4
    hue /= 6

    positive = ((hue < 0.08) | (hue > 0.92)) & (saturation > 0.04)
    negative = (hue > 0.50) & (hue < 0.68) & (saturation > 0.04)

    for mask, target_color in (
        (positive, POSITIVE_COLOR),
        (negative, NEGATIVE_COLOR),
    ):
        alpha = saturation[mask][..., None]
        recolored = 255.0 * (1.0 - alpha) + target_color * alpha
        pixels[..., :3][mask] = np.rint(recolored).astype(np.uint8)

    return Image.fromarray(pixels, mode="RGBA")


def main():
    images = []
    for panel_tag, syndrome, user_id, filename in CASES:
        image = Image.open(SOURCE_DIR / filename)
        image = recolor_shap_panel(image)
        # The source panels contain two old title lines at the top.
        image = image.crop((0, 58, image.width, image.height))
        images.append(
            (
                panel_tag,
                f"{panel_tag} {syndrome}（user_id={user_id}）",
                image,
            )
        )

    panel_width = max(image.width for _, _, image in images)
    panel_height = max(image.height for _, _, image in images)
    columns = 2
    rows = 3
    outer_margin = 42
    column_gap = 50
    row_gap = 30
    title_height = 72
    panel_label_height = 44

    canvas_width = (
        outer_margin * 2
        + panel_width * columns
        + column_gap * (columns - 1)
    )
    canvas_height = (
        outer_margin
        + title_height
        + rows * (panel_label_height + panel_height)
        + (rows - 1) * row_gap
        + outer_margin
    )
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(TITLE_FONT_SIZE, bold=True)
    panel_font = load_font(PANEL_FONT_SIZE)
    draw_centered_text(
        draw,
        (outer_margin, outer_margin // 2, canvas_width - outer_margin, title_height),
        TITLE,
        title_font,
    )

    for index, (_, panel_title, image) in enumerate(images):
        row = index // columns
        column = index % columns
        left = outer_margin + column * (panel_width + column_gap)
        top = (
            outer_margin
            + title_height
            + row * (panel_label_height + panel_height + row_gap)
        )
        draw_centered_text(
            draw,
            (left, top, left + panel_width, top + panel_label_height),
            panel_title,
            panel_font,
        )
        canvas.paste(image, (left, top + panel_label_height), image)

    output_path = OUT_DIR / "figure_13_shap_waterfall_typical_cases.png"
    canvas.save(output_path, dpi=(300, 300))
    print("saved:", output_path)


if __name__ == "__main__":
    main()
