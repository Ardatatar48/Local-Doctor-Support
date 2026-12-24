"""
Helpers to highlight the suspected problem area on an MRI image.
Qwen2.5-VL can return bounding boxes as JSON; this file parses them and paints the area red.
No extra installs needed (only Pillow).
"""
import json
import re

from PIL import Image, ImageDraw, ImageFilter

GROUND_PROMPT = (
    "Look at this MRI image. Locate the main abnormal area "
    "(for example a disc herniation, disc bulge, or spinal canal compression). "
    'Output ONLY a JSON list like [{"bbox_2d": [x1, y1, x2, y2], "label": "short name"}]. '
    "If you see no abnormality, output []."
)


def parse_boxes(raw):
    """Extract [(x1, y1, x2, y2, label), ...] from the model's text answer."""
    boxes = []
    data = []
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
        except Exception:
            data = []
    if isinstance(data, list):
        for d in data:
            bb = d.get("bbox_2d") if isinstance(d, dict) else None
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                try:
                    boxes.append((*[float(v) for v in bb], str(d.get("label", ""))))
                except (TypeError, ValueError):
                    pass
    if not boxes:  # fallback: any four numbers in brackets
        num = r"(-?\d+(?:\.\d+)?)"
        for mm in re.finditer(r"\[\s*" + r"\s*,\s*".join([num] * 4) + r"\s*\]", raw):
            boxes.append((*[float(v) for v in mm.groups()], ""))
    return boxes


def draw_highlight(image_path, boxes, out_path):
    """Paint the boxes as a soft red glow with a thin red outline. Returns out_path or None."""
    img = Image.open(image_path).convert("RGBA")
    W, H = img.size
    clean = []
    for x1, y1, x2, y2, *_ in boxes:
        x1, x2 = sorted((max(0, min(W - 1, x1)), max(0, min(W - 1, x2))))
        y1, y2 = sorted((max(0, min(H - 1, y1)), max(0, min(H - 1, y2))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        if (x2 - x1) * (y2 - y1) > 0.85 * W * H:  # whole image = meaningless
            continue
        clean.append((x1, y1, x2, y2))
    if not clean:
        return None

    radius = max(4, min(W, H) // 40)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for b in clean:
        gd.rounded_rectangle(b, radius=radius, fill=(255, 0, 0, 120))
    glow = glow.filter(ImageFilter.GaussianBlur(max(2, W // 120)))
    out = Image.alpha_composite(img, glow)
    od = ImageDraw.Draw(out)
    for b in clean:
        od.rounded_rectangle(b, radius=radius, outline=(255, 40, 40, 255), width=max(2, W // 200))
    out.convert("RGB").save(out_path)
    return out_path
