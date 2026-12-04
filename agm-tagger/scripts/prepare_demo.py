"""Write one deterministic, artificial calibration image into the import root."""
import hashlib
import io
import os
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    root = Path(os.environ.get("AGM_IMPORT_ROOT", "imports")).resolve()
    dest = root / "training-card" / "test-chart.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (960, 800), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    for i, rgb in enumerate([(90, 115, 145), (153, 95, 77), (108, 133, 108), (157, 137, 85)]):
        draw.rectangle((i * 240, 0, (i + 1) * 240 - 1, 499), fill=rgb)
    for y in range(500, 800):
        level = round(255 * (y - 500) / 299)
        draw.line((0, y, 959, y), fill=(level,) * 3)
    data = io.BytesIO()
    image.save(data, format="PNG")
    payload = data.getvalue()
    if dest.exists():
        if dest.read_bytes() != payload:
            raise SystemExit(f"Demo path already has different content: {dest}")
    else:
        with dest.open("xb") as stream:
            stream.write(payload)
    print("source_uri: training-card/test-chart.png")
    print("source_type: synthetic_calibration")
    print("shoot_id: demo-calibration")
    print("asset_id: sha256:" + hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
