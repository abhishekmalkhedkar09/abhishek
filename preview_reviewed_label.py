from pathlib import Path

import cv2


BASE = Path(__file__).resolve().parent
image_path = BASE / "reviewed_labels/train/images/273271,112b80003f483eb4.jpg"
label_path = BASE / "reviewed_labels/train/labels/273271,112b80003f483eb4.txt"
output_path = BASE / "reviewed_labels/train/273271,112b80003f483eb4_preview.jpg"

image = cv2.imread(str(image_path))
if image is None:
    raise SystemExit(f"Could not read image: {image_path}")

height, width = image.shape[:2]
with label_path.open(encoding="utf-8") as labels:
    for index, line in enumerate(labels, start=1):
        fields = line.split()
        if len(fields) != 5:
            raise SystemExit(f"Invalid YOLO row {index}: {line.rstrip()}")
        class_id, cx, cy, bw, bh = fields
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        x1 = round((cx - bw / 2) * width)
        y1 = round((cy - bh / 2) * height)
        x2 = round((cx + bw / 2) * width)
        y2 = round((cy + bh / 2) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"{index}: person",
            (max(0, x1), max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

if not cv2.imwrite(str(output_path), image):
    raise SystemExit(f"Could not save preview: {output_path}")

print(f"Saved preview with {index if 'index' in locals() else 0} boxes: {output_path}")
