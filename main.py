"""Pedestrian detection and line-crossing count with YOLOv8 and ByteTrack."""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_source(value: str):
    """Treat a numeric source as a webcam index; otherwise use it as a path/URL."""
    return int(value) if value.isdecimal() else value


def run_image(model: YOLO, image_path: Path, output: str | None, confidence: float) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    result = model.predict(image, classes=[0], conf=confidence, verbose=False)[0]
    people = len(result.boxes) if result.boxes is not None else 0
    annotated = result.plot()
    cv2.putText(
        annotated,
        f"People in image: {people}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path = Path(output) if output else Path("outputs") / f"{image_path.stem}_phase2.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise SystemExit(f"Could not save annotated image: {output_path}")
    print(f"People detected in image: {people}")
    print(f"Saved annotated image to: {output_path.resolve()}")


def run_image_folder(
    model: YOLO, image_dir: Path, output_dir: Path, confidence: float
) -> None:
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No supported images found in: {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        output_path = output_dir / f"{image_path.stem}_phase2{image_path.suffix.lower()}"
        run_image(model, image_path, str(output_path), confidence)
    print(f"Processed {len(image_paths)} images from: {image_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect pedestrians and count each tracked person crossing a line."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Image, image folder, video, stream URL, or webcam index (default: 0).",
    )
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="YOLO weights file (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--conf", type=float, default=0.35, help="Detection confidence threshold."
    )
    parser.add_argument(
        "--line-y",
        type=float,
        default=0.60,
        help="Counting line height as a fraction of the frame (0.0 to 1.0).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output file, or output folder when --source is an image folder.",
    )
    args = parser.parse_args()

    if not 0.0 < args.line_y < 1.0:
        parser.error("--line-y must be between 0 and 1")

    source = parse_source(args.source)
    source_path = Path(args.source)
    if isinstance(source, str) and source_path.suffix.lower() in IMAGE_SUFFIXES:
        model = YOLO(args.weights)
        run_image(model, source_path, args.output, args.conf)
        return

    if isinstance(source, str) and source_path.is_dir():
        model = YOLO(args.weights)
        output_dir = Path(args.output) if args.output else Path("outputs") / "images"
        run_image_folder(model, source_path, output_dir, args.conf)
        return

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    model = YOLO(args.weights)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 30.0

    writer = None
    output_path = Path(args.output) if args.output else None
    previous_y: dict[int, int] = {}
    counted_ids: set[int] = set()
    total_crossings = 0
    window_name = "Pedestrian Detection and Counting"

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            height, width = frame.shape[:2]
            line_y = int(height * args.line_y)
            result = model.track(
                frame,
                persist=True,
                classes=[0],
                tracker="bytetrack.yaml",
                conf=args.conf,
                verbose=False,
            )[0]

            current_people = 0
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                coordinates = boxes.xyxy.cpu().numpy().astype(int)
                track_ids = (
                    boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                )
                current_people = len(coordinates)

                for (x1, y1, x2, y2), track_id in zip(coordinates, track_ids):
                    center_y = (y1 + y2) // 2
                    if track_id is not None:
                        track_id = int(track_id)
                        old_y = previous_y.get(track_id)
                        crossed = old_y is not None and (
                            (old_y < line_y <= center_y)
                            or (old_y > line_y >= center_y)
                        )
                        if crossed and track_id not in counted_ids:
                            total_crossings += 1
                            counted_ids.add(track_id)
                        previous_y[track_id] = center_y

                    label = f"person ID {track_id}" if track_id is not None else "person"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 220, 0),
                        2,
                        cv2.LINE_AA,
                    )

            cv2.line(frame, (0, line_y), (width, line_y), (0, 200, 255), 2)
            cv2.putText(
                frame,
                f"People in frame: {current_people}   Crossings: {total_crossings}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if output_path is not None:
                if writer is None:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(output_path), codec, fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise SystemExit(f"Could not create output video: {output_path}")
                writer.write(frame)

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if output_path is not None:
        print(f"Saved annotated video to: {output_path.resolve()}")
    print(f"Total unique tracked crossings: {total_crossings}")


if __name__ == "__main__":
    main()
