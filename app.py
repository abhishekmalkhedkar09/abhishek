from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import subprocess

import cv2
import numpy as np
import imageio_ffmpeg
from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO

WEBSITE_DIR = Path(__file__).resolve().parent
WEIGHTS = WEBSITE_DIR.parent / "yolov8n.pt"

app = Flask(__name__)
image_model = YOLO(str(WEIGHTS))


@app.route("/")
def home():
    return send_from_directory(WEBSITE_DIR, "index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("media")
    if file is None:
        return jsonify(error="Choose a file first."), 400

    if file.mimetype.startswith("video/"):
        return analyze_video(file)

    data = np.frombuffer(file.read(), dtype=np.uint8)
    if data.size == 0:
        return jsonify(error="The image is empty."), 400

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="Could not read the image."), 400

    result = image_model.predict(
        image, classes=[0], conf=0.35, verbose=False
    )[0]

    count = len(result.boxes) if result.boxes is not None else 0
    success, encoded = cv2.imencode(".jpg", result.plot())

    if not success:
        return jsonify(error="Could not prepare the image."), 500

    return jsonify(
        count=count,
        image="data:image/jpeg;base64,"
              + base64.b64encode(encoded).decode("utf-8")
    )


def analyze_video(file):
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        extension = Path(file.filename).suffix.lower()
        source = folder / ("input" + extension)
        raw_output = folder / "processed.mp4"
        browser_output = folder / "result.mp4"

        file.save(str(source))
        capture = cv2.VideoCapture(str(source))

        if not capture.isOpened():
            capture.release()
            return jsonify(error="Could not open the video."), 400

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps) or fps <= 0:
            fps = 30

        tracker = YOLO(str(WEIGHTS))
        writer = None
        previous_y = {}
        counted_ids = set()
        crossings = 0

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                height, width = frame.shape[:2]
                line_y = int(height * 0.60)

                if writer is None:
                    writer = cv2.VideoWriter(
                        str(raw_output),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )
                    if not writer.isOpened():
                        return jsonify(error="Could not create video."), 500

                result = tracker.track(
    frame,
    persist=True,
    classes=[0],
    tracker="bytetrack.yaml",
    conf=0.35,
    imgsz=416,
    verbose=False
)[0]

                boxes = result.boxes
                people = len(boxes) if boxes is not None else 0

                if boxes is not None and boxes.id is not None:
                    coordinates = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().tolist()

                    for box, track_id in zip(coordinates, ids):
                        center_y = int((box[1] + box[3]) / 2)
                        old_y = previous_y.get(track_id)

                        if old_y is not None:
                            crossed = (
                                old_y < line_y <= center_y
                                or old_y > line_y >= center_y
                            )
                            if crossed and track_id not in counted_ids:
                                crossings += 1
                                counted_ids.add(track_id)

                        previous_y[track_id] = center_y

                annotated = result.plot()
                cv2.line(
                    annotated, (0, line_y), (width, line_y),
                    (0, 200, 255), 2
                )
                cv2.putText(
                    annotated,
                    f"People: {people}   Crossings: {crossings}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2
                )
                writer.write(annotated)
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if writer is None:
            return jsonify(error="The video has no readable frames."), 400

        try:
            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y", "-i", str(raw_output),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an", str(browser_output)
            ], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            return jsonify(error="Video conversion failed."), 500

        video_data = base64.b64encode(
            browser_output.read_bytes()
        ).decode("utf-8")

        return jsonify(
            count=crossings,
            video="data:video/mp4;base64," + video_data
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)