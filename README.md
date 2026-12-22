# Pedestrian Detection and Counting using YOLOv8

This standalone Phase 2 project uses a COCO-pretrained YOLOv8n model to detect people in images and videos. For video and webcam input, ByteTrack follows detections across frames and the program counts each tracked person once when their box center crosses a horizontal line.

## Requirements

Install the packages in the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run with a webcam

```powershell
.\venv\Scripts\python.exe .\main.py --source 0 --output .\outputs\pedestrian_counted.mp4
```

Press **Q** in the video window to stop. The annotated video is saved to `outputs\pedestrian_counted.mp4`.

## Run with a video

```powershell
.\venv\Scripts\python.exe .\main.py --source ".\videos\WIN_20261217_15_45_14_Pro.mp4" --line-y 0.60 --output ".\outputs\pedestrian_video_counted.mp4"
```

The same program works with other video file paths. `--line-y` sets the counting line as a fraction of frame height. Press **Q** to stop early; otherwise, it processes the full video.

## Count people in an image

```powershell
.\venv\Scripts\python.exe .\main.py --source ".\reviewed_labels\train\images\273271,112b80003f483eb4.jpg"
```

The program prints the number of people detected and saves an annotated image under `outputs`. Image mode counts detections in one frame; it does not count line crossings.

## Count people in a folder of images

Put supported image files (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, or `.webp`) in the project's `images` folder, then run:

```powershell
.\venv\Scripts\python.exe .\main.py --source ".\images"
```

The program prints the detected-person count for each image and saves annotated copies in `outputs\images`. To choose a different output folder, add `--output ".\your_output_folder"`. The input images are not changed. If the folder has no supported images, the program reports that clearly.

## Options

- `--source`: image path, image folder, video path, stream URL, or webcam index; default is `0`.
- `--weights`: model weights file; default is `yolov8n.pt`.
- `--conf`: confidence threshold; default is `0.35`.
- `--line-y`: video counting line from `0.0` to `1.0`; default is `0.60`.
- `--output`: optional path for an annotated image or video; when the source is an image folder, this is the output folder.

## Method

1. OpenCV reads the image or video frames.
2. YOLOv8n detects the COCO `person` class (class ID `0`).
3. ByteTrack assigns IDs across video frames.
4. The program draws person boxes and, for video, a counting line and crossing total.

## Model and data status

The current program uses the downloaded pretrained `yolov8n.pt` weights. It has not been custom-trained on the extracted dataset. The extracted dataset labels include multiple class IDs, while the existing YAML describes one class and contains an old Linux path. Correct those before using the extracted data for custom training.

## Evaluation

The program counts each tracked person ID only once, even if that person crosses the line more than once. For a comparable manual count, count each distinct person who crosses the line at least once in the original video. Then calculate absolute error as `|model count - manual count|` and percentage error as `absolute error / manual count * 100`; percentage error is undefined when the manual count is zero. Precision, recall, F1, and processing FPS are not measured by this project.

Known limitations include missed people during occlusion, track ID switches in dense crowds, and reduced accuracy in poor lighting or unusual camera views. Each track ID is counted only once, even if a person crosses the line multiple times.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the current measured run and [PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md) for the presentation structure.
