# Presentation Outline: Pedestrian Detection and Counting using YOLOv8

Standalone Phase 2 project; no Phase 1 material or comparison is included.

## Slide 1 — Title

- **Pedestrian Detection and Counting using YOLOv8**
- Student: [Your name]
- Class / department: [Your class]
- Teacher: [Teacher's name]
- Date: [Presentation date]

## Slide 2 — Problem and motivation

- Manually counting pedestrians in video takes time.
- A detector can identify people frame by frame.
- Tracking can connect detections and support line-crossing counts.
- Scope: image detection and video/webcam counting.

## Slide 3 — Objectives

- Detect people and save an annotated image.
- Batch-process images placed in the project's `images` folder.
- Track people in video using ByteTrack.
- Display the number visible in each frame.
- Count each track ID once when it crosses a horizontal line.
- Save an annotated video when an output path is supplied.

## Slide 4 — Tools and model

- Python, OpenCV, and Ultralytics.
- YOLOv8n with existing COCO-pretrained `yolov8n.pt`.
- Person class ID `0`.
- ByteTrack for video tracking.
- **Important:** pretrained inference only; not custom-trained.

## Slide 5 — System architecture

```text
Image / Video / Webcam -> OpenCV -> YOLOv8n person detection
Image -> count + annotate + save
Image folder -> count each image + save annotated copies
Video -> ByteTrack IDs -> horizontal-line crossing -> display/save
```

## Slide 6 — How the counting works

- Counting line is placed at a fraction of frame height (`--line-y 0.60` means 60%).
- Compare each track's bounding-box center between frames.
- A change from one side of the line to the other is a crossing.
- Store IDs already counted, so one track contributes only once.
- Current visible people and cumulative unique crossings are different values.

## Slide 7 — Implementation and demo

- Main file: `main.py`.
- Batch image input folder: `images`; annotated copies go to `outputs/images`.
- Show an image annotation: [insert screenshot/output].
- Show video annotation: [insert screenshot from `outputs/pedestrian_video_counted.mp4`].
- Run command:

```powershell
.\venv\Scripts\python.exe .\main.py --source ".\videos\WIN_20261217_15_45_14_Pro.mp4" --line-y 0.60 --output ".\outputs\pedestrian_video_counted.mp4"
```

## Slide 8 — Observed results

- Image test: [enter the count from a verified run].
- Video test: [enter the final count printed by the program].
- Annotated output: `outputs/pedestrian_video_counted.mp4`.
- Verified manual ground-truth count: [watch the full original video and enter count].
- Absolute count error: [calculate after the manual count is verified].
- Percentage count error: [calculate only if the manual count is greater than zero].
- Accuracy / precision / recall / F1 / processing FPS: **not measured**.

Do not present the program's count as a ground-truth count or as an accuracy percentage.

## Slide 9 — Dataset and training status

- The extracted dataset was not used for model training.
- Sampled labels contain multiple class IDs (including `0`, `32`, and `37`).
- Supplied YAML files have an old Linux absolute path and a one-class definition.
- These must be reconciled with the actual dataset and class mapping before custom training.
- This project uses the existing COCO-pretrained weights only.

## Slide 10 — Limitations and future work

- Occlusion, crowded scenes, small people, and lighting can affect detections.
- Tracking ID switches can change the count.
- Each ID is counted once; repeated crossings by one person are ignored.
- The current method uses one horizontal line and does not report direction.
- Future evaluation could use a manually annotated test video and frame-level ground truth.

## Slide 11 — Conclusion

- The implementation supports still-image detection and video/webcam tracking.
- ByteTrack and a horizontal line provide a simple unique-person crossing counter.
- Add only the confirmed program count and verified manual count before presenting results.
- The model remains pretrained and has not been custom-trained.

## Slide 12 — Viva questions to prepare

1. What is YOLOv8 used for here?
2. What is ByteTrack and why is tracking needed?
3. How does the program decide that a person crossed the line?
4. How is double-counting prevented?
5. What does the displayed number of people mean compared with the crossing total?
6. Were the weights custom-trained? Why or why not?
7. How will you calculate the count error?
8. Why are precision, recall, F1, and FPS marked not measured?
9. What issues would need to be fixed before training on the extracted dataset?
10. What are the main limitations of this approach?
