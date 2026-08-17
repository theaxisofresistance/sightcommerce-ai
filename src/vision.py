from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np

YOLO_BASELINE_MODEL = "yolo11n.pt"
COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
COCO_CLASS_TO_ID = {name: idx for idx, name in enumerate(COCO_CLASS_NAMES)}
DEFAULT_PROXY_CLASSES = ["refrigerator", "bottle", "cup", "dining table", "tv", "book"]

def point_in_rect(point, rect):
    x, y = point
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def point_in_polygon(point, polygon):
    contour = np.array(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(contour, point, False) >= 0

def normalized_rect_to_pixels(rect, width, height):
    x1, y1, x2, y2 = rect
    return int(x1*width), int(y1*height), int(x2*width), int(y2*height)


def pixels_rect_to_normalized(rect, width, height):
    x1, y1, x2, y2 = rect
    return (
        max(0.0, min(1.0, x1 / width)),
        max(0.0, min(1.0, y1 / height)),
        max(0.0, min(1.0, x2 / width)),
        max(0.0, min(1.0, y2 / height)),
    )


def draw_zone_overlay(frame, zone_rect, zone_polygon=None):
    if zone_polygon is not None:
        contour = np.array(zone_polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [contour], True, (0, 200, 255), 2)
        label_anchor = tuple(contour[0][0])
    else:
        x1, y1, x2, y2 = zone_rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        label_anchor = (x1, y1)

    cv2.putText(
        frame,
        "Product / Display Zone",
        (label_anchor[0], max(20, label_anchor[1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )


def infer_zone_rect(model, video_path, fallback_zone_rect, max_frames, sample_every):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return fallback_zone_rect

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    foot_points = []
    box_widths = []
    box_heights = []
    frame_idx = 0

    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_idx % sample_every != 0:
                continue

            results = model.predict(
                source=frame,
                classes=[0],
                verbose=False,
                conf=0.25,
                iou=0.50,
            )

            if not results or results[0].boxes is None:
                continue

            boxes = results[0].boxes.xyxy.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = box
                foot_points.append(((x1 + x2) / 2.0, y2))
                box_widths.append(x2 - x1)
                box_heights.append(y2 - y1)
    finally:
        cap.release()

    if len(foot_points) < 5:
        return fallback_zone_rect

    points = np.array(foot_points)
    bins_x = 12
    bins_y = 12
    heatmap, x_edges, y_edges = np.histogram2d(points[:, 0], points[:, 1], bins=[bins_x, bins_y], range=[[0, width], [0, height]])
    max_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    center_x = int((x_edges[max_idx[0]] + x_edges[max_idx[0] + 1]) / 2.0)
    center_y = int((y_edges[max_idx[1]] + y_edges[max_idx[1] + 1]) / 2.0)

    hotspot_mask_x = (points[:, 0] >= x_edges[max_idx[0]]) & (points[:, 0] <= x_edges[max_idx[0] + 1])
    hotspot_mask_y = (points[:, 1] >= y_edges[max_idx[1]]) & (points[:, 1] <= y_edges[max_idx[1] + 1])
    hotspot_points = points[hotspot_mask_x & hotspot_mask_y]
    if len(hotspot_points) >= 3:
        center_x = int(np.median(hotspot_points[:, 0]))
        center_y = int(np.median(hotspot_points[:, 1]))

    typical_width = int(np.percentile(box_widths, 60)) if box_widths else max(64, width // 10)
    typical_height = int(np.percentile(box_heights, 60)) if box_heights else max(120, height // 5)

    zone_width = max(int(typical_width * 2.1), width // 8)
    zone_height = max(int(typical_height * 1.15), height // 6)

    x1 = max(0, center_x - zone_width // 2)
    y1 = max(0, center_y - zone_height // 2)
    x2 = min(width - 1, x1 + zone_width)
    y2 = min(height - 1, y1 + zone_height)

    return (x1, y1, x2, y2)


def infer_zone_rect_from_coco_class(model, video_path, fallback_zone_rect, max_frames, sample_every, class_name):
    class_id = COCO_CLASS_TO_ID.get(class_name)
    if class_id is None:
        return fallback_zone_rect

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return fallback_zone_rect

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    candidate_boxes = []
    frame_idx = 0

    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_idx % sample_every != 0:
                continue

            results = model.predict(
                source=frame,
                classes=[class_id],
                verbose=False,
                conf=0.20,
                iou=0.50,
            )

            if not results or results[0].boxes is None:
                continue

            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy() if results[0].boxes.conf is not None else [1.0] * len(boxes)
            for box, confidence in zip(boxes, confidences):
                x1, y1, x2, y2 = box
                area = max(1.0, (x2 - x1) * (y2 - y1))
                candidate_boxes.append((confidence * area, box))
    finally:
        cap.release()

    if not candidate_boxes:
        return fallback_zone_rect

    candidate_boxes.sort(key=lambda item: item[0], reverse=True)
    best_box = np.array(candidate_boxes[0][1])
    center_x = float((best_box[0] + best_box[2]) / 2.0)
    center_y = float((best_box[1] + best_box[3]) / 2.0)
    box_width = float(best_box[2] - best_box[0])
    box_height = float(best_box[3] - best_box[1])

    x1 = int(np.clip(center_x - (box_width * 0.55), 0, width - 1))
    y1 = int(np.clip(center_y - (box_height * 0.55), 0, height - 1))
    x2 = int(np.clip(center_x + (box_width * 0.55), 0, width - 1))
    y2 = int(np.clip(center_y + (box_height * 0.55), 0, height - 1))

    if x2 <= x1 or y2 <= y1:
        return fallback_zone_rect

    return (x1, y1, x2, y2)


def scale_rect(rect, width, height, scale_x=1.0, scale_y=1.0):
    x1, y1, x2, y2 = rect
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    scaled_width = max(12.0, (x2 - x1) * scale_x)
    scaled_height = max(12.0, (y2 - y1) * scale_y)

    new_x1 = int(np.clip(center_x - scaled_width / 2.0, 0, width - 1))
    new_y1 = int(np.clip(center_y - scaled_height / 2.0, 0, height - 1))
    new_x2 = int(np.clip(center_x + scaled_width / 2.0, 0, width - 1))
    new_y2 = int(np.clip(center_y + scaled_height / 2.0, 0, height - 1))
    return (new_x1, new_y1, new_x2, new_y2)


def scale_polygon(polygon, width, height, scale_x=1.0, scale_y=1.0):
    points = np.array(polygon, dtype=np.float32)
    center = np.mean(points, axis=0)
    scaled = points.copy()
    scaled[:, 0] = center[0] + (scaled[:, 0] - center[0]) * scale_x
    scaled[:, 1] = center[1] + (scaled[:, 1] - center[1]) * scale_y
    scaled[:, 0] = np.clip(scaled[:, 0], 0, width - 1)
    scaled[:, 1] = np.clip(scaled[:, 1], 0, height - 1)
    return scaled


def polygon_to_rect(polygon, width, height):
    points = np.array(polygon, dtype=np.float32)
    x1 = int(np.clip(np.min(points[:, 0]), 0, width - 1))
    y1 = int(np.clip(np.min(points[:, 1]), 0, height - 1))
    x2 = int(np.clip(np.max(points[:, 0]), 0, width - 1))
    y2 = int(np.clip(np.max(points[:, 1]), 0, height - 1))
    return (x1, y1, x2, y2)


def normalize_polygon(polygon, width, height):
    points = np.array(polygon, dtype=np.float32)
    normalized = points.copy()
    normalized[:, 0] = np.clip(normalized[:, 0] / width, 0.0, 1.0)
    normalized[:, 1] = np.clip(normalized[:, 1] / height, 0.0, 1.0)
    return normalized.tolist()


def infer_zone_from_custom_model(model, video_path, fallback_zone_rect, max_frames, sample_every, class_name):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"rect": fallback_zone_rect, "polygon": None}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_idx = 0
    best_candidate = None

    model_names = model.names if isinstance(model.names, dict) else {idx: name for idx, name in enumerate(model.names)}
    target_class_ids = [idx for idx, name in model_names.items() if str(name).lower() == class_name.lower()]
    if not target_class_ids:
        return {"rect": fallback_zone_rect, "polygon": None}

    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_idx % sample_every != 0:
                continue

            results = model.predict(
                source=frame,
                classes=target_class_ids,
                verbose=False,
                conf=0.20,
                iou=0.50,
            )

            if not results or results[0].boxes is None:
                continue

            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy() if results[0].boxes.conf is not None else np.ones(len(boxes))
            classes = results[0].boxes.cls.int().cpu().tolist() if results[0].boxes.cls is not None else [target_class_ids[0]] * len(boxes)
            polygons = results[0].masks.xy if results[0].masks is not None else None

            for idx, (box, confidence, class_id) in enumerate(zip(boxes, confidences, classes)):
                if class_id not in target_class_ids:
                    continue
                x1, y1, x2, y2 = box
                area = max(1.0, (x2 - x1) * (y2 - y1))
                score = float(confidence * area)
                polygon = None
                if polygons is not None and idx < len(polygons):
                    polygon = np.array(polygons[idx], dtype=np.float32)
                candidate = {
                    "score": score,
                    "rect": (int(x1), int(y1), int(x2), int(y2)),
                    "polygon": polygon,
                }
                if best_candidate is None or score > best_candidate["score"]:
                    best_candidate = candidate
    finally:
        cap.release()

    if best_candidate is None:
        return {"rect": fallback_zone_rect, "polygon": None}
    return {"rect": best_candidate["rect"], "polygon": best_candidate["polygon"]}


def draw_track_overlay(frame, box, track_id, inside, track_events):
    x1, y1, x2, y2 = [int(v) for v in box]
    color = (0, 220, 120) if inside else (80, 80, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID {track_id}"
    if track_events:
        label = f"{label} | {', '.join(track_events)}"

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )

    foot = ((x1 + x2) // 2, y2)
    cv2.circle(frame, foot, 5, color, -1)


def draw_frame_summary(frame, timestamp_s, active_tracks, frame_events):
    summary_lines = [
        f"t={timestamp_s:.1f}s",
        f"active_tracks={active_tracks}",
    ]
    if frame_events:
        summary_lines.append(f"events={', '.join(frame_events[:4])}")

    for idx, line in enumerate(summary_lines):
        cv2.putText(
            frame,
            line,
            (16, 28 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def resolve_ffmpeg_executable():
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return None

    try:
        return get_ffmpeg_exe()
    except Exception:
        return None


def transcode_for_browser(raw_video_path: str, playback_video_path: str) -> str:
    ffmpeg_executable = resolve_ffmpeg_executable()
    if ffmpeg_executable is None:
        return raw_video_path

    command = [
        ffmpeg_executable,
        "-y",
        "-i",
        raw_video_path,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        playback_video_path,
    ]

    try:
        subprocess.run(command, check=True, capture_output=True)
    except Exception:
        return raw_video_path

    if Path(playback_video_path).exists():
        return playback_video_path
    return raw_video_path


def _run_analysis(
    video_path: str,
    domain_cfg,
    zone_rect_norm=(0.45, 0.20, 0.95, 0.95),
    zone_mode="manual",
    zone_proxy_class="refrigerator",
    zone_custom_model=None,
    zone_custom_class="shelf",
    zone_scale_x=1.0,
    zone_scale_y=1.0,
    zone_id="zone_a",
    max_frames=900,
    sample_every=2,
    model_name=YOLO_BASELINE_MODEL,
    annotated_video_path: str | None = None,
    auto_zone_frames=180,
):
    from ultralytics import YOLO
    from .events import ZoneEventEngine

    person_model = YOLO(model_name)
    zone_model = person_model
    if zone_mode == "custom_shelf":
        if not zone_custom_model:
            raise RuntimeError("Custom shelf model path is required for Custom shelf model mode.")
        if not Path(zone_custom_model).exists():
            raise RuntimeError(f"Custom shelf model not found: {zone_custom_model}")
        zone_model = YOLO(zone_custom_model)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fallback_zone_rect = normalized_rect_to_pixels(zone_rect_norm, width, height)
    zone_rect = fallback_zone_rect
    zone_polygon = None
    if zone_mode == "auto":
        zone_rect = infer_zone_rect(
            zone_model,
            video_path,
            fallback_zone_rect,
            max_frames=min(max_frames, auto_zone_frames),
            sample_every=sample_every,
        )
    elif zone_mode == "coco_proxy":
        zone_rect = infer_zone_rect_from_coco_class(
            zone_model,
            video_path,
            fallback_zone_rect,
            max_frames=min(max_frames, auto_zone_frames),
            sample_every=sample_every,
            class_name=zone_proxy_class,
        )
    elif zone_mode == "custom_shelf":
        custom_zone = infer_zone_from_custom_model(
            zone_model,
            video_path,
            fallback_zone_rect,
            max_frames=min(max_frames, auto_zone_frames),
            sample_every=sample_every,
            class_name=zone_custom_class,
        )
        zone_rect = custom_zone["rect"]
        zone_polygon = custom_zone["polygon"]

    zone_rect = scale_rect(zone_rect, width, height, zone_scale_x, zone_scale_y)
    if zone_polygon is not None:
        zone_polygon = scale_polygon(zone_polygon, width, height, zone_scale_x, zone_scale_y)
        zone_rect = polygon_to_rect(zone_polygon, width, height)

    writer = None
    raw_annotated_video_path = None
    if annotated_video_path:
        raw_annotated_video_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        output_fps = max(1.0, fps / max(sample_every, 1))
        writer = cv2.VideoWriter(raw_annotated_video_path, fourcc, output_fps, (width, height))

    engine = ZoneEventEngine(domain_cfg.dwell_seconds, domain_cfg.deep_dwell_seconds)

    events = []
    last_seen = {}
    frame_idx = 0

    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_idx % sample_every != 0:
                continue

            t = frame_idx / fps

            results = person_model.track(
                source=frame,
                persist=True,
                classes=[0],          # COCO person
                tracker="bytetrack.yaml",
                verbose=False,
                conf=0.25,
                iou=0.50,
            )

            tracked_objects = []
            frame_events = []

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    foot = ((x1 + x2) / 2.0, y2)
                    inside = point_in_polygon(foot, zone_polygon) if zone_polygon is not None else point_in_rect(foot, zone_rect)

                    last_seen[track_id] = t

                    emitted_events = []
                    for event in engine.update(t, track_id, zone_id, inside):
                        events.append(event.to_dict())
                        emitted_events.append(event.event_type)
                        frame_events.append(f"{event.event_type}:#{track_id}")

                    tracked_objects.append(
                        {
                            "box": box,
                            "track_id": track_id,
                            "inside": inside,
                            "events": emitted_events,
                        }
                    )

            stale = [tid for tid, last_t in last_seen.items() if t - last_t > 1.0]
            for tid in stale:
                for event in engine.update(t, tid, zone_id, False):
                    events.append(event.to_dict())
                    frame_events.append(f"{event.event_type}:#{tid}")
                del last_seen[tid]

            if writer is not None:
                annotated = frame.copy()
                draw_zone_overlay(annotated, zone_rect, zone_polygon=zone_polygon)
                for tracked in tracked_objects:
                    draw_track_overlay(
                        annotated,
                        tracked["box"],
                        tracked["track_id"],
                        tracked["inside"],
                        tracked["events"],
                    )
                draw_frame_summary(annotated, t, len(tracked_objects), frame_events)
                writer.write(annotated)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    playback_path = None
    if annotated_video_path and raw_annotated_video_path and Path(raw_annotated_video_path).exists():
        playback_path = transcode_for_browser(raw_annotated_video_path, annotated_video_path)

    return {
        "events": events,
        "annotated_video_path": playback_path if playback_path and Path(playback_path).exists() else None,
        "zone_rect_norm": pixels_rect_to_normalized(zone_rect, width, height),
        "zone_polygon_norm": normalize_polygon(zone_polygon, width, height) if zone_polygon is not None else None,
        "zone_mode": zone_mode,
        "zone_proxy_class": zone_proxy_class,
        "zone_custom_model": zone_custom_model,
        "zone_custom_class": zone_custom_class,
    }

def analyze_video(
    video_path: str,
    domain_cfg,
    zone_rect_norm=(0.45, 0.20, 0.95, 0.95),
    zone_mode="manual",
    zone_proxy_class="refrigerator",
    zone_custom_model=None,
    zone_custom_class="shelf",
    zone_scale_x=1.0,
    zone_scale_y=1.0,
    zone_id="zone_a",
    max_frames=900,
    sample_every=2,
    model_name=YOLO_BASELINE_MODEL,
):
    return _run_analysis(
        video_path,
        domain_cfg,
        zone_rect_norm=zone_rect_norm,
        zone_mode=zone_mode,
        zone_proxy_class=zone_proxy_class,
        zone_custom_model=zone_custom_model,
        zone_custom_class=zone_custom_class,
        zone_scale_x=zone_scale_x,
        zone_scale_y=zone_scale_y,
        zone_id=zone_id,
        max_frames=max_frames,
        sample_every=sample_every,
        model_name=model_name,
    )["events"]


def analyze_video_with_overlay(
    video_path: str,
    domain_cfg,
    zone_rect_norm=(0.45, 0.20, 0.95, 0.95),
    zone_mode="manual",
    zone_proxy_class="refrigerator",
    zone_custom_model=None,
    zone_custom_class="shelf",
    zone_scale_x=1.0,
    zone_scale_y=1.0,
    zone_id="zone_a",
    max_frames=900,
    sample_every=2,
    model_name=YOLO_BASELINE_MODEL,
    annotated_video_path: str | None = None,
    auto_zone_frames=180,
):
    return _run_analysis(
        video_path,
        domain_cfg,
        zone_rect_norm=zone_rect_norm,
        zone_mode=zone_mode,
        zone_proxy_class=zone_proxy_class,
        zone_custom_model=zone_custom_model,
        zone_custom_class=zone_custom_class,
        zone_scale_x=zone_scale_x,
        zone_scale_y=zone_scale_y,
        zone_id=zone_id,
        max_frames=max_frames,
        sample_every=sample_every,
        model_name=model_name,
        annotated_video_path=annotated_video_path,
        auto_zone_frames=auto_zone_frames,
    )
