import math
import sys
import time
import subprocess
import argparse
import os

import phases

# --- Constants ---
ASPECT_RATIO = 9 / 16

# A centered crop may hang off the source by this fraction of its size on
# one side. Past the cap the subject sits slightly off center, so a face in
# the corner does not become a postage stamp on a black field.
MAX_BLACK_FRACTION = 0.38
# Where the face sits in a tightened crop, measured from the top. Near the
# middle, with a little more room below for shoulders than above for ceiling.
FACE_Y_FRACTION = 0.47
# Detector jitter below this (scaled from 1080p) does not move the camera.
CAMERA_DEAD_ZONE_PX = 6.0
CAMERA_DEAD_ZONE_REF_HEIGHT = 1080.0
# Seconds the camera takes to travel one crop width. A speaker switch glides
# instead of snapping; a real scene cut still cuts.
CAMERA_CROSS_SEC = 0.7
# COCO class ids for interactive props (YOLOv8n). Used to pull a nearby
# screen/device into the crop with the talker — IRL product demos otherwise
# lock on the face and leave the subject of the joke off-frame.
COCO_INTERACTIVE_OBJECTS = {
    62: 'tv',
    63: 'laptop',
    67: 'cell phone',
}
# How far (as a fraction of frame width) an object may sit from the subject
# and still be composed into the same crop.
OBJECT_COMPOSE_MAX_GAP_FRAC = 0.45
# Keep the talker's face center at least this fraction of crop width away
# from either vertical edge after object-compose. Astra framing reviews on
# podcast/desk-cam shorts flagged cut-off faces when face+screen unions
# parked the webcam on the crop edge.
FACE_SAFE_MARGIN_FRAC = 0.24
# A face whose area mostly overlaps a YOLO tv/laptop/phone is treated as
# on-screen content (Reddit/browser thumbnails), not a live speaker.
SCREEN_FACE_OVERLAP_FRAC = 0.55
# Refuse face+screen compose when the object area dwarfs the face — desktop
# captures with a tiny webcam strip were getting pulled into the browser pane
# (Astra run-002: moses / H3 desktop clips).
OBJECT_COMPOSE_MAX_AREA_RATIO = 4.0
# Desktop PiP: faces whose centre sits in the bottom this fraction of the
# frame and whose box is small vs the canvas are treated as webcam-strip
# talkers (Astra run-003: moses / temptation still framed the browser).
WEBCAM_STRIP_BOTTOM_FRAC = 0.45
WEBCAM_STRIP_MAX_AREA_FRAC = 0.15
# YOLO often labels an entire desktop share as one laptop (≥ this fraction).
# Those boxes are skipped for screen-face demotion, so strip faces must win
# explicitly (Astra run-004 moses still framed the browser).
NEAR_FULL_FRAME_SCREEN_FRAC = 0.65
# Refuse TRACK on a lone screen/laptop that already covers most of the frame
# — that recreates letterboxed desktop with a tiny webcam at the bottom.
OBJECT_TRACK_MAX_AREA_FRAC = 0.45
# A face smaller than this fraction of the largest face in the same shot is
# a background extra (kids, couch, far wall), not a host. Faceless boxes
# below the cutoff are desks and torsos. Astra run-005 panned off the host
# onto both.
FOREGROUND_FACE_AREA_RATIO = 0.35

# Lazy-loaded models — initialized on first use so that importing the module
# or running --help doesn't trigger heavyweight model loading.
_model = None
_face_cascade = None

def get_yolo_model():
    global _model
    if _model is None:
        with phases.timed("people.load"):
            from ultralytics import YOLO
            _model = YOLO('yolov8n.pt')
    return _model

def get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        import cv2
        _face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    return _face_cascade

def _iou(box_a, box_b):
    """Intersection-over-union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _face_for_person(person_box, faces):
    """Best YuNet face for a YOLO person, or None.

    Prefers a face whose centre sits inside the body box, then the highest
    IoU. Haar-on-ROI used to cost ~400 ms/frame; YuNet is ~40 ms for the
    whole frame and is already warm for speaker focus.
    """
    if not faces:
        return None
    px1, py1, px2, py2 = person_box
    best, best_rank = None, None
    for face in faces:
        fx1, fy1, fx2, fy2 = face
        cx, cy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
        inside = 0.0 if (px1 <= cx <= px2 and py1 <= cy <= py2) else 1.0
        rank = (inside, -_iou(person_box, face))
        if best_rank is None or rank < best_rank:
            best, best_rank = face, rank
    if best is None:
        return None
    # Reject a face that barely overlaps the body (wrong person in a crowd).
    if _iou(person_box, best) < 0.02 and best_rank[0] != 0.0:
        return None
    return list(best)


def _detect_people_in_frame(frame):
    """Run YOLO + YuNet; return (people, interactive_object_boxes).

    People entries are `{person_box, face_box}`. Interactive objects are COCO
    tv / laptop / cell-phone boxes used later to frame the talker with the
    prop they are reacting to. Faces come from one YuNet pass on the frame
    (the same detector speaker focus uses), matched onto each person box.
    """
    import speaker
    model = get_yolo_model()
    with phases.timed("people.yolo"):
        results = model([frame], verbose=False)
    with phases.timed("people.faces"):
        faces = speaker.detect_faces(frame)
    detected = []
    objects = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
            if cls_id in COCO_INTERACTIVE_OBJECTS:
                objects.append([x1, y1, x2, y2])
                continue
            if cls_id != 0:
                continue
            person_box = [x1, y1, x2, y2]
            detected.append({
                'person_box': person_box,
                'face_box': _face_for_person(person_box, faces),
            })
    return detected, objects


def analyze_scene_content(video_path, scene_start_time, scene_end_time, samples=1):
    """
    Analyzes one or more frames inside a scene to detect people, faces, and
    interactive objects (tv / laptop / cell phone).

    Returns:
        (people, object_boxes) where people is a list of
        `{person_box, face_box, motion}` and object_boxes is a deduped list of
        `[x1, y1, x2, y2]` YOLO props.

    Args:
        samples: Number of evenly-spaced frames to sample from the scene.
                 1 (default) = only the middle frame (legacy behavior).
                 Higher values catch people who appear briefly or were missed
                 in the middle frame, at the cost of more YOLO inference.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return [], []

    start_frame = scene_start_time.get_frames()
    end_frame = scene_end_time.get_frames()
    span = max(1, end_frame - start_frame)

    samples = max(1, samples)
    if samples == 1:
        frame_numbers = [int(start_frame + span / 2)]
    else:
        # Evenly spaced inside the scene, avoiding the exact boundaries
        frame_numbers = [
            int(start_frame + span * (i + 1) / (samples + 1))
            for i in range(samples)
        ]

    # Run detection per sampled frame, keeping per-frame results so we can
    # track each person across samples and measure their motion.
    per_frame_detections = []
    object_boxes = []
    for fn in frame_numbers:
        # A seek decodes forward from the keyframe before the sample.
        with phases.timed("people.read"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ret, frame = cap.read()
        if not ret:
            continue
        people, objs = _detect_people_in_frame(frame)
        per_frame_detections.append(people)
        object_boxes.extend(objs)
    cap.release()

    if not per_frame_detections:
        return [], _stable_object_boxes(object_boxes)

    # Greedy IoU tracking: link detections across consecutive sampled frames
    # so we can build per-person trajectories.
    tracks = []  # each: person_box (latest), face_box, boxes[], centers[]
    for frame_dets in per_frame_detections:
        used = [False] * len(frame_dets)
        # Match existing tracks to detections in this frame
        for track in tracks:
            best_iou, best_idx = 0.0, -1
            for i, det in enumerate(frame_dets):
                if used[i]:
                    continue
                iou = _iou(track['person_box'], det['person_box'])
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou >= 0.3 and best_idx >= 0:
                det = frame_dets[best_idx]
                used[best_idx] = True
                track['person_box'] = det['person_box']
                track['boxes'].append(det['person_box'])
                cx = (det['person_box'][0] + det['person_box'][2]) / 2
                cy = (det['person_box'][1] + det['person_box'][3]) / 2
                track['centers'].append((cx, cy))
                if track['face_box'] is None and det['face_box'] is not None:
                    track['face_box'] = det['face_box']
        # Unmatched detections start new tracks
        for i, det in enumerate(frame_dets):
            if used[i]:
                continue
            cx = (det['person_box'][0] + det['person_box'][2]) / 2
            cy = (det['person_box'][1] + det['person_box'][3]) / 2
            tracks.append({
                'person_box': list(det['person_box']),
                'face_box': det['face_box'],
                'boxes': [list(det['person_box'])],
                'centers': [(cx, cy)],
            })

    # Compute motion score for each track. Normalized by the person's average
    # box width so a small fidgety subject and a tall pacing subject are
    # comparable. Score ~ "body widths travelled across the scene samples".
    for t in tracks:
        if len(t['centers']) < 2:
            t['motion'] = 0.0
        else:
            total = 0.0
            for i in range(1, len(t['centers'])):
                dx = t['centers'][i][0] - t['centers'][i - 1][0]
                dy = t['centers'][i][1] - t['centers'][i - 1][1]
                total += (dx * dx + dy * dy) ** 0.5
            widths = [max(1, b[2] - b[0]) for b in t['boxes']]
            avg_w = sum(widths) / len(widths)
            t['motion'] = total / avg_w

    # Strip tracking metadata down to the public shape; keep `motion`.
    people = [{
        'person_box': t['person_box'],
        'face_box': t['face_box'],
        'motion': t['motion'],
    } for t in tracks]
    return people, _stable_object_boxes(object_boxes)


def _stable_object_boxes(boxes, iou_thresh=0.3):
    """Deduplicate YOLO object boxes across scene samples via greedy IoU merge."""
    if not boxes:
        return []
    kept = []
    for box in boxes:
        merged = False
        for i, existing in enumerate(kept):
            if _iou(box, existing) >= iou_thresh:
                kept[i] = get_enclosing_box([existing, box])
                merged = True
                break
        if not merged:
            kept.append(list(box))
    return kept


def detect_scenes(video_path, downscale=0, frame_skip=0,
                  detector='content', threshold=27.0, min_scene_len=15):
    """Detect scene boundaries.

    Args:
        video_path: Path to the video file.
        downscale: Downscale factor for processing (0 = auto-detect based on
                   resolution).  Higher values are faster but may miss subtle cuts.
        frame_skip: Number of frames to skip between each processed frame.
                    0 = process every frame (default, most accurate).
        detector: 'content' (default, fixed threshold) or 'adaptive'
                  (better for camera motion / gradual lighting changes).
        threshold: Cut sensitivity. For 'content', PySceneDetect default is 27;
                   lower values (12–20) catch subtler cuts (talk shows, dialogue
                   with similar lighting). For 'adaptive', default is 3.0.
        min_scene_len: Minimum scene length in frames (default 15). Lower this
                   to catch very quick cuts (e.g. montages).
    """
    from scenedetect import VideoManager, SceneManager
    from scenedetect.detectors import ContentDetector
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()

    if detector == 'adaptive':
        try:
            from scenedetect.detectors import AdaptiveDetector
            scene_manager.add_detector(
                AdaptiveDetector(adaptive_threshold=threshold,
                                 min_scene_len=min_scene_len))
        except ImportError:
            print("  ⚠️  AdaptiveDetector unavailable in this PySceneDetect version, "
                  "falling back to ContentDetector.")
            scene_manager.add_detector(
                ContentDetector(threshold=threshold, min_scene_len=min_scene_len))
    else:
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=min_scene_len))

    if downscale > 0:
        video_manager.set_downscale_factor(downscale)
    else:
        video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager, show_progress=True,
                                frame_skip=frame_skip)
    # start_in_scene=True: a clip with no cuts is one scene spanning the whole
    # video. Without it PySceneDetect returns [] and the CLI used to copy the
    # input through un-cropped, so steady single-shot clips stayed horizontal.
    scene_list = scene_manager.get_scene_list(start_in_scene=True)
    fps = video_manager.get_framerate()
    video_manager.release()
    return scene_list, fps


def merge_short_scenes(scenes, min_sec):
    """Fold scenes shorter than `min_sec` into a neighbor.

    Each short scene extends the scene before it. A short scene at the start,
    which has nothing before it, extends forward through the following scenes
    until the span reaches `min_sec`. `min_sec <= 0` keeps the detector output.
    The pairs are the `(start, end)` timecodes PySceneDetect returns.
    """
    if not scenes or not min_sec or min_sec <= 0:
        return list(scenes)
    kept = []
    for start, end in scenes:
        duration = end.get_seconds() - start.get_seconds()
        if not kept:
            kept.append((start, end))
            continue
        previous_start, previous_end = kept[-1]
        previous_duration = previous_end.get_seconds() - previous_start.get_seconds()
        if duration < min_sec or previous_duration < min_sec:
            kept[-1] = (previous_start, end)
            continue
        kept.append((start, end))
    return kept


def get_enclosing_box(boxes):
    if not boxes:
        return None
    min_x = min(box[0] for box in boxes)
    min_y = min(box[1] for box in boxes)
    max_x = max(box[2] for box in boxes)
    max_y = max(box[3] for box in boxes)
    return [min_x, min_y, max_x, max_y]


def box_area(box):
    if not box:
        return 0.0
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def box_intersection_area(a, b):
    if not a or not b:
        return 0.0
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def face_mostly_inside_object(face_box, object_boxes,
                              overlap_frac=SCREEN_FACE_OVERLAP_FRAC):
    """True when most of `face_box` sits inside a tv/laptop/phone detection.

    Podcast screen-shares put faces on Reddit/browser thumbnails; those are
    not live speakers and should not win densest-track or speaker scoring.
    """
    face = box_area(face_box)
    if face <= 0 or not object_boxes:
        return False
    threshold = max(0.0, min(1.0, float(overlap_frac)))
    for obj in object_boxes:
        if box_intersection_area(face_box, obj) / face >= threshold:
            return True
    return False


def center_crop_box(frame_width, frame_height):
    """Full-height crop locked to the horizontal center of the source frame."""
    crop_width = int(round(frame_height * ASPECT_RATIO))
    if crop_width >= frame_width:
        return 'LETTERBOX', None
    x1 = max(0, (frame_width - crop_width) // 2)
    x2 = min(frame_width, x1 + crop_width)
    return 'TRACK', (x1, 0, x2, frame_height)


def screens_for_face_demotion(object_boxes, frame_width=None, frame_height=None):
    """Screen/laptop boxes usable to demote embedded faces.

    Near-full-frame detections are ignored: desktop captures often label the
    entire display (browser + webcam strip) as one laptop, which would mark
    every live webcam face as "on screen".
    """
    object_boxes = object_boxes or []
    if not object_boxes or not frame_width or not frame_height:
        return object_boxes
    frame_area = float(frame_width) * float(frame_height)
    if frame_area <= 0:
        return object_boxes
    return [
        ob for ob in object_boxes
        if _box_area(ob) < NEAR_FULL_FRAME_SCREEN_FRAC * frame_area
    ]


def has_near_full_frame_screen(object_boxes, frame_width=None, frame_height=None):
    """True when YOLO labeled nearly the whole canvas as a screen/laptop."""
    object_boxes = object_boxes or []
    if not object_boxes or not frame_width or not frame_height:
        return False
    frame_area = float(frame_width) * float(frame_height)
    if frame_area <= 0:
        return False
    return any(
        _box_area(ob) >= NEAR_FULL_FRAME_SCREEN_FRAC * frame_area
        for ob in object_boxes
    )


def person_looks_like_screen_face(obj, object_boxes):
    """True when this detection's face mostly sits on a tv/laptop/phone."""
    if not object_boxes:
        return False
    return face_mostly_inside_object(obj.get('face_box'), object_boxes)


def bottom_strip_target_box(frame_width, frame_height,
                            strip_frac=WEBCAM_STRIP_BOTTOM_FRAC):
    """Synthetic face box in the desktop PiP band when YOLO missed hosts.

    Face-zoom will punch this into a full-bleed 9:16 instead of letterboxing
    a near-full-frame browser share with empty black bars.
    """
    strip_h = float(strip_frac) * float(frame_height)
    y1 = float(frame_height) - strip_h
    face_h = min(strip_h * 0.55, float(frame_height) * 0.18)
    face_w = face_h * 0.75
    cx = float(frame_width) / 2.0
    cy = y1 + strip_h * 0.42
    return [
        cx - face_w / 2.0,
        cy - face_h / 2.0,
        cx + face_w / 2.0,
        cy + face_h / 2.0,
    ]


def webcam_strip_people(scene_analysis, frame_width=None, frame_height=None,
                        bottom_frac=WEBCAM_STRIP_BOTTOM_FRAC,
                        max_area_frac=WEBCAM_STRIP_MAX_AREA_FRAC):
    """People that look like a desktop picture-in-picture webcam strip.

    Small face/person boxes centered in the lower band of a wide desktop
    capture — typical host cams under a browser share. Used when every YOLO
    "person" otherwise sits on a Reddit/YouTube thumbnail.
    """
    if not scene_analysis or not frame_width or not frame_height:
        return []
    frame_area = float(frame_width) * float(frame_height)
    if frame_area <= 0:
        return []
    y_cut = (1.0 - float(bottom_frac)) * float(frame_height)
    max_area = float(max_area_frac) * frame_area
    out = []
    for obj in scene_analysis:
        box = obj.get('face_box') or obj.get('person_box')
        if not box:
            continue
        cy = (float(box[1]) + float(box[3])) / 2.0
        if cy < y_cut:
            continue
        if _box_area(box) > max_area:
            continue
        out.append(obj)
    return out


def prefer_live_people(scene_analysis, object_boxes=None,
                       frame_width=None, frame_height=None):
    """Drop screen-thumbnail people when any live studio person remains.

    Astra reviews of desk-cam + Reddit/browser shares showed YOLO treating
    faces inside the monitor as people and winning the crop. When both live
    and on-screen faces exist, ignore the screen faces for framing. If every
    detection is on a screen, keep them (screen-share-only shot) unless a
    bottom-of-frame webcam strip is also present — then prefer the strip.

    Near-full-frame laptop labels skip demotion (they'd mark the webcam as
    on-screen too). In that desktop-share case, strip faces still win over
    large mid-frame browser thumbnails (run-004 moses / temptation).

    A low box without a screen in frame is not a webcam strip — studio desks
    were replacing the hosts (run-005).
    """
    if not scene_analysis:
        return scene_analysis
    strip = webcam_strip_people(scene_analysis, frame_width, frame_height)
    demote = screens_for_face_demotion(
        object_boxes, frame_width, frame_height)
    if has_near_full_frame_screen(object_boxes, frame_width, frame_height):
        if strip:
            return strip
        return scene_analysis
    # No screen in the shot: a low box is a desk or a seated host, not a
    # webcam strip. Isolating it here dropped the people actually talking
    # (Astra run-005 desk holds).
    if not demote:
        return scene_analysis
    live = [obj for obj in scene_analysis
            if not person_looks_like_screen_face(obj, demote)]
    if live:
        return live
    return strip if strip else scene_analysis


def densest_track_target(scene_analysis, object_boxes=None,
                         frame_width=None, frame_height=None):
    """Person/face box to TRACK when a group is too wide for a 9:16 crop.

    Prefers the most-moving body, then the largest face, then the largest
    person box — a full-bleed fill crop beats black letterbox bars on Shorts.
    Faces that mostly sit inside a detected screen/laptop/phone are demoted
    so Reddit/browser thumbnails do not beat the live webcam.

    Always returns a face box when one exists — person boxes on desktop
    captures often cover the whole webcam chrome and pull the crop too wide.
    """
    if not scene_analysis:
        return None
    object_boxes = object_boxes or []
    demote_boxes = screens_for_face_demotion(
        object_boxes, frame_width, frame_height)
    scene_analysis = prefer_live_people(
        scene_analysis, object_boxes, frame_width, frame_height)
    scene_analysis = foreground_people(scene_analysis)

    def face_area(obj):
        fb = obj.get('face_box')
        if not fb:
            return 0
        return max(0, fb[2] - fb[0]) * max(0, fb[3] - fb[1])

    def person_area(obj):
        pb = obj['person_box']
        return max(0, pb[2] - pb[0]) * max(0, pb[3] - pb[1])

    strip_ids = {
        id(obj) for obj in webcam_strip_people(
            scene_analysis, frame_width, frame_height)
    }

    def rank(obj):
        fb = obj.get('face_box')
        on_screen = 1 if face_mostly_inside_object(fb, demote_boxes) else 0
        in_strip = 1 if id(obj) in strip_ids else 0
        # Prefer live faces (on_screen=0) over faces painted on a monitor.
        # Webcam-strip faces beat mid-frame thumbnail faces. Face area
        # outranks motion so a quiet webcam talker beats a large browser
        # panel that YOLO labeled as a person without a good face.
        return (
            -on_screen,
            in_strip,
            face_area(obj),
            obj.get('motion', 0.0),
            person_area(obj),
        )

    best = max(scene_analysis, key=rank)
    return best.get('face_box') or best['person_box']


def compose_keeps_face_safe(face_box, composed_box, frame_width, frame_height,
                            margin_frac=FACE_SAFE_MARGIN_FRAC):
    """True when the face center stays inset in the crop for `composed_box`."""
    if not face_box or not composed_box or not frame_width or not frame_height:
        return True
    crop = calculate_crop_box(composed_box, frame_width, frame_height)
    crop_w = max(1.0, float(crop[2] - crop[0]))
    margin = max(0.0, float(margin_frac)) * crop_w
    face_cx = (float(face_box[0]) + float(face_box[2])) / 2.0
    return (crop[0] + margin) <= face_cx <= (crop[2] - margin)


def _box_area(box):
    if not box or len(box) < 4:
        return 0.0
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def foreground_people(scene_analysis, min_ratio=FOREGROUND_FACE_AREA_RATIO):
    """Keep talker-scale faces. Drop tiny background faces and faceless blobs.

    When a real face is present, a much smaller face is someone in the back
    of the room, and a detection with no face is a desk or torso. Those were
    winning motion and densest-fill over the host (Astra run-005).
    """
    if not scene_analysis or len(scene_analysis) < 2:
        return scene_analysis
    areas = [_box_area(obj.get("face_box")) for obj in scene_analysis]
    largest = max(areas) if areas else 0.0
    if largest <= 0:
        return scene_analysis
    cutoff = largest * float(min_ratio)
    kept = [obj for obj, area in zip(scene_analysis, areas) if area >= cutoff]
    return kept or scene_analysis


def compose_target_with_objects(target_box, object_boxes, frame_width,
                                max_gap_frac=OBJECT_COMPOSE_MAX_GAP_FRAC,
                                frame_height=None,
                                margin_frac=FACE_SAFE_MARGIN_FRAC,
                                max_area_ratio=OBJECT_COMPOSE_MAX_AREA_RATIO):
    """Widen `target_box` to include a nearby interactive object when close.

    Returns the original box when nothing is near enough. The TRACK crop only
    uses the horizontal centre of this box, so composing face+screen pulls the
    frame toward the prop without forcing letterbox.

    When `frame_height` is known, refuse a compose that would park the face
    center outside the face-safe margin of the resulting 9:16 crop.

    Also refuse when the object area is many times larger than the face/subject
    — typical desktop + webcam strip layouts where composing with the browser
    pane swallows the talker.
    """
    if not target_box or not object_boxes or not frame_width:
        return target_box
    tx = (target_box[0] + target_box[2]) / 2.0
    ty = (target_box[1] + target_box[3]) / 2.0
    max_gap = max_gap_frac * float(frame_width)
    subject_area = _box_area(target_box)
    best = None
    best_dist = None
    for ob in object_boxes:
        # Never compose with an object that already contains this face —
        # that is the screen itself, not a nearby prop.
        if face_mostly_inside_object(target_box, [ob]):
            continue
        if subject_area > 0 and _box_area(ob) > subject_area * max_area_ratio:
            continue
        ox = (ob[0] + ob[2]) / 2.0
        oy = (ob[1] + ob[3]) / 2.0
        dist = ((ox - tx) ** 2 + (oy - ty) ** 2) ** 0.5
        if dist > max_gap:
            continue
        if best_dist is None or dist < best_dist:
            best, best_dist = ob, dist
    if best is None:
        return target_box
    composed = get_enclosing_box([target_box, best])
    if frame_height is not None and not compose_keeps_face_safe(
            target_box, composed, frame_width, frame_height, margin_frac):
        return target_box
    return composed


def decide_cropping_strategy(scene_analysis, frame_height, motion_threshold=0.5,
                             crop_mode='auto', frame_width=None,
                             group_framing='fill', object_boxes=None):
    """Pick a cropping strategy for a scene.

    Args:
        scene_analysis: list of detections from analyze_scene_content. Each
            entry may include a `motion` score (body-widths travelled across
            sampled frames).
        frame_height: source frame height, used to size the crop window.
        motion_threshold: minimum motion score for a single subject to "win"
            the scene over the group bounding box. Lower = more aggressive
            tracking of the most active person. 0 = always track the most
            active person; very high = legacy group-only behavior.
        crop_mode: 'auto' (default smart choice), 'subject' (always track a
            person when present), 'wide' (always letterbox), or 'center'
            (fixed center crop; requires frame_width).
        frame_width: source frame width; required when crop_mode is 'center'.
        group_framing: when a multi-person group is too wide for 9:16, 'fill'
            (default) tracks the densest subject full-bleed; 'letterbox' keeps
            the legacy full-frame bars. Also used when nobody is detected but
            an interactive object (screen/laptop/phone) is present.
        object_boxes: optional interactive-object boxes from scene analysis.
    """
    if crop_mode == 'wide':
        return 'LETTERBOX', None
    if crop_mode == 'center':
        if frame_width is None:
            raise ValueError('frame_width is required when crop_mode is center')
        return center_crop_box(frame_width, frame_height)

    effective_threshold = 0.0 if crop_mode == 'subject' else motion_threshold
    object_boxes = object_boxes or []
    scene_analysis = prefer_live_people(
        scene_analysis, object_boxes, frame_width, frame_height)
    scene_analysis = foreground_people(scene_analysis)

    num_people = len(scene_analysis)
    if num_people == 0:
        # Prefer a full-bleed crop on a detected screen/device over black bars.
        # Pick the largest prop (usually the in-shot display); enclosing every
        # distant phone/TV would recreate the too-wide letterbox problem.
        # Skip near-full-frame "desktop" boxes — tracking them leaves the
        # host webcam as a tiny strip (Astra run-003 moses / temptation).
        # When the share is near-full-frame and YOLO missed the PiP hosts,
        # TRACK a synthetic bottom-strip face so face-zoom fills 9:16 instead
        # of letterboxing black bars (Astra run-006 grieving-wife).
        if (group_framing == 'fill' and frame_width and frame_height
                and has_near_full_frame_screen(
                    object_boxes, frame_width, frame_height)):
            return 'TRACK', bottom_strip_target_box(frame_width, frame_height)
        if group_framing == 'fill' and object_boxes and frame_width:
            frame_area = float(frame_width) * float(frame_height or 1)
            candidates = [
                b for b in object_boxes
                if frame_area <= 0
                or _box_area(b) <= OBJECT_TRACK_MAX_AREA_FRAC * frame_area
            ]
            if candidates:
                best = max(candidates, key=_box_area)
                return 'TRACK', best
        return 'LETTERBOX', None
    if num_people == 1:
        target_box = scene_analysis[0]['face_box'] or scene_analysis[0]['person_box']
        return 'TRACK', compose_target_with_objects(
            target_box, object_boxes, frame_width, frame_height=frame_height)

    # Multiple people: if one is clearly more active than the others, focus
    # on them rather than averaging the whole group.
    motions = [obj.get('motion', 0.0) for obj in scene_analysis]
    max_motion = max(motions)
    if max_motion >= effective_threshold:
        idx = motions.index(max_motion)
        target = scene_analysis[idx]
        target_box = target['face_box'] or target['person_box']
        return 'TRACK', compose_target_with_objects(
            target_box, object_boxes, frame_width, frame_height=frame_height)

    # Otherwise, fall back to enclosing the group — or, when that is too wide
    # for 9:16, fill-crop the densest subject instead of letterboxing.
    person_boxes = [obj['person_box'] for obj in scene_analysis]
    group_box = get_enclosing_box(person_boxes)
    group_width = group_box[2] - group_box[0]
    max_width_for_crop = frame_height * ASPECT_RATIO
    if group_width < max_width_for_crop:
        return 'TRACK', compose_target_with_objects(
            group_box, object_boxes, frame_width, frame_height=frame_height)
    if group_framing == 'fill':
        return 'TRACK', compose_target_with_objects(
            densest_track_target(
                scene_analysis, object_boxes, frame_width, frame_height),
            object_boxes, frame_width, frame_height=frame_height)
    return 'LETTERBOX', None


def plan_object_compose(scenes_analysis, frame_width, frame_height=None):
    """Re-compose TRACK targets with interactive objects after speaker focus.

    Speaker focus may replace `target_box` with a face; this pass pulls a
    nearby screen/laptop/phone back into the frame. When a face-zoom region
    was already planned, clear it — a tight face crop would drop the prop.
    Refuse compose when it would clip the talker's face past the safe margin.
    """
    count = 0
    for scene in scenes_analysis:
        if scene.get('strategy') != 'TRACK':
            continue
        objects = scene.get('object_boxes') or []
        if not objects:
            continue
        before = scene.get('target_box')
        height = frame_height
        if height is None:
            # Prefer an explicit height; fall back to a full-height TRACK box.
            tb = before or []
            if len(tb) == 4 and tb[3] > tb[1]:
                height = int(tb[3] - tb[1]) if tb[1] == 0 else None
        after = compose_target_with_objects(
            before, objects, frame_width, frame_height=height)
        if after is not None and after != before:
            scene['target_box'] = after
            scene.pop('zoom_region', None)
            scene['object_composed'] = True
            count += 1
    return count

def place_axis(center, crop_size, frame_size, max_black_fraction=MAX_BLACK_FRACTION):
    """Origin of a window of `crop_size` centered on `center`.

    When the centered window fits, it stays inside the source (full bleed).
    When it does not, it may extend past the frame so the subject stays
    centered, but only by `max_black_fraction` of the window on that side.
    A window that already fills the axis stays at 0: shifting it would
    letterbox the whole axis.
    """
    crop_size = float(crop_size)
    frame_size = float(frame_size)
    if crop_size >= frame_size - 0.5:
        return 0.0
    ideal = float(center) - crop_size / 2.0
    inside_hi = frame_size - crop_size
    if 0.0 <= ideal <= inside_hi:
        return ideal
    max_black = max(0.0, max_black_fraction) * crop_size
    lo = -max_black
    hi = inside_hi + max_black
    if ideal < lo:
        return lo
    if ideal > hi:
        return hi
    return ideal


def region_for_point(cx, cy, crop_w, crop_h, frame_width, frame_height,
                     face_y_fraction=FACE_Y_FRACTION,
                     max_black_fraction=MAX_BLACK_FRACTION):
    """(x, y, w, h) window on a subject point, allowed to overhang the source.

    Horizontally the window is centered on `cx`. Vertically a short window
    puts `cy` at `face_y_fraction` of its height; a full-height window cannot
    move the subject up or down and stays glued to y=0.
    """
    x = int(round(place_axis(cx, crop_w, frame_width, max_black_fraction)))
    if crop_h >= frame_height - 0.5:
        y = 0
    else:
        desired_cy = cy + (0.5 - face_y_fraction) * crop_h
        y = int(round(place_axis(desired_cy, crop_h, frame_height, max_black_fraction)))
    return x, y, int(crop_w), int(crop_h)


def camera_dead_zone(frame_height):
    """Pixels of subject motion ignored as detector noise, scaled to 1080p."""
    return max(1.0, CAMERA_DEAD_ZONE_PX * float(frame_height) / CAMERA_DEAD_ZONE_REF_HEIGHT)


def camera_max_step(crop_width, fps):
    """Max camera travel per frame: one crop width in CAMERA_CROSS_SEC."""
    if fps <= 0:
        return float(crop_width)
    return max(0.5, float(crop_width) / (CAMERA_CROSS_SEC * float(fps)))


def chase(current, target, dead, max_step):
    """Move `current` toward `target`, ignoring shifts inside the dead zone."""
    delta = target - current
    if abs(delta) <= dead:
        return current
    step = min(abs(delta), max_step)
    return current + math.copysign(step, delta)


def calculate_crop_box(target_box, frame_width, frame_height):
    target_center_x = (target_box[0] + target_box[2]) / 2
    crop_height = frame_height
    crop_width = int(crop_height * ASPECT_RATIO)
    return calculate_crop_box_for_center(
        target_center_x, frame_width, frame_height, crop_width)


def calculate_crop_box_for_center(target_center_x, frame_width, frame_height,
                                  crop_width=None):
    """Return a full-height crop centered on x.

    The window may start below 0 or end past the frame when that is required
    to keep the subject centered, up to MAX_BLACK_FRACTION of the crop.
    """
    crop_height = frame_height
    if crop_width is None:
        crop_width = int(crop_height * ASPECT_RATIO)
    crop_width = min(frame_width, int(crop_width))
    x1 = int(round(place_axis(target_center_x, crop_width, frame_width)))
    return x1, 0, x1 + crop_width, crop_height


def smoothstep(progress):
    """Cubic easing with zero velocity at both ends."""
    progress = min(1.0, max(0.0, float(progress)))
    return progress * progress * (3.0 - 2.0 * progress)


def interpolate_pan_x(start_x, end_x, frame_offset, duration_frames,
                      min_x=None, max_x=None):
    """Interpolate a crop's left edge over a fixed number of frames."""
    if duration_frames <= 1:
        x = int(round(end_x))
    else:
        progress = frame_offset / (duration_frames - 1)
        eased = smoothstep(progress)
        x = int(round(start_x + (end_x - start_x) * eased))
    if min_x is not None:
        x = max(min_x, x)
    if max_x is not None:
        x = min(max_x, x)
    return x


def frame_difference_score(frame_before, frame_after):
    """Return a 0..1 visual discontinuity score for adjacent source frames.

    Frames are reduced before comparison so encoding noise does not turn a
    visually continuous boundary into a hard cut. A mean absolute difference
    remains sensitive to actual camera cuts while keeping small subject motion
    below the default threshold.
    """
    import cv2
    if frame_before is None or frame_after is None:
        return 1.0
    before = cv2.resize(frame_before, (64, 36), interpolation=cv2.INTER_AREA)
    after = cv2.resize(frame_after, (64, 36), interpolation=cv2.INTER_AREA)
    before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    return float(cv2.absdiff(before, after).mean() / 255.0)


def face_zoom_region(face_box, frame_width, frame_height, face_fraction=0.18,
                     max_upscale=2.0, min_gain=0.9, face_y_fraction=FACE_Y_FRACTION):
    """Tighter (x, y, w, h) source region that makes a small face readable.

    Sizes the crop so the face is `face_fraction` of the output height,
    but never upscales the source by more than `max_upscale` (quality) and
    never bothers when the crop would still be >= min_gain of the frame
    height. The face centre sits at `face_y_fraction` of the crop (near the
    vertical middle, leaving room for shoulders). The window may overhang
    the source, with the same black cap as a full-height crop, so a face
    near the edge stays centered. Returns None when no zoom is warranted.
    """
    if face_box is None or face_fraction <= 0:
        return None
    face_h = face_box[3] - face_box[1]
    if face_h <= 0:
        return None
    crop_h = face_h / face_fraction
    crop_h = max(frame_height / max(1.0, max_upscale), crop_h)
    crop_h = min(frame_height, crop_h)
    if crop_h >= min_gain * frame_height:
        return None
    crop_w = crop_h * ASPECT_RATIO
    if crop_w > frame_width:
        crop_w = frame_width
        crop_h = crop_w / ASPECT_RATIO
    crop_h = int(round(crop_h))
    crop_w = int(round(crop_w))
    cx = (face_box[0] + face_box[2]) / 2.0
    cy = (face_box[1] + face_box[3]) / 2.0
    return region_for_point(cx, cy, crop_w, crop_h, frame_width, frame_height,
                            face_y_fraction=face_y_fraction)


def plan_face_zoom(scenes_analysis, frame_width, frame_height,
                   face_fraction=0.18, max_upscale=2.0):
    """Attach `zoom_region` to TRACK scenes whose `focus_face` is small.

    `focus_face` is set by the speaker-focus pass (a tracked face box); scenes
    framed from a YOLO body box have no face to size against and keep the
    full-height crop. Returns the number of scenes that got a zoom.
    """
    count = 0
    for scene in scenes_analysis:
        scene['zoom_region'] = None
        if scene.get('strategy') != 'TRACK' or scene.get('target_box') is None:
            continue
        region = face_zoom_region(scene.get('focus_face'), frame_width,
                                  frame_height, face_fraction, max_upscale)
        if region is not None:
            scene['zoom_region'] = region
            count += 1
    return count


def scene_steady_region(scene_data, frame_width, frame_height):
    """Source region (x, y, w, h) a scene settles on once its transition is over.

    Every output frame is a source region scaled to the output width and
    letterboxed if it is wider than the output aspect. TRACK scenes settle
    on a full-height crop with the output aspect ratio around the subject —
    or on a tighter `zoom_region` when the subject's face is small (see
    plan_face_zoom); LETTERBOX scenes settle on the whole frame. Expressing
    all of them as regions is what lets a zoom between them be a continuous
    interpolation instead of a layout swap.
    """
    if scene_data.get('strategy') == 'TRACK' and \
            scene_data.get('target_box') is not None:
        zoom = scene_data.get('zoom_region')
        if zoom is not None:
            return tuple(int(v) for v in zoom)
        box = calculate_crop_box(
            scene_data['target_box'], frame_width, frame_height)
        return box[0], 0, box[2] - box[0], frame_height
    return 0, 0, frame_width, frame_height


def interpolate_region(start, end, frame_offset, duration_frames, frame_width,
                       frame_height=None):
    """Ease a region from start to end.

    Regions are (x, y, w, h); (x, w) pairs are accepted for full-height
    regions and returned in the same shape. Size and centre are eased
    together with smoothstep, so a zoom converges on the subject while it
    tightens and a pan (equal sizes) reduces to the lateral interpolation
    used since v1.5. Origins are not clamped: a crop that overhangs the
    source must be allowed to glide through that overhang, or the camera
    hitches at the edge.
    """
    if duration_frames <= 1:
        eased = 1.0
    else:
        eased = smoothstep(frame_offset / (duration_frames - 1))
    pair = len(start) == 2
    if pair:
        start = (start[0], 0, start[1], frame_height or 0)
        end = (end[0], 0, end[1], frame_height or 0)
    width = int(round(start[2] + (end[2] - start[2]) * eased))
    width = max(2, min(frame_width, width))
    start_cx = start[0] + start[2] / 2.0
    end_cx = end[0] + end[2] / 2.0
    x = int(round(start_cx + (end_cx - start_cx) * eased - width / 2.0))
    if pair:
        return x, width
    height = int(round(start[3] + (end[3] - start[3]) * eased))
    if frame_height is not None:
        height = max(2, min(frame_height, height))
    start_cy = start[1] + start[3] / 2.0
    end_cy = end[1] + end[3] / 2.0
    y = int(round(start_cy + (end_cy - start_cy) * eased - height / 2.0))
    return x, y, width, height


def _transition_frames(duration, fps):
    if duration is None or duration <= 0 or fps <= 0:
        return 0
    return max(2, int(round(duration * fps)))


def _crop_size(scene, frame_width, frame_height):
    """(w, h) the scene settles on: face zoom when present, else full height."""
    zoom = scene.get('zoom_region')
    if zoom is not None:
        return int(zoom[2]), int(zoom[3])
    crop_h = frame_height
    crop_w = min(frame_width, int(crop_h * ASPECT_RATIO))
    return crop_w, crop_h


def _box_at(boxes, frame):
    """Box at `frame`, or the nearest stored box if this frame was not filled."""
    if not boxes:
        return None
    box = boxes.get(frame)
    if box is not None:
        return box
    earlier = later = None
    for n in boxes:
        if n <= frame and (earlier is None or n > earlier):
            earlier = n
        elif n >= frame and (later is None or n < later):
            later = n
    if earlier is not None:
        return boxes[earlier]
    return boxes[later] if later is not None else None


def plan_follow_camera(scenes_analysis, frame_width, frame_height, fps,
                       face_y_fraction=FACE_Y_FRACTION):
    """Write per-frame crop regions that chase the active face.

    Speaker turns still decide who is framed (`face_boxes` on the scene).
    Where the window sits comes from that track's box on each frame:

      * While the active speaker is talking, the target is their face center.
        `speaking_frames is None` means the shot has no silence signal
        (a single person) and the face is followed the whole time.
      * During silence the last target is held, so the frame does not wander
        with a listener's fidgeting.
      * A dead zone ignores detector jitter. A max speed makes a speaker
        switch glide across the frame in about CAMERA_CROSS_SEC per crop
        width instead of snapping.
      * A real scene cut snaps. Speaker-turn boundaries do not: the camera
        is already moving, so plan_pan_transitions does not also pan them.
        Entering a followed shot from a group/letterbox segment snaps too;
        the layout zoom is what carries the picture onto the subject.

    Scenes without `face_boxes` keep their locked target box.
    """
    cam_x = cam_y = None
    hold_x = hold_y = None
    for i, scene in enumerate(scenes_analysis):
        boxes = scene.get('face_boxes')
        hard = i == 0 or scene.get('boundary_source') != 'speaker-turn'
        prev_followed = i > 0 and bool(scenes_analysis[i - 1].get('face_boxes'))
        if not boxes:
            if hard:
                cam_x = cam_y = None
                hold_x = hold_y = None
            scene.pop('follow_regions', None)
            continue

        crop_w, crop_h = _crop_size(scene, frame_width, frame_height)
        dead = camera_dead_zone(frame_height)
        max_step = camera_max_step(crop_w, fps)
        speaking = scene.get('speaking_frames')
        speaking_set = None if speaking is None else set(speaking)
        snap = hard or not prev_followed or cam_x is None
        follow = {}
        for n in range(scene['start_frame'], scene['end_frame']):
            box = _box_at(boxes, n)
            if box is not None:
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0
                active = speaking_set is None or n in speaking_set
                if active or hold_x is None:
                    hold_x, hold_y = cx, cy
            if hold_x is None:
                continue
            if snap:
                cam_x, cam_y = hold_x, hold_y
                snap = False
            else:
                cam_x = chase(cam_x, hold_x, dead, max_step)
                cam_y = chase(cam_y, hold_y, dead, max_step)
            follow[n] = region_for_point(
                cam_x, cam_y, crop_w, crop_h, frame_width, frame_height,
                face_y_fraction=face_y_fraction)
        scene['follow_regions'] = follow
    return scenes_analysis


def scene_region_at(scene_data, frame_number, frame_width, frame_height):
    """Region the camera (or the locked crop) is on at one frame."""
    follow = scene_data.get('follow_regions') or {}
    if frame_number in follow:
        return follow[frame_number]
    if follow:
        nearest = min(follow, key=lambda n: (abs(n - frame_number), n))
        return follow[nearest]
    return scene_steady_region(scene_data, frame_width, frame_height)


def plan_pan_transitions(video_path, scenes_analysis, frame_width, frame_height,
                         fps, pan_duration=0.4, hard_cut_threshold=0.18,
                         jitter_ratio=0.08, zoom_duration=None):
    """Annotate scenes with eased transition metadata.

    Each scene after the first gets `boundary_kind` and, when eased, a
    `transition` dict {kind, from_x, from_w, to_x, to_w, duration_frames}
    describing how the source region moves from the previous scene's region
    to this scene's over the first frames of the scene:

      pan        TRACK->TRACK crop jump larger than jitter_ratio, eased over
                 pan_duration. Skipped when both sides carry a face path:
                 the follow camera is already gliding.
      follow     TRACK->TRACK where both sides have a face path. No boundary
                 pan; plan_follow_camera owns the motion, including across
                 speaker turns. A real cut snaps inside the camera.
      hold       TRACK->TRACK jump below jitter_ratio: no movement.
      zoom-in    LETTERBOX->TRACK: the whole frame tightens onto the subject
                 over zoom_duration.
      zoom-out   TRACK->LETTERBOX: the crop widens back to the whole frame.
      layout-switch  LETTERBOX<->TRACK with zoom_duration 0: instant swap.
      cut        anything else (e.g. LETTERBOX->LETTERBOX).

    zoom_duration defaults to pan_duration. video_path and hard_cut_threshold
    are accepted for call-site compatibility but no longer gate anything;
    v1.5.0's pixel-difference gate misfired on production H.264.
    """
    if zoom_duration is None:
        zoom_duration = pan_duration
    crop_width = min(frame_width, int(frame_height * ASPECT_RATIO))
    pan_frames = _transition_frames(pan_duration, fps)
    zoom_frames = _transition_frames(zoom_duration, fps)
    min_pan_distance = crop_width * jitter_ratio

    for i, scene in enumerate(scenes_analysis):
        scene['boundary_kind'] = 'start' if i == 0 else 'cut'
        scene['boundary_score'] = None
        scene['transition'] = None
        if i == 0:
            continue

        previous = scenes_analysis[i - 1]
        prev_strategy = previous.get('strategy')
        cur_strategy = scene.get('strategy')
        available_frames = max(1, scene['end_frame'] - scene['start_frame'])

        if prev_strategy == cur_strategy == 'TRACK' \
                and previous.get('face_boxes') and scene.get('face_boxes'):
            # The camera owns this boundary. A speaker turn glides; a real
            # cut stays a cut and the camera snaps instead of panning.
            if scene.get('boundary_source') == 'speaker-turn':
                scene['boundary_kind'] = 'follow'
            continue

        from_region = scene_region_at(
            previous, max(previous['start_frame'], previous['end_frame'] - 1),
            frame_width, frame_height)

        if prev_strategy != cur_strategy:
            kind = 'zoom-in' if cur_strategy == 'TRACK' else 'zoom-out'
            if zoom_frames <= 0:
                scene['boundary_kind'] = 'layout-switch'
                continue
            duration = min(zoom_frames, available_frames)
        else:
            if cur_strategy != 'TRACK' or pan_frames <= 0:
                continue
            if previous.get('target_box') is None or \
                    scene.get('target_box') is None:
                continue
            to_region = scene_region_at(
                scene, scene['start_frame'], frame_width, frame_height)
            same_size = abs(to_region[2] - from_region[2]) < min_pan_distance
            if same_size and abs(to_region[0] - from_region[0]) < min_pan_distance \
                    and abs(to_region[1] - from_region[1]) < min_pan_distance:
                scene['boundary_kind'] = 'hold'
                continue
            kind = 'pan'
            duration = min(pan_frames, available_frames)

        to_region = scene_region_at(
            scene, scene['start_frame'] + duration - 1,
            frame_width, frame_height)
        scene['boundary_kind'] = kind
        scene['transition'] = {
            'kind': kind,
            'from_x': from_region[0],
            'from_y': from_region[1],
            'from_w': from_region[2],
            'from_h': from_region[3],
            'to_x': to_region[0],
            'to_y': to_region[1],
            'to_w': to_region[2],
            'to_h': to_region[3],
            'duration_frames': duration,
        }

    return scenes_analysis


def summarize_pan_plan(scenes_analysis):
    """Count boundary kinds so a render can prove transitions were planned."""
    summary = {
        'scenes': len(scenes_analysis),
        'track_to_track': 0,
        'layout_boundaries': 0,
        'pan': 0,
        'zoom': 0,
        'hold': 0,
        'layout_switch': 0,
        'speaker_turns': 0,
        'face_zoom': sum(1 for s in scenes_analysis if s.get('zoom_region')),
        'follow': 0,
    }
    for i in range(1, len(scenes_analysis)):
        previous, current = scenes_analysis[i - 1], scenes_analysis[i]
        if previous.get('strategy') == 'TRACK' and current.get('strategy') == 'TRACK':
            summary['track_to_track'] += 1
        elif previous.get('strategy') != current.get('strategy'):
            summary['layout_boundaries'] += 1
        if current.get('boundary_source') == 'speaker-turn':
            summary['speaker_turns'] += 1
        kind = current.get('boundary_kind')
        if kind == 'pan':
            summary['pan'] += 1
        elif kind in ('zoom-in', 'zoom-out'):
            summary['zoom'] += 1
        elif kind == 'hold':
            summary['hold'] += 1
        elif kind == 'layout-switch':
            summary['layout_switch'] += 1
        elif kind == 'follow':
            summary['follow'] += 1
    return summary


def compute_output_size(frame_height):
    """Even-dimension output size for the configured aspect ratio."""
    output_height = frame_height + (frame_height % 2)
    output_width = int(output_height * ASPECT_RATIO)
    output_width += output_width % 2
    return output_width, output_height


def scene_index_for_frame(scenes_analysis, frame_number, current_index=0):
    """Advance a sequential scene cursor so it covers frame_number."""
    while current_index < len(scenes_analysis) - 1 and \
            frame_number >= scenes_analysis[current_index + 1]['start_frame']:
        current_index += 1
    return current_index


def resolve_frame_region(scene_data, frame_number, frame_width, frame_height):
    """Return the source region (x, y, w, h) to show for one frame.

    Single source of truth for per-frame framing. The production encode
    loop, the unit tests, and scripts/pan_lab.py all call this so a
    transition that works in the lab is the transition that ships.

    A layout zoom still owns its frames. Otherwise a follow-camera scene
    uses the damped per-frame crop, which may start below 0 or end past
    the source. Locked TRACK/LETTERBOX scenes fall back to the steady crop.
    """
    transition = scene_data.get('transition')
    if transition:
        offset = frame_number - scene_data['start_frame']
        if 0 <= offset < transition['duration_frames']:
            return interpolate_region(
                (transition['from_x'], transition.get('from_y', 0),
                 transition['from_w'], transition.get('from_h', frame_height)),
                (transition['to_x'], transition.get('to_y', 0),
                 transition['to_w'], transition.get('to_h', frame_height)),
                offset,
                transition['duration_frames'],
                frame_width,
                frame_height,
            )
    follow = scene_data.get('follow_regions')
    if follow and frame_number in follow:
        return follow[frame_number]
    return scene_steady_region(scene_data, frame_width, frame_height)


def is_full_frame_region(region, frame_width, frame_height):
    return region[2] >= frame_width and region[3] >= frame_height


def resolve_frame_crop(scene_data, frame_number, frame_width, frame_height):
    """Compatibility view of resolve_frame_region as (label, crop_box).

    label is 'LETTERBOX' with crop_box None when the region is the whole
    frame, otherwise 'TRACK' with a crop box (x1, y1, x2, y2). Mid-zoom
    frames report 'TRACK' with a box wider than the output aspect ratio.
    """
    region = resolve_frame_region(
        scene_data, frame_number, frame_width, frame_height)
    if is_full_frame_region(region, frame_width, frame_height):
        return 'LETTERBOX', None
    x, y, width, height = region
    return 'TRACK', (x, y, x + width, y + height)


def render_region(frame, x, width, frame_width, frame_height,
                  output_width, output_height, y=0, height=None):
    """Scale a source region to the output, letterboxing if needed.

    A region with the output aspect ratio fills the frame (TRACK, and the
    tighter face zoom, which is upscaled with bicubic filtering). A wider
    region is scaled to the output width and centred between black bars
    (LETTERBOX, and every intermediate frame of a zoom).

    The crop may start below 0 or end past the source so a face at the edge
    can stay centered. Only the intersection with the source is copied;
    the overhang stays black and is scaled with the rest of the crop.
    """
    import cv2
    import numpy as np
    if height is None:
        height = frame_height if y <= 0 else frame_height - y
    crop_w = max(1, int(width))
    crop_h = max(1, int(height))
    x = int(x)
    y = int(y)
    src_h, src_w = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(src_w, x + crop_w)
    y2 = min(src_h, y + crop_h)
    if x1 >= x2 or y1 >= y2:
        region = np.zeros((crop_h, crop_w, 3), dtype=frame.dtype)
    elif x1 == x and y1 == y and (x2 - x1) == crop_w and (y2 - y1) == crop_h:
        region = frame[y1:y2, x1:x2]
    else:
        region = np.zeros((crop_h, crop_w, 3), dtype=frame.dtype)
        region[y1 - y:y2 - y, x1 - x:x2 - x] = frame[y1:y2, x1:x2]
    scale_factor = output_width / crop_w
    scaled_height = int(crop_h * scale_factor)
    interpolation = cv2.INTER_CUBIC if scale_factor > 1.0 else cv2.INTER_AREA
    if scaled_height >= output_height - 1:
        return cv2.resize(region, (output_width, output_height),
                          interpolation=interpolation)
    scaled = cv2.resize(region, (output_width, scaled_height),
                        interpolation=interpolation)
    output = np.zeros((output_height, output_width, 3), dtype=np.uint8)
    y_offset = (output_height - scaled_height) // 2
    output[y_offset:y_offset + scaled_height, :] = scaled
    return output


def render_output_frame(frame, scene_data, frame_number, frame_width,
                        frame_height, output_width, output_height):
    """Render one source frame according to the scene plan."""
    x, y, width, height = resolve_frame_region(
        scene_data, frame_number, frame_width, frame_height)
    return render_region(frame, x, width, frame_width, frame_height,
                         output_width, output_height, y=y, height=height)


def plan_frame_regions(scenes_analysis, total_frames, frame_width, frame_height):
    """Per-frame (x, y, w, h) source region for the whole plan."""
    regions = []
    index = 0
    for frame_number in range(total_frames):
        index = scene_index_for_frame(scenes_analysis, frame_number, index)
        regions.append(resolve_frame_region(
            scenes_analysis[index], frame_number, frame_width, frame_height))
    return regions


def source_pad(regions, src_w, src_h):
    """Black margin that makes every crop origin non-negative.

    Follow-camera crops may start below 0 or run past the source. FFmpeg's
    crop filter cannot express that, so the source is padded first and the
    crop coordinates are shifted into the padded frame.
    """
    if not regions:
        return 0, 0, int(src_w), int(src_h)
    pad_x = max(0, max(-int(x) for x, _, _, _ in regions))
    pad_y = max(0, max(-int(y) for _, y, _, _ in regions))
    right = max(
        0,
        max(int(x) + max(1, int(w)) - int(src_w) for x, _, w, _ in regions),
    )
    bottom = max(
        0,
        max(int(y) + max(1, int(h)) - int(src_h) for _, y, _, h in regions),
    )
    return pad_x, pad_y, int(src_w) + pad_x + right, int(src_h) + pad_y + bottom


def crop_sendcmd(regions, fps, pad_x, pad_y):
    """One crop update per frame, timed at frame_index / fps."""
    step = 1.0 / fps if fps else 0.0
    lines = []
    for index, (x, y, width, height) in enumerate(regions):
        lines.append(
            f"{index * step:.6f} crop x {int(x) + pad_x}, "
            f"crop y {int(y) + pad_y}, "
            f"crop w {max(1, int(width))}, "
            f"crop h {max(1, int(height))};"
        )
    return "\n".join(lines) + "\n"


# One ffmpeg branch per crop size. A per-frame zoom past this opens enough
# branches to exhaust the worker (a clip with 93 sizes was killed for memory).
MAX_CROP_RUNS = 16


def same_size_runs(regions):
    """Consecutive frames whose crop width and height stay constant.

    FFmpeg keeps a crop filter's output size for the whole stream. A zoom
    changes that size, so each stretch of one size is its own segment.
    Pans inside a segment only move x and y.
    """
    runs = []
    for index, region in enumerate(regions):
        size = (max(1, int(region[2])), max(1, int(region[3])))
        if runs and runs[-1]["size"] == size:
            runs[-1]["end"] = index + 1
        else:
            runs.append({"size": size, "start": index, "end": index + 1})
    return runs


def _with_size(region, width, height):
    """Same center, new crop size."""
    x, y, old_w, old_h = region
    cx = x + old_w / 2.0
    cy = y + old_h / 2.0
    return (
        int(round(cx - width / 2.0)),
        int(round(cy - height / 2.0)),
        int(width),
        int(height),
    )


def limit_crop_runs(regions, max_runs=None):
    """Coarsen a zoom's crop sizes until ffmpeg can encode them as few branches.

    A plan already within `max_runs` is returned unchanged. Otherwise the
    shortest adjacent stretches are folded together, closest sizes first, and
    a long hold keeps its size. A zoom still starts and ends on the crops it
    was planned to, and each frame keeps its center.
    """
    if max_runs is None:
        max_runs = MAX_CROP_RUNS
    regions = [tuple(region) for region in regions]
    runs = same_size_runs(regions)
    if len(runs) <= max_runs:
        return regions
    while len(runs) > max_runs and len(runs) > 1:
        best = 0
        best_rank = None
        for index in range(len(runs) - 1):
            left, right = runs[index], runs[index + 1]
            left_len = left["end"] - left["start"]
            right_len = right["end"] - right["start"]
            width_l, height_l = left["size"]
            width_r, height_r = right["size"]
            rank = (
                min(left_len, right_len),
                max(left_len, right_len),
                abs(width_l - width_r) + abs(height_l - height_r),
                index,
            )
            if best_rank is None or rank < best_rank:
                best = index
                best_rank = rank
        left, right = runs[best], runs[best + 1]
        left_len = left["end"] - left["start"]
        right_len = right["end"] - right["start"]
        size = left["size"] if left_len >= right_len else right["size"]
        runs[best] = {"size": size, "start": left["start"], "end": right["end"]}
        del runs[best + 1]
    limited = []
    for run in runs:
        width, height = run["size"]
        for index in range(run["start"], run["end"]):
            region = regions[index]
            if (int(region[2]), int(region[3])) == (width, height):
                limited.append(region)
            else:
                limited.append(_with_size(region, width, height))
    return limited


def output_scale_filters(crop_w, crop_h, out_w, out_h):
    """Match render_region: stretch to the frame, or scale to width and letterbox."""
    scale = out_w / crop_w
    scaled_h = int(crop_h * scale)
    flags = "bicubic" if scale > 1.0 else "area"
    if scaled_h >= out_h - 1:
        return f"scale={int(out_w)}:{int(out_h)}:flags={flags}"
    y_offset = (int(out_h) - scaled_h) // 2
    return (
        f"scale={int(out_w)}:{scaled_h}:flags={flags},"
        f"pad={int(out_w)}:{int(out_h)}:(ow-iw)/2:{y_offset}:black"
    )


def ffmpeg_filter_path(path):
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_encode_graph(regions, fps, frame_width, frame_height, out_w, out_h, cmd_dir):
    """Filtergraph that crops each planned region without a raw frame pipe.

    Returns the filter_complex string. The finished frames are labeled [out].

    Crop width and height cannot change on one crop filter, so each stretch of
    one size is its own branch. Those branches are one frame long during a
    zoom. Concat gives a one-frame branch no duration and the muxer drops it,
    so branches are stamped onto one timeline and interleaved. One black frame
    just past the last real frame, then a cloned pad after fps, gives every
    frame a duration. Trim drops the black frame and the clone.
    """
    os.makedirs(cmd_dir, exist_ok=True)
    pad_x, pad_y, pad_w, pad_h = source_pad(regions, frame_width, frame_height)
    runs = same_size_runs(regions)
    rate = fps if fps and fps > 0 else 30.0
    # RGB, not yuv444. A near-1:1 bicubic scale in yuv smears chroma, and the
    # speaker glide is measured from that channel. Packed rgb24: the
    # conversion runs on every full source frame before the crop, and
    # swscale's planar path (gbrp) made the filters take 1.6 times as long
    # on x86 and 3.4 times as long on arm64.
    parts = [
        f"[0:v]format=rgb24,pad={pad_w}:{pad_h}:{pad_x}:{pad_y}:black"
    ]
    if len(runs) == 1:
        parts[0] += "[s0]"
    else:
        parts[0] += ",split=" + str(len(runs)) + "".join(f"[s{i}]" for i in range(len(runs)))
    labels = []
    for index, run in enumerate(runs):
        crop_w, crop_h = run["size"]
        chunk = regions[run["start"]:run["end"]]
        x0 = int(chunk[0][0]) + pad_x
        y0 = int(chunk[0][1]) + pad_y
        moves = any(int(x) + pad_x != x0 or int(y) + pad_y != y0 for x, y, _, _ in chunk)
        # Each branch has its own crop. sendcmd addresses filters by name, so
        # a shared "crop" target would move the wrong branch.
        crop_name = f"crop@run{index}"
        chain = (
            f"[s{index}]select=between(n\\,{run['start']}\\,{run['end'] - 1}),"
            f"setpts=N/({rate:.6f}*TB),"
        )
        # A single crop size can keep fps on this branch. Face pans are one
        # size, and that path already holds every frame.
        if len(runs) == 1:
            chain += f"fps={rate:.6f}:eof_action=pass,"
        if moves:
            step = 1.0 / rate
            lines = [
                f"{i * step:.6f} {crop_name} x {int(x) + pad_x}, "
                f"{crop_name} y {int(y) + pad_y};"
                for i, (x, y, _, _) in enumerate(chunk)
            ]
            cmd_path = os.path.join(cmd_dir, f"run-{index}.cmd")
            with open(cmd_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            chain += f"sendcmd=filename='{ffmpeg_filter_path(cmd_path)}',"
        chain += (
            f"{crop_name}=w={crop_w}:h={crop_h}:x={x0}:y={y0},"
            f"{output_scale_filters(crop_w, crop_h, out_w, out_h)},"
            f"setsar=1"
        )
        if len(runs) == 1:
            chain += "[v0]"
        else:
            chain += f",setpts=(N+{run['start']})/({rate:.6f}*TB)[v{index}]"
        parts.append(chain)
        labels.append(f"[v{index}]")
    if len(runs) == 1:
        parts.append(f"{labels[0]}format=yuv420p[out]")
        return ";".join(parts)
    parts.append(
        f"color=c=black:s={int(out_w)}x{int(out_h)}:r={rate:.6f}:d=1,"
        f"trim=end_frame=1,format=rgb24,"
        f"setpts={len(regions)}/({rate:.6f}*TB)[tail]"
    )
    parts.append(
        "".join(labels)
        + "[tail]"
        + f"interleave=nb_inputs={len(runs) + 1}:duration=longest,"
        + f"fps={rate:.6f}:eof_action=pass,tpad=stop=1:stop_mode=clone,"
        + f"trim=end_frame={len(regions)},format=yuv420p[out]"
    )
    return ";".join(parts)


def run_ffmpeg_encode(
    input_video,
    output_path,
    regions,
    fps,
    frame_width,
    frame_height,
    output_width,
    output_height,
    encoder_name,
    enc_args,
    sendcmd_path,
):
    """Encode the planned crops in ffmpeg. Returns (returncode, stderr)."""
    import threading

    regions = limit_crop_runs(regions)
    graph = build_encode_graph(
        regions, fps, frame_width, frame_height,
        output_width, output_height, sendcmd_path,
    )
    command = [
        "ffmpeg", "-y", "-i", input_video,
        "-filter_complex", graph,
        "-map", "[out]",
        "-c:v", encoder_name, *enc_args,
        "-pix_fmt", "yuv420p",
        "-an",
        "-progress", "pipe:1",
        "-nostats",
        output_path,
    ]
    print(f"   Encoding {len(regions)} frames with ffmpeg ({len(same_size_runs(regions))} crop sizes)")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stderr_lines = []

    def read_stderr():
        if process.stderr is None:
            return
        for line in process.stderr:
            stderr_lines.append(line)

    reader = threading.Thread(target=read_stderr)
    reader.start()
    last_report = time.time()
    if process.stdout is not None:
        for line in process.stdout:
            if not line.startswith("frame="):
                continue
            now = time.time()
            if now - last_report < 2:
                continue
            frame = line.split("=", 1)[1].strip()
            print(f"   Encoding frame {frame}/{len(regions)}")
            last_report = now
    returncode = process.wait()
    reader.join()
    if process.stdout is not None:
        process.stdout.close()
    if process.stderr is not None:
        process.stderr.close()
    return returncode, "".join(stderr_lines)


def focus_frame_bounds(start_sec, end_sec, fps):
    """Frame bounds for --focus-start/--focus-end, or (None, None).

    An inverted or empty range is ignored. Analysing nothing would drop
    speaker framing for the whole file because of a bad argument.
    """
    if start_sec is None and end_sec is None:
        return None, None
    if not fps or fps <= 0:
        return None, None
    start = None if start_sec is None else max(0, int(round(float(start_sec) * fps)))
    end = None if end_sec is None else max(0, int(round(float(end_sec) * fps)))
    if start is not None and end is not None and end <= start:
        print(f"   speaker-focus: focus range {start_sec}->{end_sec}s is empty; "
              f"analysing the whole file")
        return None, None
    return start, end


def describe_exit(program, returncode):
    """One line saying how a child process ended."""
    if returncode < 0:
        import signal
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        hint = " (the system may be out of memory)" if name == "SIGKILL" else ""
        return f"{program} was killed by {name}{hint}"
    return f"{program} exited with code {returncode}"


def packet_frame_count(video_path):
    """Video frames ffmpeg will decode, read from the packet headers.

    Nothing is decoded, so this answers in a fraction of a second. Packets
    an edit list marks as discard are left out: the decoder drops them.
    Returns 0 when the packets cannot be listed.
    """
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=flags", "-of", "csv=p=0", video_path,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return 0
    return sum(1 for flags in probe.stdout.split() if "D" not in flags)


def readable_frame_count(video_path, expected=None):
    """How many frames ffmpeg will decode.

    The container header count can disagree with the frames the encoder
    actually emits. The crop script has one command per decoded frame.

    `expected` is a count another pass already read off the decoder, such as
    the last frame of the scene list. When the packet headers give the same
    number, that is the answer. Decoding a 35 s 1080p60 clip only to count
    it took 5 to 9 s. The two differ when the decoder drops frames the
    headers still list (the leading frames of an open GOP cut mid-stream),
    and then the file is decoded and counted.
    """
    if expected:
        packets = packet_frame_count(video_path)
        if packets == int(expected):
            return packets
        print(f"   Frame count: {packets} packets, {int(expected)} frames in the "
              f"scene pass; decoding to count")
    return decoded_frame_count(video_path)


def decoded_frame_count(video_path):
    """Frames in the video stream, counted by decoding all of it."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0", video_path,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    text = probe.stdout.strip().split(",")[0].strip()
    if probe.returncode != 0 or not text.isdigit():
        return 0
    return int(text)


def plan_frame_crops(scenes_analysis, total_frames, frame_width, frame_height):
    """Per-frame crop left edge for the whole plan (None for full-frame)."""
    return [
        None if is_full_frame_region(region, frame_width, frame_height) else region[0]
        for region in plan_frame_regions(
            scenes_analysis, total_frames, frame_width, frame_height)
    ]


def serialize_plan(scenes_analysis, frame_width, frame_height, fps, ratio):
    """JSON-safe plan export consumed by scripts/pan_lab.py --plan."""
    def plain(value):
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if hasattr(value, 'item'):
            return value.item()
        return value

    return {
        'width': frame_width,
        'height': frame_height,
        'fps': fps,
        'ratio': ratio,
        'summary': summarize_pan_plan(scenes_analysis),
        'scenes': [
            {
                'start_frame': int(s['start_frame']),
                'end_frame': int(s['end_frame']),
                'strategy': s['strategy'],
                'target_box': plain(s.get('target_box')),
                'boundary_kind': s.get('boundary_kind'),
                'boundary_source': s.get('boundary_source'),
                'transition': plain(s.get('transition')),
                'people': len(s.get('analysis', [])),
                'speaker': plain(s.get('speaker')),
                'focus_face': plain(s.get('focus_face')),
                'zoom_region': plain(s.get('zoom_region')),
            }
            for s in scenes_analysis
        ],
    }

def get_video_properties(video_path):
    """Returns (width, height, fps) from OpenCV — the same backend that reads frames."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return width, height, fps

def get_media_info(video_path):
    """Returns a dict with human-readable info about the input file."""
    info = {}
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries',
             'format=duration,size',
             '-show_entries', 'stream=codec_name,codec_type,width,height,r_frame_rate',
             '-of', 'json', video_path],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            import json
            data = json.loads(result.stdout)
            fmt = data.get('format', {})
            info['duration'] = float(fmt.get('duration', 0))
            info['size_bytes'] = int(fmt.get('size', 0))
            for stream in data.get('streams', []):
                if stream.get('codec_type') == 'video' and 'video_codec' not in info:
                    info['video_codec'] = stream.get('codec_name', 'unknown')
                    info['width'] = stream.get('width', 0)
                    info['height'] = stream.get('height', 0)
                    rate = stream.get('r_frame_rate', '0/1')
                    parts = rate.split('/')
                    if len(parts) == 2 and int(parts[1]) != 0:
                        info['fps'] = round(int(parts[0]) / int(parts[1]), 2)
                    else:
                        info['fps'] = float(parts[0])
                elif stream.get('codec_type') == 'audio' and 'audio_codec' not in info:
                    info['audio_codec'] = stream.get('codec_name', 'unknown')
    except (FileNotFoundError, ValueError, KeyError):
        pass
    return info

def format_timecode(seconds):
    """HH:MM:SS.mmm like PySceneDetect's FrameTimecode.get_timecode()."""
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def format_duration(seconds):
    """Formats seconds into a human-readable string like '1h 32m 15s'."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    elif m > 0:
        return f"{m}m {s:02d}s"
    else:
        return f"{s}s"

def format_file_size(size_bytes):
    """Formats bytes into a human-readable string."""
    if size_bytes >= 1_073_741_824:
        return f"{size_bytes / 1_073_741_824:.1f} GB"
    elif size_bytes >= 1_048_576:
        return f"{size_bytes / 1_048_576:.1f} MB"
    elif size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"

def has_audio_stream(video_path):
    """Uses ffprobe to check whether the file contains an audio stream."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'a',
             '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', video_path],
            capture_output=True, text=True
        )
        return result.returncode == 0 and 'audio' in result.stdout
    except FileNotFoundError:
        # ffprobe not available — assume audio exists and let ffmpeg handle it
        return True

def get_stream_start_time(video_path, stream_type='v:0'):
    """Returns the start_time of a stream in seconds (0.0 if unavailable)."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', stream_type,
             '-show_entries', 'stream=start_time', '-of', 'csv=p=0', video_path],
            capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except (FileNotFoundError, ValueError):
        pass
    return 0.0

def is_variable_frame_rate(video_path):
    """Uses ffprobe to check if the video has a variable frame rate."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=r_frame_rate,avg_frame_rate',
             '-of', 'csv=p=0', video_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            return False
        # ffprobe returns "num/den" for both r_frame_rate and avg_frame_rate
        parts = result.stdout.strip().split(',')
        if len(parts) < 2:
            return False
        def parse_rate(s):
            nums = s.strip().split('/')
            if len(nums) == 2 and int(nums[1]) != 0:
                return int(nums[0]) / int(nums[1])
            return float(nums[0])
        r_fps = parse_rate(parts[0])
        avg_fps = parse_rate(parts[1])
        # If the real frame rate and average frame rate differ significantly, it's VFR
        return abs(r_fps - avg_fps) > 0.5
    except (FileNotFoundError, ValueError, ZeroDivisionError):
        return False

def run_ffmpeg_with_progress(command, total_duration, desc="Processing"):
    """Runs an FFmpeg command and shows a tqdm progress bar based on stderr output.
    Returns (returncode, stderr_text) so callers can print errors."""
    from tqdm import tqdm
    import re
    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        universal_newlines=True
    )
    pbar = tqdm(total=int(total_duration), desc=desc, unit="s", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}s [{elapsed}<{remaining}]')
    time_pattern = re.compile(r'time=(\d+):(\d+):(\d+)\.(\d+)')
    last_seconds = 0
    stderr_lines = []
    for line in process.stderr:
        stderr_lines.append(line)
        match = time_pattern.search(line)
        if match:
            h, m, s, _ = match.groups()
            current_seconds = int(h) * 3600 + int(m) * 60 + int(s)
            if current_seconds > last_seconds:
                pbar.update(current_seconds - last_seconds)
                last_seconds = current_seconds
    pbar.update(max(0, int(total_duration) - last_seconds))
    pbar.close()
    process.wait()
    return process.returncode, ''.join(stderr_lines)

def normalize_to_cfr(video_path, output_path, total_duration=0):
    """Re-muxes a VFR video to constant frame rate."""
    print("  Normalizing variable frame rate to constant frame rate...")
    command = [
        'ffmpeg', '-y', '-i', video_path,
        '-vsync', 'cfr', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-c:a', 'copy', output_path
    ]
    if total_duration > 0:
        returncode, stderr_text = run_ffmpeg_with_progress(command, total_duration, desc="VFR → CFR")
    else:
        try:
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return True
        except subprocess.CalledProcessError as e:
            print(f"  Warning: VFR normalization failed, proceeding with original file.")
            print("  Stderr:", e.stderr.decode())
            return False
    if returncode != 0:
        print(f"  Warning: VFR normalization failed, proceeding with original file.")
        return False
    return True

def detect_hw_encoder():
    """Probes FFmpeg for available hardware H.264 encoders.

    Returns (encoder_name, encoder_type) where encoder_type is one of
    'videotoolbox', 'nvenc', or 'libx264'.
    """
    candidates = [
        ('h264_videotoolbox', 'videotoolbox'),
        ('h264_nvenc',        'nvenc'),
    ]
    for encoder, etype in candidates:
        try:
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-encoders'],
                capture_output=True, text=True
            )
            if encoder in result.stdout:
                return encoder, etype
        except FileNotFoundError:
            break
    return 'libx264', 'libx264'

def resolve_encoder(requested, hw_encoder_name, hw_encoder_type):
    """Resolves which encoder to use based on user request.

    requested: 'auto' (default, always libx264 for quality), 'hw' (use hardware
               if available), or a specific encoder name like 'h264_videotoolbox'.
    Returns (encoder_name, encoder_type).
    """
    if requested == 'auto':
        return 'libx264', 'libx264'
    elif requested == 'hw':
        return hw_encoder_name, hw_encoder_type
    else:
        # User specified an explicit encoder
        if requested == hw_encoder_name:
            return hw_encoder_name, hw_encoder_type
        return requested, requested

def build_encoder_args(encoder_type, quality_level, crf_override=None, preset_override=None):
    """Returns a list of FFmpeg encoder arguments for the given encoder and quality.

    quality_level is one of 'fast', 'balanced', 'high'.
    crf_override and preset_override allow user to force specific values (libx264 only).
    """
    presets = {
        'libx264': {
            # `-profile:v high -level 4.0` is required for upload pipelines that
            # validate strict h264 profile/level (TikTok via Upload-Post, etc.).
            # Without it the same encoder can emit 4.1+ bitstreams that get
            # rejected with "Unsupported image size" or similar misleading errors.
            'fast':     ['-crf', '28', '-preset', 'veryfast', '-profile:v', 'high', '-level', '4.0'],
            'balanced': ['-crf', '23', '-preset', 'fast',     '-profile:v', 'high', '-level', '4.0'],
            'high':     ['-crf', '18', '-preset', 'slow',     '-profile:v', 'high', '-level', '4.0'],
        },
        'videotoolbox': {
            'fast':     ['-b:v', '3M', '-allow_sw', '1', '-realtime', '0'],
            'balanced': ['-b:v', '6M', '-allow_sw', '1', '-realtime', '0'],
            'high':     ['-b:v', '12M', '-allow_sw', '1', '-realtime', '0'],
        },
        'nvenc': {
            'fast':     ['-cq', '28', '-preset', 'p1'],
            'balanced': ['-cq', '23', '-preset', 'p4'],
            'high':     ['-cq', '18', '-preset', 'p7'],
        },
    }

    args = list(presets[encoder_type][quality_level])

    # Allow user overrides for libx264
    if encoder_type == 'libx264':
        if crf_override is not None:
            args[args.index('-crf') + 1] = str(crf_override)
        if preset_override is not None:
            args[args.index('-preset') + 1] = preset_override

    return args

def cli():
    global ASPECT_RATIO
    parser = argparse.ArgumentParser(description="Smartly crops a horizontal video into a vertical one.")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input video file.")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output video file.")
    parser.add_argument('--ratio', type=str, default='9:16',
                        help="Output aspect ratio as W:H (default: 9:16). Examples: 9:16, 4:5, 1:1")
    parser.add_argument('--crop-mode', type=str, default='auto',
                        choices=['auto', 'subject', 'wide', 'center'],
                        help="How to frame each scene: 'auto' (default) picks TRACK vs "
                             "LETTERBOX from people/motion; 'subject' always tracks a "
                             "person when one is present; 'wide' always letterboxes the "
                             "full frame; 'center' uses a fixed center crop with no "
                             "subject tracking. 'wide' and 'center' disable speaker focus.")
    parser.add_argument('--group-framing', type=str, default='fill',
                        choices=['fill', 'letterbox'],
                        help="When a multi-person group is too wide for the output "
                             "aspect, 'fill' (default) tracks the densest subject "
                             "full-bleed instead of black bars; 'letterbox' keeps the "
                             "legacy wide-frame letterbox. Also frames a lone detected "
                             "screen/laptop/phone when nobody is in shot.")
    parser.add_argument('--object-compose', type=str, default='auto',
                        choices=['auto', 'off'],
                        help="When 'auto' (default), pull a nearby YOLO tv/laptop/"
                             "cell-phone into the TRACK crop with the talker so IRL "
                             "product demos keep the prop on screen. 'off' disables.")
    parser.add_argument('--follow-camera', type=str, default='auto',
                        choices=['auto', 'off'],
                        help="Per-frame face chase after speaker focus. 'auto' (default) "
                             "damps the crop onto the active face every frame; 'off' locks "
                             "each speaker turn to a steady crop and eases between turns "
                             "with --pan-duration (calmer framing, no face micro-motion).")
    parser.add_argument('--quality', type=str, default='balanced', choices=['fast', 'balanced', 'high'],
                        help="Encoding quality preset (default: balanced). fast=quick encode, balanced=good quality, high=best quality/slow")
    parser.add_argument('--crf', type=int, default=None,
                        help="Override CRF value directly (0-51, lower=better quality). Overrides --quality.")
    parser.add_argument('--preset', type=str, default=None,
                        help="Override FFmpeg x264 preset directly (ultrafast..veryslow). Overrides --quality.")
    parser.add_argument('--plan-only', action='store_true',
                        help="Only run scene detection and analysis (Steps 1-3), then print the processing plan without encoding.")
    parser.add_argument('--plan-json', type=str, default=None,
                        help="Write the scene/pan plan to this JSON file. Feed it to "
                             "scripts/pan-lab --plan to re-render transitions locally "
                             "without re-running scene detection or YOLO.")
    parser.add_argument('--frame-skip', type=int, default=0,
                        help="Frames to skip during scene detection (default: 0 = every frame, most accurate). "
                             "1 = every other frame (~2x faster). Higher = faster but may miss quick cuts.")
    parser.add_argument('--downscale', type=int, default=0,
                        help="Downscale factor for scene detection (default: 0 = auto). "
                             "Higher values (2-4) are faster but may miss subtle scene changes.")
    parser.add_argument('--scene-detector', type=str, default='content',
                        choices=['content', 'adaptive'],
                        help="Scene-detection algorithm. 'content' (default) uses a fixed "
                             "threshold; 'adaptive' adapts to camera motion / gradual lighting "
                             "changes and usually catches more cuts in dynamic footage.")
    parser.add_argument('--scene-threshold', type=float, default=None,
                        help="Cut sensitivity. For --scene-detector content, default is 27 "
                             "(PySceneDetect default); LOWER values (e.g. 15-20) detect more "
                             "subtle cuts (dialogue, talk shows, similar lighting). "
                             "For --scene-detector adaptive, default is 3.0.")
    parser.add_argument('--min-scene-sec', type=float, default=1.0,
                        help="Fold a detected scene shorter than this many seconds "
                             "into a neighbor before content analysis (default 1). "
                             "0 keeps every detected cut. A sub-second cut still "
                             "costs a full scene analysis of its own.")
    parser.add_argument('--min-scene-len', type=int, default=15,
                        help="Minimum scene length in frames (default 15). Lower this to "
                             "catch very fast cuts (montages, action edits).")
    parser.add_argument('--analysis-samples', type=int, default=2,
                        help="Number of frames to sample per scene for person detection "
                             "(default 2). Higher = more reliable people detection at the "
                             "cost of more YOLO inference. 1 = middle-frame-only.")
    parser.add_argument('--motion-threshold', type=float, default=0.5,
                        help="In multi-person scenes, focus on the most active subject "
                             "if their motion score (body-widths travelled across sampled "
                             "frames) is at least this value. Default 0.5. Lower (e.g. 0.2) "
                             "= more aggressive single-subject tracking; very high (e.g. 999) "
                             "= legacy behavior (always group bounding box). Requires "
                             "--analysis-samples >= 2 to have any effect.")
    parser.add_argument('--pan-duration', type=float, default=0.4,
                        help="Seconds used to smoothly pan the crop between tracked "
                             "subjects when the crop center jumps (default 0.4). "
                             "Applies to TRACK-to-TRACK reframes that have no per-frame "
                             "face path. Speaker switches followed by the damped camera "
                             "glide on their own. Set to 0 to disable.")
    parser.add_argument('--zoom-duration', type=float, default=None,
                        help="Seconds used to smoothly zoom between the full "
                             "letterboxed frame and a tracked crop when the layout "
                             "switches (LETTERBOX<->TRACK). Defaults to "
                             "--pan-duration. Set to 0 for instant layout switches.")
    parser.add_argument('--speaker-focus', type=str, default='off', choices=['off', 'auto'],
                        help="In scenes with 2+ people, track faces per frame, score who is "
                             "speaking (Light-ASD, audio-visual) and split the scene at "
                             "speaker turns so the crop pans to whoever is talking (default "
                             "off). Needs torch + python_speech_features and an audio track; "
                             "otherwise multi-person scenes keep their scene-level framing.")
    parser.add_argument('--speaker-min-dwell', type=float, default=1.2,
                        help="Seconds a new speaker must hold the floor before the frame "
                             "follows them, and the minimum time spent on a speaker "
                             "(default 1.2). Higher = calmer framing, slower to follow.")
    parser.add_argument('--speaker-overlap', type=str, default='loudest',
                        choices=['loudest', 'group'],
                        help="When several people talk at once: 'loudest' (default) "
                             "frames the face whose speech best matches the audio; "
                             "'group' widens to everyone until one speaker is clear.")
    parser.add_argument('--speaker-face-stride', type=int, default=2,
                        help="Run face detection every N frames when tracking speakers "
                             "(default 2). Higher = cheaper, coarser tracks.")
    parser.add_argument('--focus-start', type=float, default=None,
                        help="Seconds into the file where the play range starts. "
                             "Speaker tracking and scoring run only inside "
                             "[--focus-start, --focus-end). Frames outside keep "
                             "the nearest crop, so a padded handle holds the "
                             "first or last speaker instead of being analysed. "
                             "Omit both to analyse the whole file.")
    parser.add_argument('--focus-end', type=float, default=None,
                        help="Seconds into the file where the play range ends. "
                             "See --focus-start.")
    parser.add_argument('--face-zoom', type=float, default=0.18,
                        help="Tighten the crop on small faces so the face is about this "
                             "fraction of the output height (default 0.18; 0 disables). "
                             "Applies to faces found by speaker focus; needs "
                             "--speaker-focus auto.")
    parser.add_argument('--face-zoom-max-upscale', type=float, default=2.0,
                        help="Never enlarge the source by more than this factor when "
                             "zooming on a face (default 2.0), so quality stays acceptable.")
    parser.add_argument('--debug-overlay', type=str, default=None,
                        help="Also write the source video with face tracks, speaker scores "
                             "and the active crop region drawn on, to this path.")
    parser.add_argument('--encoder', type=str, default='auto',
                        help="Video encoder: 'auto' (libx264, default), 'hw' (auto-detect hardware encoder), "
                             "or a specific encoder name like 'h264_videotoolbox' or 'h264_nvenc'.")
    args = parser.parse_args()

    # Parse aspect ratio
    try:
        ratio_parts = args.ratio.split(':')
        ASPECT_RATIO = int(ratio_parts[0]) / int(ratio_parts[1])
    except (ValueError, IndexError, ZeroDivisionError):
        print(f"❌ Invalid aspect ratio '{args.ratio}'. Use format W:H (e.g. 9:16, 4:5, 1:1)")
        sys.exit(1)

    # Resolve encoder: default is libx264 for best quality; --encoder hw for hardware
    hw_encoder_name, hw_encoder_type = detect_hw_encoder()
    encoder_name, encoder_type = resolve_encoder(args.encoder, hw_encoder_name, hw_encoder_type)
    enc_args = build_encoder_args(encoder_type, args.quality,
                                  crf_override=args.crf, preset_override=args.preset)

    # Defer heavy imports until after arg parsing so --help is instant
    from tqdm import tqdm

    script_start_time = time.time()
    phases.reset()

    input_video = args.input
    final_output_video = args.output

    # Ensure the output filename has a video extension so FFmpeg can determine the format
    _, ext = os.path.splitext(final_output_video)
    if not ext:
        final_output_video += '.mp4'
    
    # Define temporary file paths based on the output name
    base_name = os.path.splitext(final_output_video)[0]
    temp_video_output = f"{base_name}_temp_video.mp4"
    temp_audio_output = f"{base_name}_temp_audio.mkv"
    temp_cfr_input = f"{base_name}_temp_cfr_input.mp4"
    temp_crop_cmd = f"{base_name}_crops"

    def cleanup_temp_files():
        """Remove any leftover temporary files."""
        import shutil
        for f in [temp_video_output, temp_audio_output, temp_cfr_input]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
        if os.path.isdir(temp_crop_cmd):
            shutil.rmtree(temp_crop_cmd, ignore_errors=True)

    # Clean up previous temp files if they exist
    cleanup_temp_files()
    if os.path.exists(final_output_video): os.remove(final_output_video)

    # Print input file summary
    media_info = get_media_info(input_video)
    if media_info:
        print(f"\n📄 Input: {os.path.basename(args.input)}")
        parts = []
        if 'width' in media_info:
            parts.append(f"{media_info['width']}x{media_info['height']}")
        if 'fps' in media_info:
            parts.append(f"{media_info['fps']} fps")
        if 'video_codec' in media_info:
            parts.append(media_info['video_codec'])
        if 'audio_codec' in media_info:
            parts.append(media_info['audio_codec'])
        if 'duration' in media_info:
            parts.append(format_duration(media_info['duration']))
        if 'size_bytes' in media_info:
            parts.append(format_file_size(media_info['size_bytes']))
        print(f"   {' | '.join(parts)}")
        total_frames_est = int(media_info.get('duration', 0) * media_info.get('fps', 0))
        if total_frames_est > 0:
            print(f"   ~{total_frames_est:,} frames to process")
    enc_label = f"{encoder_name} ({' '.join(enc_args)})"
    print(f"   Ratio: {args.ratio} | Quality: {args.quality} | Encoder: {enc_label}")
    print()

    # Pre-processing: normalize VFR to CFR if needed
    if is_variable_frame_rate(input_video):
        print("⚠️  Variable frame rate detected — normalizing to constant frame rate first...")
        duration = media_info.get('duration', 0) if media_info else 0
        with phases.timed("normalize"):
            normalized = normalize_to_cfr(input_video, temp_cfr_input, total_duration=duration)
        if normalized:
            input_video = temp_cfr_input
            print("✅ VFR normalization complete.")
        else:
            print("⚠️  Proceeding with original VFR file (audio sync may be affected).")

    print("🎬 Step 1: Detecting scenes...")
    step_start_time = time.time()
    # Apply detector-specific default threshold if user did not set one
    if args.scene_threshold is not None:
        scene_threshold = args.scene_threshold
    else:
        scene_threshold = 3.0 if args.scene_detector == 'adaptive' else 27.0
    print(f"   Detector: {args.scene_detector} | threshold: {scene_threshold} | "
          f"min-scene-len: {args.min_scene_len}")
    scenes, _ = detect_scenes(
        input_video,
        downscale=args.downscale,
        frame_skip=args.frame_skip,
        detector=args.scene_detector,
        threshold=scene_threshold,
        min_scene_len=args.min_scene_len,
    )
    detected = len(scenes)
    scenes = merge_short_scenes(scenes, args.min_scene_sec)
    step_end_time = time.time()
    phases.add("detect", step_end_time - step_start_time)
    if len(scenes) != detected:
        print(f"   {detected - len(scenes)} scenes under {args.min_scene_sec:.1f}s "
              f"folded into their neighbors ({len(scenes)} remain)")
    
    if not scenes:
        # Only reachable for an unreadable/empty video now that detect_scenes
        # returns one whole-video scene for cut-free clips. Rather than
        # aborting (which breaks pipelines that just need *some* output for
        # every input), copy the source through unchanged.
        print("⚠️  No frames could be analyzed. Copying input to output unchanged.")
        import shutil
        shutil.copyfile(input_video, final_output_video)
        print(f"✅ Wrote {final_output_video} (passthrough, no autocrop applied).")
        sys.exit(0)
    
    print(f"✅ Found {len(scenes)} scenes in {step_end_time - step_start_time:.2f}s. Here is the breakdown:")
    for i, (start, end) in enumerate(scenes):
        print(f"  - Scene {i+1}: {start.get_timecode()} -> {end.get_timecode()}")


    print(f"\n🧠 Step 2: Analyzing scene content and determining strategy "
          f"(crop-mode={args.crop_mode})...")
    step_start_time = time.time()
    # Get fps from OpenCV — the same backend that reads the frames — to avoid
    # frame-rate mismatches between the reader and encoder that cause audio drift.
    original_width, original_height, fps = get_video_properties(input_video)
    
    OUTPUT_WIDTH, OUTPUT_HEIGHT = compute_output_size(original_height)

    # Focus bounds are known before people detection. Scenes that miss the
    # play range never feed speaker focus, so YOLO on them only frames the
    # handles — a center crop is enough and skips ~1/3 of the people pass.
    focus_start_frame, focus_end_frame = focus_frame_bounds(
        args.focus_start, args.focus_end, fps)
    import speaker as speaker_mod
    scenes_analysis = []
    skipped_outside = 0
    for i, (start_time, end_time) in enumerate(tqdm(scenes, desc="Analyzing Scenes")):
        start_frame = start_time.get_frames()
        end_frame = end_time.get_frames()
        outside_focus = (
            speaker_mod.focus_span(
                {"start_frame": start_frame, "end_frame": end_frame},
                focus_start_frame, focus_end_frame) is None
        )
        if outside_focus:
            skipped_outside += 1
            if args.crop_mode == 'wide':
                strategy, target_box = 'LETTERBOX', None
            else:
                strategy, target_box = center_crop_box(original_width, original_height)
            analysis, object_boxes = [], []
        else:
            analysis, object_boxes = analyze_scene_content(
                input_video, start_time, end_time, samples=args.analysis_samples)
            if args.object_compose != 'auto':
                object_boxes = []
            strategy, target_box = decide_cropping_strategy(
                analysis, original_height, motion_threshold=args.motion_threshold,
                crop_mode=args.crop_mode, frame_width=original_width,
                group_framing=args.group_framing, object_boxes=object_boxes)
        scenes_analysis.append({
            'start_frame': start_frame,
            'end_frame': end_frame,
            'start_seconds': start_time.get_seconds(),
            'end_seconds': end_time.get_seconds(),
            'analysis': analysis,
            'object_boxes': object_boxes,
            'strategy': strategy,
            'target_box': target_box
        })
    if skipped_outside:
        print(f"   people: skipped YOLO on {skipped_outside} scene(s) outside "
              f"the focus range (center crop for handles)")
    people_end_time = time.time()
    phases.add("people", people_end_time - step_start_time)
    speaker_debug = {}
    # Forced wide/center framing has no subject to follow — skip speaker ASD.
    speaker_focus_enabled = (
        args.speaker_focus == 'auto' and args.crop_mode in ('auto', 'subject'))
    if speaker_focus_enabled:
        def decide(analysis, height, object_boxes=None):
            return decide_cropping_strategy(
                analysis, height, motion_threshold=args.motion_threshold,
                crop_mode=args.crop_mode, frame_width=original_width,
                group_framing=args.group_framing,
                object_boxes=object_boxes or [])
        scenes_analysis, speaker_debug = speaker_mod.apply_speaker_focus(
            input_video, scenes_analysis, fps, original_height, decide,
            min_dwell_sec=args.speaker_min_dwell,
            face_stride=args.speaker_face_stride,
            overlap=args.speaker_overlap,
            zoom_faces=args.face_zoom > 0,
            focus_start_frame=focus_start_frame,
            focus_end_frame=focus_end_frame,
            face_paths=args.follow_camera == 'auto',
            frame_width=original_width)
    speaker_end_time = time.time()
    phases.add("speaker", speaker_end_time - people_end_time)
    face_zoom_count = plan_face_zoom(
        scenes_analysis, original_width, original_height,
        face_fraction=args.face_zoom, max_upscale=args.face_zoom_max_upscale)
    # After face zoom: widen toward nearby props and clear any face-zoom that
    # would have cropped the screen/device back out of frame.
    if args.object_compose == 'auto':
        composed = plan_object_compose(
            scenes_analysis, original_width, frame_height=original_height)
        if composed:
            print(f"   object-compose: widened {composed} TRACK scene(s) toward "
                  f"nearby screen/device")
    if args.follow_camera == 'auto':
        plan_follow_camera(
            scenes_analysis, original_width, original_height, fps)
    else:
        # Without follow regions, face_boxes would make plan_pan_transitions
        # skip TRACK→TRACK pans (it assumes the camera owns those boundaries).
        # Drop the paths so speaker switches ease via --pan-duration instead.
        for scene in scenes_analysis:
            scene.pop('face_boxes', None)
            scene.pop('speaking_frames', None)
            scene.pop('follow_regions', None)
        print("📷 Follow camera off — steady crops per speaker turn, pans between turns.")
    plan_pan_transitions(
        input_video,
        scenes_analysis,
        original_width,
        original_height,
        fps,
        pan_duration=args.pan_duration,
        zoom_duration=args.zoom_duration,
    )
    zoom_duration = args.zoom_duration if args.zoom_duration is not None else args.pan_duration
    step_end_time = time.time()
    phases.add("plan", step_end_time - speaker_end_time)
    print(f"✅ Scene analysis complete in {step_end_time - step_start_time:.2f}s.")

    print("\n📋 Step 3: Generated Processing Plan")
    for i, scene_data in enumerate(scenes_analysis):
        num_people = len(scene_data['analysis'])
        strategy = scene_data['strategy']
        start_time = format_timecode(scene_data['start_seconds'])
        end_time = format_timecode(scene_data['end_seconds'])
        motions = [obj.get('motion', 0.0) for obj in scene_data['analysis']]
        motion_str = ""
        if motions:
            top = max(motions)
            motion_str = f", max motion: {top:.2f}"
            if num_people > 1 and top >= args.motion_threshold:
                motion_str += " ⚡ (focused on most active)"
        speaker_info = scene_data.get('speaker')
        if speaker_info:
            if speaker_info.get('kind') == 'track':
                motion_str += (f", speaker: face t{speaker_info['track_id']} "
                               f"({speaker_info.get('confidence', 0):.2f})")
            elif speaker_info.get('kind') == 'group':
                motion_str += ", speaker: crosstalk/group"
            elif speaker_info.get('kind') == 'unsplit':
                motion_str += f", speaker-focus skipped ({speaker_info.get('reason')})"
        zoom_region = scene_data.get('zoom_region')
        if zoom_region:
            motion_str += (f", face-zoom {original_height / zoom_region[3]:.2f}x "
                           f"(crop {zoom_region[2]}x{zoom_region[3]} at "
                           f"{zoom_region[0]},{zoom_region[1]})")
        transition_str = ""
        if i > 0:
            boundary = scene_data.get('boundary_kind', 'cut')
            transition_str = f", boundary: {boundary}"
            transition = scene_data.get('transition')
            if transition:
                seconds = transition['duration_frames'] / fps if fps else 0.0
                transition_str += (
                    f", {transition['kind']}: {seconds:.2f}s "
                    f"({transition['duration_frames']}f, "
                    f"w {transition['from_w']}->{transition['to_w']}, "
                    f"x {transition['from_x']}->{transition['to_x']}"
                )
                if transition.get('from_h') != transition.get('to_h'):
                    transition_str += f", h {transition['from_h']}->{transition['to_h']}"
                transition_str += ")"
        print(f"  - Scene {i+1} ({start_time} -> {end_time}): "
              f"Found {num_people} person(s){motion_str}. Strategy: {strategy}"
              f"{transition_str}")

    pan_summary = summarize_pan_plan(scenes_analysis)
    print(f"   Transitions: {pan_summary['pan']} pan / {pan_summary['zoom']} zoom / "
          f"{pan_summary['hold']} hold / {pan_summary['layout_switch']} layout-switch "
          f"({pan_summary['track_to_track']} TRACK->TRACK boundaries, "
          f"{pan_summary['layout_boundaries']} layout boundaries, "
          f"{pan_summary['speaker_turns']} speaker-turns, "
          f"{pan_summary['face_zoom']} face-zoom scenes, "
          f"{pan_summary['follow']} follow, "
          f"pan-duration {args.pan_duration:.2f}s, zoom-duration {zoom_duration:.2f}s)")
    uncovered_tracks = pan_summary['track_to_track'] - pan_summary['follow']
    if uncovered_tracks and not pan_summary['pan'] and args.pan_duration > 0:
        print("   ⚠️  No pans planned despite TRACK->TRACK boundaries. Every crop "
              "change will snap; inspect target boxes with --plan-json.")
    if pan_summary['layout_boundaries'] and not pan_summary['zoom'] and zoom_duration > 0:
        print("   ⚠️  No zooms planned despite LETTERBOX<->TRACK boundaries. Every "
              "layout change will snap; inspect the plan with --plan-json.")

    if args.plan_json:
        import json
        with open(args.plan_json, 'w') as fh:
            json.dump(serialize_plan(scenes_analysis, original_width,
                                     original_height, fps, args.ratio),
                      fh, indent=2)
        print(f"   Plan written to {args.plan_json}")

    if args.debug_overlay:
        import speaker
        frames_written = speaker.render_debug_overlay(
            input_video, args.debug_overlay, scenes_analysis, speaker_debug,
            original_width, original_height, fps, resolve_frame_region)
        print(f"   Debug overlay written to {args.debug_overlay} ({frames_written} frames)")

    if args.plan_only:
        track_count = sum(1 for s in scenes_analysis if s['strategy'] == 'TRACK')
        letterbox_count = sum(1 for s in scenes_analysis if s['strategy'] == 'LETTERBOX')
        elapsed = time.time() - script_start_time
        print(f"\n📊 Plan summary: {track_count} TRACK / {letterbox_count} LETTERBOX scenes "
              f"(crop-mode={args.crop_mode})")
        print(f"⏱️  Analysis took {elapsed:.1f}s. Run without --plan-only to encode.")
        sys.exit(0)

    print("\n✂️ Step 4: Processing video frames...")
    step_start_time = time.time()

    # The scene pass read every frame through the decoder. Its last frame
    # number confirms the packet count, so the file is not decoded again.
    total_frames = readable_frame_count(
        input_video, expected=scenes[-1][1].get_frames())
    count_end_time = time.time()
    phases.add("count", count_end_time - step_start_time)
    if total_frames <= 0:
        print("\n❌ No frames to encode.")
        cleanup_temp_files()
        sys.exit(1)

    regions = plan_frame_regions(
        scenes_analysis, total_frames, original_width, original_height)
    returncode, stderr_output = run_ffmpeg_encode(
        input_video,
        temp_video_output,
        regions,
        fps,
        original_width,
        original_height,
        OUTPUT_WIDTH,
        OUTPUT_HEIGHT,
        encoder_name,
        enc_args,
        temp_crop_cmd,
    )
    phases.add("encode", time.time() - count_end_time)
    if returncode != 0:
        # Before the failure lines: a caller reports the last one.
        print(f"   {phases.line(time.time() - script_start_time)}")
        print("\n❌ FFmpeg frame processing failed.")
        print("Stderr:", stderr_output)
        # Last, so it is the line a caller reports. A killed ffmpeg prints
        # no error of its own and the output ends on the encoder banner.
        print(describe_exit("ffmpeg", returncode))
        cleanup_temp_files()
        sys.exit(1)
    step_end_time = time.time()
    print(f"✅ Video processing complete in {step_end_time - step_start_time:.2f}s.")

    mux_start_time = time.time()
    input_has_audio = has_audio_stream(input_video)

    if input_has_audio:
        print("\n🔊 Step 5: Extracting original audio...")
        step_start_time = time.time()

        # The encode starts at the first video frame and retimes it to 0.
        # Trim the audio to that same start so a file whose video stream
        # begins after the audio does not drift.
        video_start = get_stream_start_time(input_video, 'v:0')
        audio_extract_command = [
            'ffmpeg', '-y', '-ss', str(video_start),
            '-i', input_video, '-vn', '-acodec', 'copy', temp_audio_output
        ]
        try:
            subprocess.run(audio_extract_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            step_end_time = time.time()
            print(f"✅ Audio extracted in {step_end_time - step_start_time:.2f}s.")
        except subprocess.CalledProcessError as e:
            print("\n❌ Audio extraction failed.")
            print("Stderr:", e.stderr.decode())
            cleanup_temp_files()
            sys.exit(1)

        print("\n✨ Step 6: Merging video and audio...")
        step_start_time = time.time()
        merge_command = [
            'ffmpeg', '-y', '-i', temp_video_output, '-i', temp_audio_output,
            '-c:v', 'copy', '-c:a', 'copy', '-shortest',
            # `+faststart` moves the moov atom to the head of the file so that
            # downstream validators (TikTok / Upload-Post / web players) can
            # probe duration & dimensions without downloading the full file.
            # Without this, Upload-Post rejects otherwise-valid clips with a
            # misleading "Unsupported image size" error.
            '-movflags', '+faststart',
            final_output_video
        ]
        try:
            subprocess.run(merge_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            step_end_time = time.time()
            print(f"✅ Final video merged in {step_end_time - step_start_time:.2f}s.")
        except subprocess.CalledProcessError as e:
            print("\n❌ Final merge failed.")
            print("Stderr:", e.stderr.decode())
            cleanup_temp_files()
            sys.exit(1)

        cleanup_temp_files()
    else:
        print("\n🔇 Step 5: No audio stream detected, skipping audio extraction.")
        # Remux (not rename) so the final file gets `+faststart`. Same rationale
        # as the audio-present branch above: downstream validators need the moov
        # atom at the head of the file.
        remux_command = [
            'ffmpeg', '-y', '-i', temp_video_output,
            '-c', 'copy', '-movflags', '+faststart',
            final_output_video
        ]
        try:
            subprocess.run(remux_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            print("\n❌ Final remux (faststart) failed.")
            print("Stderr:", e.stderr.decode())
            cleanup_temp_files()
            sys.exit(1)
        cleanup_temp_files()

    script_end_time = time.time()
    total_time = script_end_time - script_start_time
    phases.add("mux", script_end_time - mux_start_time)
    # One line a caller can parse, ahead of the summary people read.
    print(f"   {phases.line(total_time)}")

    # Final summary
    print(f"\n{'─' * 50}")
    print(f"🎉 All done! Final video saved to {final_output_video}")
    print(f"{'─' * 50}")
    output_info = get_media_info(final_output_video)
    if output_info:
        out_parts = []
        if 'width' in output_info:
            out_parts.append(f"{output_info['width']}x{output_info['height']}")
        if 'duration' in output_info:
            out_parts.append(format_duration(output_info['duration']))
        if 'size_bytes' in output_info:
            out_parts.append(format_file_size(output_info['size_bytes']))
        print(f"   Output: {' | '.join(out_parts)}")
    if media_info and output_info and media_info.get('size_bytes') and output_info.get('size_bytes'):
        ratio = output_info['size_bytes'] / media_info['size_bytes'] * 100
        print(f"   Size:   {format_file_size(media_info['size_bytes'])} → {format_file_size(output_info['size_bytes'])} ({ratio:.0f}% of original)")
    print(f"   Time:   {format_duration(total_time)} ({total_time:.1f}s)")
    if media_info and media_info.get('duration'):
        speed = media_info['duration'] / total_time if total_time > 0 else 0
        print(f"   Speed:  {speed:.1f}x real-time")


if __name__ == "__main__":
    cli()
