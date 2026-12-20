"""Speaker focus: face tracking, speaker-turn segmentation and debug overlay.

Phase 1 (this module as shipped) provides the plumbing that lets a scene be
split into per-speaker sub-scenes which the existing pan/zoom planner then
eases between:

    track_faces()            per-frame face tracks inside one scene (YuNet)
    score_speaking()         hook: per-track "is speaking" scores. Returns
                             None until an audio-visual scorer lands (phase 2),
                             in which case speaker focus leaves scenes as-is.
    segment_speaker_turns()  scores -> speaker turns with dwell/hysteresis
    split_scene_by_speaker() turns -> sub-scenes with TRACK targets
    render_debug_overlay()   source video with tracks, scores and framing

Everything here is CPU-only and sized for a 2 vCPU worker: face detection
runs on frames downscaled to <=640px wide, every `face_stride` frames, and
only for scenes where the scene-level analysis already found >= 2 people.
"""
import os
import time
import urllib.request

import numpy as np

import phases

FACE_MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                  "face_detection_yunet/face_detection_yunet_2023mar.onnx")
FACE_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FACE_MODEL_ENV = "AUTOCROP_FACE_MODEL"
DETECT_MAX_WIDTH = 640
ASPECT_RATIO = 9 / 16  # same 9:16 crop the planner uses for TRACK

_face_detector = None
_face_detector_size = None


def face_model_path():
    """Locate the YuNet weights: $AUTOCROP_FACE_MODEL, else a cached download."""
    explicit = os.environ.get(FACE_MODEL_ENV)
    if explicit:
        return explicit
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "autocrop")
    path = os.path.join(cache_dir, os.path.basename(FACE_MODEL_URL))
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(FACE_MODEL_URL, tmp)
        _verify_sha256(tmp)
        os.replace(tmp, path)
    return path


def _verify_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != FACE_MODEL_SHA256:
        os.remove(path)
        raise RuntimeError(f"face model checksum mismatch for {path}")


def get_face_detector(width, height):
    """YuNet detector sized for (width, height) input frames."""
    global _face_detector, _face_detector_size
    import cv2
    if _face_detector is None:
        _face_detector = cv2.FaceDetectorYN.create(
            face_model_path(), "", (width, height), 0.7, 0.3, 50)
        _face_detector_size = (width, height)
    if _face_detector_size != (width, height):
        _face_detector.setInputSize((width, height))
        _face_detector_size = (width, height)
    return _face_detector


def detect_faces(frame):
    """Return [x1, y1, x2, y2] face boxes in full-frame coordinates."""
    import cv2
    h, w = frame.shape[:2]
    scale = 1.0
    if w > DETECT_MAX_WIDTH:
        scale = DETECT_MAX_WIDTH / w
        frame = cv2.resize(frame, (DETECT_MAX_WIDTH, max(1, int(round(h * scale)))))
    dh, dw = frame.shape[:2]
    _, faces = get_face_detector(dw, dh).detect(frame)
    boxes = []
    if faces is not None:
        for row in faces:
            x, y, bw, bh = row[:4]
            boxes.append([int(x / scale), int(y / scale),
                          int((x + bw) / scale), int((y + bh) / scale)])
    return boxes


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def _center_distance(a, b):
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def associate_tracks(tracks, boxes, frame_number, max_gap_frames,
                     iou_min=0.2, center_ratio=1.0):
    """Greedy match of detections to open tracks; unmatched boxes open tracks.

    A box matches a track when IoU >= iou_min or its centre lies within
    `center_ratio` face-widths of the track's last box (handles fast head
    movement between strided detections). Tracks unmatched for longer than
    max_gap_frames are closed.
    """
    open_tracks = [t for t in tracks
                   if frame_number - t["last"] <= max_gap_frames]
    pairs = []
    for ti, track in enumerate(open_tracks):
        last_box = track["boxes"][track["last"]]
        width = max(1, last_box[2] - last_box[0])
        for bi, box in enumerate(boxes):
            iou = _iou(last_box, box)
            dist = _center_distance(last_box, box) / width
            if iou >= iou_min or dist <= center_ratio:
                pairs.append((-iou + dist * 0.01, ti, bi))
    pairs.sort()
    used_tracks, used_boxes = set(), set()
    for _, ti, bi in pairs:
        if ti in used_tracks or bi in used_boxes:
            continue
        track = open_tracks[ti]
        track["boxes"][frame_number] = list(boxes[bi])
        track["last"] = frame_number
        used_tracks.add(ti)
        used_boxes.add(bi)
    for bi, box in enumerate(boxes):
        if bi in used_boxes:
            continue
        tracks.append({
            "id": len(tracks),
            "first": frame_number,
            "last": frame_number,
            "boxes": {frame_number: list(box)},
        })
    return tracks


def interpolate_track(track, start_frame, end_frame):
    """Fill every frame in [first, last] by linear interpolation of the box."""
    frames = sorted(track["boxes"])
    filled = {}
    for a, b in zip(frames, frames[1:]):
        box_a, box_b = track["boxes"][a], track["boxes"][b]
        for n in range(a, b):
            t = (n - a) / float(b - a)
            filled[n] = [int(round(box_a[k] + (box_b[k] - box_a[k]) * t))
                         for k in range(4)]
    filled[frames[-1]] = list(track["boxes"][frames[-1]])
    track["boxes"] = {n: box for n, box in filled.items()
                      if start_frame <= n < end_frame}
    return track


FACE_STRIDE_FPS = 30.0  # the frame rate --speaker-face-stride is written for


def face_detect_stride(fps, face_stride=2):
    """Frames between face detections.

    `face_stride` is the step at 30 fps. A faster clip steps further so its
    faces are still found as often per second: 2 at 30 fps is 4 at 60 fps.
    Slower clips keep `face_stride` as it is.
    """
    base = max(1, int(face_stride))
    if not fps or fps <= FACE_STRIDE_FPS:
        return base
    return max(base, int(round(base * fps / FACE_STRIDE_FPS)))


@phases.timed("speaker.track")
def track_faces(video_path, start_frame, end_frame, fps, face_stride=2,
                max_gap_sec=0.5, min_track_sec=0.6, detect=None):
    """Detect and track faces across one scene.

    Returns a list of tracks: {id, first, last, boxes: {frame: [x1,y1,x2,y2]}}
    with boxes filled for every frame of the track. Short-lived tracks
    (< min_track_sec) are dropped as false positives.
    """
    import cv2
    detect = detect or detect_faces
    max_gap = max(1, int(round(max_gap_sec * fps)))
    min_len = max(1, int(round(min_track_sec * fps)))
    if end_frame - start_frame < min_len:
        # No track can last min_track_sec in a scene this short, so every
        # one would be dropped below. Skip the seek and the detections.
        return []
    stride = face_detect_stride(fps, face_stride)
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    tracks = []
    n = start_frame
    while n < end_frame:
        if (n - start_frame) % stride == 0:
            ok, frame = cap.read()
            if not ok:
                break
            associate_tracks(tracks, detect(frame), n, max_gap)
        elif not cap.grab():
            # A skipped frame is decoded but never converted to an image.
            break
        n += 1
    cap.release()
    kept = []
    for track in tracks:
        if track["last"] - track["first"] + 1 < min_len:
            continue
        interpolate_track(track, start_frame, end_frame)
        if track["boxes"]:
            kept.append(track)
    for i, track in enumerate(kept):
        track["id"] = i
    return kept


def track_box_at(track, frame_number):
    """Box for a frame, clamped to the track's extent (holds at the ends)."""
    boxes = track["boxes"]
    if frame_number in boxes:
        return boxes[frame_number]
    if frame_number < track["first"]:
        return boxes[min(boxes)]
    return boxes[max(boxes)]


def median_box(track, start_frame, end_frame):
    import numpy as np
    rows = [boxes for n, boxes in track["boxes"].items()
            if start_frame <= n < end_frame]
    if not rows:
        rows = [track_box_at(track, start_frame)]
    arr = np.array(rows, dtype=float)
    return [int(round(v)) for v in np.median(arr, axis=0)]


SILENCE_RMS = 0.002  # below this (of full scale) nobody can be "speaking"

# Each scored track reruns the speaker model over the scene. A panel fits
# under this; a crowd of brief faces does not, and the person talking is
# one of the faces that stays in frame. Job 8f1e scored 36 tracks for seven
# minutes and still kept a single crop.
MAX_SCORED_FACE_TRACKS = 6


def _median_track_box(track, start_frame, end_frame):
    """Median face box for a track, or None when empty."""
    try:
        return median_box(track, start_frame, end_frame)
    except Exception:
        return None


def track_looks_like_screen_face(track, object_boxes, start_frame, end_frame):
    """True when the track's median face mostly sits inside a screen/laptop."""
    if not object_boxes:
        return False
    import main as autocrop_main
    box = _median_track_box(track, start_frame, end_frame)
    if not box:
        return False
    return autocrop_main.face_mostly_inside_object(box, object_boxes)


def _track_face_area(track):
    """Median face-box area for a track, or 0 when it has no boxes."""
    areas = []
    for box in (track.get("boxes") or {}).values():
        if not box or len(box) < 4:
            continue
        areas.append(
            max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        )
    if not areas:
        return 0.0
    areas.sort()
    return areas[len(areas) // 2]


def foreground_face_tracks(tracks, min_ratio=None):
    """Drop faces much smaller than the largest track in this set.

    Background extras (kids, couch, far wall) otherwise fill the scoring cap
    and steal speaker turns from the hosts. Compared only among the tracks
    passed in — screen faces are filtered by the caller first so a tiny
    webcam is not dropped for being smaller than a browser thumbnail.
    """
    import main as autocrop_main
    if min_ratio is None:
        min_ratio = autocrop_main.FOREGROUND_FACE_AREA_RATIO
    if not tracks or len(tracks) < 2:
        return list(tracks)
    areas = [_track_face_area(track) for track in tracks]
    largest = max(areas)
    if largest <= 0:
        return list(tracks)
    cutoff = largest * float(min_ratio)
    kept = [track for track, area in zip(tracks, areas) if area >= cutoff]
    return kept or list(tracks)


def tracks_worth_scoring(tracks, limit=MAX_SCORED_FACE_TRACKS,
                         object_boxes=None, start_frame=None, end_frame=None):
    """The faces on screen the longest, up to `limit`.

    Fewer tracks than `limit` are returned unchanged (original order) when
    there are no screen-object boxes to demote. `limit <= 0` keeps every
    track. When interactive object boxes are provided, faces that sit mostly
    inside a tv/laptop/phone are ranked last so screen-share thumbnails do
    not crowd out live webcam speakers. Tiny background faces are dropped
    before the cap so they cannot crowd out the hosts.
    """
    if not tracks:
        return []
    object_boxes = object_boxes or []

    def is_screen(track):
        if not object_boxes:
            return False
        return track_looks_like_screen_face(
            track, object_boxes, start_frame, end_frame)

    live = foreground_face_tracks([track for track in tracks if not is_screen(track)])
    screen = [track for track in tracks if is_screen(track)]
    pool = live + screen
    under_cap = limit is None or limit <= 0 or len(pool) <= limit
    if under_cap and not object_boxes:
        return list(pool)

    ranked = sorted(
        pool,
        key=lambda track: (
            1 if is_screen(track) else 0,
            -len(track.get("boxes") or {}),
            track.get("id", 0),
        ),
    )
    if under_cap:
        # Keep every track, but live webcam faces first.
        return ranked
    live_ranked = [t for t in ranked if not is_screen(t)]
    screen_ranked = [t for t in ranked if is_screen(t)]
    kept = live_ranked[:limit]
    if len(kept) < limit:
        kept.extend(screen_ranked[: limit - len(kept)])
    return kept


def score_speaking(video_path, scene, tracks, fps, log=None):
    """Per-track P(speaking) per frame from Light-ASD (see asd.py).

    Returns {track_id: np.array over scene['start_frame']..scene['end_frame']}
    or None when scoring is impossible (no torch/python_speech_features, no
    audio stream), in which case the scene keeps its scene-level framing.
    Reads the scene's frames a second time to build 112x112 face crops for
    every track; detection itself already happened in track_faces.
    """
    import cv2
    import asd
    if not asd.available():
        if log:
            log("   speaker-focus: torch/python_speech_features not installed; "
                "install them to enable speaker scoring")
        return None
    start, end = scene["start_frame"], scene["end_frame"]
    started = time.perf_counter()
    audio = asd.extract_audio(video_path, scene["start_seconds"], scene["end_seconds"])
    if audio is None or len(audio) < asd.AUDIO_RATE // 10:
        if log:
            log("   speaker-focus: no audio stream; cannot score speakers")
        return None
    model = asd.get_model()
    mfcc = asd.mfcc_features(audio)
    audio_done = time.perf_counter()
    phases.add("speaker.audio", audio_done - started)

    # The model reads faces at 25 fps. Only those source frames need a crop;
    # at 60 fps that is fewer than half of them.
    wanted = set(asd.visual_sample_frames(start, end, fps))
    crops = {t["id"]: {} for t in tracks}
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    n = start
    while n < end:
        present = [t for t in tracks if n in t["boxes"]] if n in wanted else []
        if not present:
            if not cap.grab():
                break
            n += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for track in present:
            crops[track["id"]][n] = asd.crop_face(gray, track["boxes"][n])
        n += 1
    cap.release()
    crops_done = time.perf_counter()
    phases.add("speaker.crops", crops_done - audio_done)

    energy = asd.audio_energy_by_frame(audio, start, end, fps)
    silent = energy < SILENCE_RMS
    scores = {}
    for track in tracks:
        probs = asd.score_track_crops(model, mfcc, crops[track["id"]], start, end, fps)
        probs = np.asarray(probs, dtype=float)
        probs[silent[:len(probs)]] = 0.0
        # A face that is not on screen cannot be the speaker we frame.
        present = np.array([(start + i) in track["boxes"] for i in range(len(probs))])
        probs[~present] = 0.0
        scores[track["id"]] = probs
    phases.add("speaker.score", time.perf_counter() - crops_done)
    return scores


def _smooth(values, window):
    import numpy as np
    arr = np.asarray(values, dtype=float)
    if window <= 1 or arr.size == 0:
        return arr
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(arr, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:arr.size]


def segment_speaker_turns(scores, start_frame, end_frame, fps,
                          min_dwell_sec=1.2, on_threshold=0.5, margin=0.22,
                          smooth_sec=0.3, overlap="loudest"):
    """Turn per-track speaking scores into speaker segments.

    Per frame the candidate is:
      - the top-scoring track when it is >= on_threshold and beats the
        runner-up by `margin` ("one clear speaker"),
      - during crosstalk (two or more tracks >= on_threshold, no clear
        winner): the top-scoring track when overlap='loudest' — the face
        whose mouth best matches the dominant audio — or 'group' when
        overlap='group',
      - None when nobody is speaking (hold whatever was framed).
    A candidate has to persist for min_dwell_sec before the framing follows
    it, and a new segment lasts at least min_dwell_sec; interjections shorter
    than that never move the frame.

    Margin defaults to 0.22 (was 0.15): Astra reviews of podcast shorts still
    flagged reaction-driven pans onto silent listeners when two faces scored
    close together.

    Returns [{start_frame, end_frame, speaker: track_id|'group', confidence}]
    covering [start_frame, end_frame). Leading frames before the first
    decision inherit it.
    """
    import numpy as np
    length = end_frame - start_frame
    if length <= 0 or not scores:
        return [{"start_frame": start_frame, "end_frame": end_frame,
                 "speaker": "group", "confidence": 0.0}]
    ids = sorted(scores)
    window = max(1, int(round(smooth_sec * fps)))
    matrix = np.vstack([_smooth(np.asarray(scores[i], dtype=float)[:length], window)
                        if len(scores[i]) >= length else
                        _smooth(np.pad(np.asarray(scores[i], dtype=float),
                                       (0, length - len(scores[i]))), window)
                        for i in ids])
    dwell = max(1, int(round(min_dwell_sec * fps)))

    candidates = []
    for n in range(length):
        col = matrix[:, n]
        order = np.argsort(-col)
        top, top_score = order[0], col[order[0]]
        second = col[order[1]] if len(order) > 1 else 0.0
        if top_score < on_threshold:
            candidates.append((None, 0.0))
        elif second >= on_threshold and top_score - second < margin and overlap == "group":
            candidates.append(("group", float(top_score)))
        else:
            candidates.append((ids[top], float(top_score - second)))

    segments = []
    current = None
    current_start = 0
    pending = None
    pending_since = 0
    for n, (cand, conf) in enumerate(candidates):
        if cand is None or cand == current:
            pending = None
            continue
        if cand != pending:
            pending, pending_since = cand, n
        held_long_enough = current is None or (n - current_start) >= dwell
        if n - pending_since + 1 >= dwell and held_long_enough:
            switch_at = pending_since
            if current is not None:
                segments.append({"start_frame": start_frame + current_start,
                                 "end_frame": start_frame + switch_at,
                                 "speaker": current, "confidence": 0.0})
            current, current_start = cand, switch_at
            pending = None
    if current is None:
        current = "group"
        current_start = 0
    segments.append({"start_frame": start_frame + current_start,
                     "end_frame": end_frame, "speaker": current,
                     "confidence": 0.0})
    segments[0]["start_frame"] = start_frame

    for seg in segments:
        a, b = seg["start_frame"] - start_frame, seg["end_frame"] - start_frame
        confs = [c for (s, c) in candidates[a:b] if s == seg["speaker"]]
        seg["confidence"] = round(float(np.mean(confs)), 3) if confs else 0.0
    return segments


def speaking_frames(scores, track_id, start_frame, end_frame, origin,
                    on_threshold=0.5):
    """Absolute frame numbers in [start, end) where the track is speaking.

    `scores[track_id]` is indexed from `origin` (the scene the array was
    built for). Returns an empty list when the array exists but the track
    is silent, and None when there is no score to consult.
    """
    if not scores or track_id not in scores:
        return None
    probs = scores[track_id]
    frames = []
    for n in range(start_frame, end_frame):
        i = n - origin
        if 0 <= i < len(probs) and float(probs[i]) >= on_threshold:
            frames.append(n)
    return frames


def _face_path(track, start_frame, end_frame):
    """Per-frame boxes for one speaker turn. The camera follows these."""
    return {n: list(box) for n, box in track["boxes"].items()
            if start_frame <= n < end_frame}


def split_scene_by_speaker(scene, segments, tracks, frame_height,
                           decide_strategy, scores=None):
    """Expand one scene into per-segment sub-scenes for the planner.

    Speaker segments become TRACK scenes. The median face box stays the
    zoom-sizing target; the per-frame boxes on `face_boxes` are what the
    camera follows. 'group' segments keep the scene-level strategy/target.
    Each sub-scene carries `speaker` metadata and, for all but the first,
    boundary_source='speaker-turn' so the planner and the summary can tell
    these visually-continuous boundaries from real cuts.
    """
    by_id = {t["id"]: t for t in tracks}
    origin = scene["start_frame"]
    out = []
    for k, seg in enumerate(segments):
        sub = dict(scene)
        sub["start_frame"] = seg["start_frame"]
        sub["end_frame"] = seg["end_frame"]
        sub["start_seconds"] = scene["start_seconds"] + (
            (seg["start_frame"] - scene["start_frame"])
            * (scene["end_seconds"] - scene["start_seconds"])
            / max(1, scene["end_frame"] - scene["start_frame"]))
        sub["end_seconds"] = scene["start_seconds"] + (
            (seg["end_frame"] - scene["start_frame"])
            * (scene["end_seconds"] - scene["start_seconds"])
            / max(1, scene["end_frame"] - scene["start_frame"]))
        if seg["speaker"] == "group" or seg["speaker"] not in by_id:
            strategy, target = decide_strategy(scene["analysis"], frame_height)
            sub["strategy"], sub["target_box"] = strategy, target
            sub["speaker"] = {"kind": "group", "confidence": seg["confidence"]}
        else:
            track = by_id[seg["speaker"]]
            sub["strategy"] = "TRACK"
            sub["target_box"] = median_box(track, seg["start_frame"], seg["end_frame"])
            sub["speaker"] = {"kind": "track", "track_id": track["id"],
                              "confidence": seg["confidence"]}
            sub["focus_face"] = sub["target_box"]
            sub["face_boxes"] = _face_path(track, seg["start_frame"], seg["end_frame"])
            sub["speaking_frames"] = speaking_frames(
                scores, track["id"], seg["start_frame"], seg["end_frame"], origin)
        sub["boundary_source"] = "speaker-turn" if k > 0 else scene.get("boundary_source")
        out.append(sub)
    return out


SINGLE_FACE_SPEAKING_MIN = 0.5   # share of on-screen frames a lone face must be talking



def crop_x_range(target_box, frame_width, frame_height):
    """Horizontal span of the 9:16 TRACK crop that would frame `target_box`."""
    crop_w = min(frame_width, int(round(frame_height * ASPECT_RATIO)))
    if crop_w >= frame_width:
        return 0, frame_width
    if target_box is None:
        x0 = max(0, (frame_width - crop_w) // 2)
        return x0, x0 + crop_w
    cx = (target_box[0] + target_box[2]) / 2.0
    x0 = int(round(cx - crop_w / 2.0))
    x0 = max(0, min(frame_width - crop_w, x0))
    return x0, x0 + crop_w


def faces_share_one_crop(tracks, target_box, frame_width, frame_height,
                         start_frame, end_frame, require_full_face=False):
    """True when every face's median box fits in the current TRACK crop.

    Scoring speakers only moves the frame when faces sit in different crops.
    Job e1db scored 191 multi-face scenes and 187 kept a single segment.
    LETTERBOX / no target always returns False: scoring may promote a talker
    out of letterbox onto a face, and that is a real framing change.

    By default, keep the historical center-only test used to decide whether
    scoring could change a scene's framing. A scored retarget may set
    `require_full_face=True` so a crop that slices through another face is
    rejected even when that face's center remains inside it.
    """
    if not tracks or len(tracks) < 2:
        return True
    if target_box is None or not frame_width or not frame_height:
        return False
    x0, x1 = crop_x_range(target_box, frame_width, frame_height)
    for track in tracks:
        box = median_box(track, start_frame, end_frame)
        if require_full_face:
            if box[0] < x0 or box[2] > x1:
                return False
        else:
            cx = (box[0] + box[2]) / 2.0
            if cx < x0 or cx > x1:
                return False
    return True


def _speaking_fraction(scores, track, start_frame, on_threshold=0.5):
    """Share of frames where the track is on screen and scored as speaking."""
    probs = np.asarray(scores.get(track["id"], []), dtype=float)
    present = np.array([(start_frame + i) in track["boxes"] for i in range(len(probs))])
    if not present.any():
        return 0.0
    return float(np.mean(probs[present] >= on_threshold))


def focus_span(scene, focus_start_frame, focus_end_frame):
    """Frames of `scene` inside [focus_start, focus_end), or None if it misses.

    A missing bound is open. Both missing means the whole scene.
    """
    start, end = scene["start_frame"], scene["end_frame"]
    lo = start if focus_start_frame is None else max(start, int(focus_start_frame))
    hi = end if focus_end_frame is None else min(end, int(focus_end_frame))
    if hi - lo < 1:
        return None
    return lo, hi


def slice_scene(scene, start_frame, end_frame):
    """Scene covering [start_frame, end_frame), times mapped from `scene`.

    The same object comes back when the scene is already that range, so a
    caller that analyses the whole file still mutates the original scene.
    """
    if start_frame == scene["start_frame"] and end_frame == scene["end_frame"]:
        return scene
    span = max(1, scene["end_frame"] - scene["start_frame"])
    dur = scene["end_seconds"] - scene["start_seconds"]
    sliced = dict(scene)
    sliced["start_frame"] = start_frame
    sliced["end_frame"] = end_frame
    sliced["start_seconds"] = scene["start_seconds"] + (
        (start_frame - scene["start_frame"]) * dur / span)
    sliced["end_seconds"] = scene["start_seconds"] + (
        (end_frame - scene["start_frame"]) * dur / span)
    return sliced


def cover_scene(subs, scene):
    """Stretch the first and last sub-scene out to `scene`'s full span.

    Speaker work may have run on the middle of the scene. Frames outside
    that middle keep the nearest crop: the camera holds the closest face it
    stored, and a group segment keeps its scene-level framing.
    """
    if not subs:
        return subs
    subs[0]["start_frame"] = scene["start_frame"]
    subs[0]["start_seconds"] = scene["start_seconds"]
    subs[-1]["end_frame"] = scene["end_frame"]
    subs[-1]["end_seconds"] = scene["end_seconds"]
    return subs


def apply_speaker_focus(video_path, scenes_analysis, fps, frame_height,
                        decide_strategy, min_dwell_sec=1.2, face_stride=2,
                        overlap="loudest", zoom_faces=True, log=print,
                        focus_start_frame=None, focus_end_frame=None,
                        face_paths=True, frame_width=None):
    """Run tracking + scoring on multi-person scenes and split them by speaker.

    Returns (new_scenes_analysis, debug) where debug maps original scene
    index -> {tracks, scores, segments} for the overlay renderer.

    `focus_start_frame` / `focus_end_frame` limit the frames that are tracked
    and scored. Scenes that miss the range keep their scene-level framing.
    Scenes that overlap it are analysed on the overlap, then stretched back
    so the frames outside hold the nearest crop.

    `face_paths` is True when the follow camera needs per-frame boxes. Smart
    crop turns follow off and only needs a focus face for zoom, so a single
    person skips the YuNet pass when YOLO already found a face.

    `frame_width` lets multi-face scenes skip Light-ASD when every face
    already sits inside the current 9:16 crop — scoring cannot move framing.
    """
    out, debug = [], {}
    if focus_start_frame is not None or focus_end_frame is not None:
        log(f"   speaker-focus: tracking frames "
            f"{focus_start_frame if focus_start_frame is not None else 'start'}"
            f"..{focus_end_frame if focus_end_frame is not None else 'end'}")
    for idx, full in enumerate(scenes_analysis):
        span = focus_span(full, focus_start_frame, focus_end_frame)
        if span is None:
            log(f"   speaker-focus: scene {idx + 1} is outside the focus range; "
                f"keeping scene-level framing")
            full["speaker"] = {"kind": "unsplit", "reason": "outside-focus"}
            out.append(full)
            continue
        scene = slice_scene(full, span[0], span[1])
        people = len(scene.get("analysis") or [])
        if people < 2:
            if people == 1 and scene.get("strategy") == "TRACK":
                # One person: no speaker question. Follow needs a per-frame
                # path; zoom only needs one face box. When follow is off and
                # YOLO already found a face, skip the second detector pass.
                yolo_face = (scene.get("analysis") or [{}])[0].get("face_box")
                if face_paths or (zoom_faces and yolo_face is None):
                    tracks = track_faces(
                        video_path, scene["start_frame"], scene["end_frame"],
                        fps, face_stride=face_stride)
                    if len(tracks) == 1:
                        if face_paths:
                            scene["face_boxes"] = _face_path(
                                tracks[0], scene["start_frame"], scene["end_frame"])
                        scene["speaking_frames"] = None
                        if zoom_faces:
                            scene["focus_face"] = median_box(
                                tracks[0], scene["start_frame"], scene["end_frame"])
                elif zoom_faces and yolo_face is not None:
                    scene["speaking_frames"] = None
                    scene["focus_face"] = list(yolo_face)
                    scene["speaker"] = {
                        "kind": "unsplit", "reason": "yolo-face",
                    }
                    log(f"   speaker-focus: scene {idx + 1} has one person; "
                        f"using the YOLO face for zoom (no face track)")
            cover_scene([scene], full)
            out.append(scene)
            continue
        tracks = track_faces(video_path, scene["start_frame"], scene["end_frame"],
                             fps, face_stride=face_stride)
        if len(tracks) == 1 and people >= 2:
            # Several bodies (audience, bystanders) but one face: if that face
            # is doing the talking, frame it. Covers both legacy LETTERBOX and
            # fill-crop TRACK (which otherwise locks onto the densest body).
            scores = score_speaking(video_path, scene, tracks, fps, log=log)
            track = tracks[0]
            fraction = _speaking_fraction(scores, track, scene["start_frame"]) if scores else None
            debug[idx] = {"tracks": tracks, "scores": scores or None, "segments": None,
                          "start_frame": scene["start_frame"]}
            if fraction is not None and fraction >= SINGLE_FACE_SPEAKING_MIN:
                scene["strategy"] = "TRACK"
                scene["target_box"] = median_box(track, scene["start_frame"], scene["end_frame"])
                scene["speaker"] = {"kind": "track", "track_id": track["id"],
                                    "confidence": round(fraction, 3),
                                    "reason": "single-speaking-face"}
                scene["focus_face"] = scene["target_box"]
                scene["face_boxes"] = _face_path(track, scene["start_frame"], scene["end_frame"])
                scene["speaking_frames"] = speaking_frames(
                    scores, track["id"], scene["start_frame"], scene["end_frame"],
                    scene["start_frame"])
                log(f"   speaker-focus: scene {idx + 1} has {people} people, one face "
                    f"speaking {fraction:.0%} of the time -> TRACK that face")
            else:
                why = "no-scorer" if fraction is None else f"speaking {fraction:.0%}"
                scene["speaker"] = {"kind": "unsplit", "reason": "faces", "tracks": 1,
                                    "detail": why}
                log(f"   speaker-focus: scene {idx + 1} has {people} people but one face "
                    f"track ({why}); keeping scene-level framing")
            cover_scene([scene], full)
            out.append(scene)
            continue
        if len(tracks) < 2:
            log(f"   speaker-focus: scene {idx + 1} has {people} people but "
                f"{len(tracks)} face track(s); keeping scene-level framing")
            scene["speaker"] = {"kind": "unsplit", "reason": "faces", "tracks": len(tracks)}
            cover_scene([scene], full)
            out.append(scene)
            debug[idx] = {"tracks": tracks, "scores": None, "segments": None,
                          "start_frame": span[0]}
            continue
        tracked = len(tracks)
        object_boxes = scene.get("object_boxes") or full.get("object_boxes") or []
        tracks = tracks_worth_scoring(
            tracks, object_boxes=object_boxes,
            start_frame=scene["start_frame"], end_frame=scene["end_frame"])
        if len(tracks) < tracked:
            log(f"   speaker-focus: scene {idx + 1} scoring {len(tracks)} of "
                f"{tracked} face tracks, preferring live faces over screens")
        scores = None
        if frame_width and faces_share_one_crop(
                tracks, scene.get("target_box"), frame_width, frame_height,
                scene["start_frame"], scene["end_frame"]):
            # Still score who is talking so focus/target follow the speaker
            # even when a pan is unnecessary (Astra: linger on silent listener).
            scores = score_speaking(video_path, scene, tracks, fps, log=log)
            # Prefer live webcam faces when picking same-crop focus so a
            # Reddit thumbnail does not win on weak/noisy ASD scores.
            focus_pool = tracks
            live_tracks = [
                t for t in tracks
                if not track_looks_like_screen_face(
                    t, object_boxes, scene["start_frame"], scene["end_frame"])
            ]
            if live_tracks:
                focus_pool = live_tracks
            focus = max(focus_pool, key=lambda track: len(track.get("boxes") or {}))
            if scores:
                focus = max(
                    focus_pool,
                    key=lambda track: (
                        _speaking_fraction(scores, track, scene["start_frame"]),
                        len(track.get("boxes") or {}),
                        -track.get("id", 0),
                    ),
                )
            new_box = (
                median_box(focus, scene["start_frame"], scene["end_frame"])
                if scores else None
            )
            # Recentering on the louder face can push the other host out of
            # the 9:16 crop. That used to lock the listener for the whole
            # scene (Astra run-005: speaker clipped at the edge, no later pan).
            retarget_excludes = (
                new_box is not None
                and not faces_share_one_crop(
                    tracks, new_box, frame_width, frame_height,
                    scene["start_frame"], scene["end_frame"],
                    require_full_face=True)
            )
            if not retarget_excludes:
                if new_box is not None:
                    scene["target_box"] = new_box
                if face_paths:
                    scene["face_boxes"] = _face_path(
                        focus, scene["start_frame"], scene["end_frame"])
                if zoom_faces:
                    scene["focus_face"] = median_box(
                        focus, scene["start_frame"], scene["end_frame"])
                scene["speaker"] = {
                    "kind": "unsplit",
                    "reason": "same-crop-scored" if scores else "same-crop",
                    "tracks": len(tracks),
                    "track_id": focus.get("id"),
                }
                log(f"   speaker-focus: scene {idx + 1} has {len(tracks)} faces in "
                    f"one crop; "
                    + ("scored active speaker without splitting"
                       if scores else "skipping speaker score"))
                cover_scene([scene], full)
                out.append(scene)
                debug[idx] = {"tracks": tracks, "scores": scores, "segments": None,
                              "start_frame": span[0]}
                continue
            log(f"   speaker-focus: scene {idx + 1} retarget would drop another "
                f"face; splitting speaker turns")
        if not scores:
            scores = score_speaking(video_path, scene, tracks, fps, log=log)
        if not scores:
            log(f"   speaker-focus: scene {idx + 1} tracked {len(tracks)} faces "
                f"but could not score speakers; keeping scene-level framing")
            scene["speaker"] = {"kind": "unsplit", "reason": "no-scorer", "tracks": len(tracks)}
            cover_scene([scene], full)
            out.append(scene)
            debug[idx] = {"tracks": tracks, "scores": None, "segments": None,
                          "start_frame": span[0]}
            continue
        segments = segment_speaker_turns(scores, scene["start_frame"],
                                         scene["end_frame"], fps,
                                         min_dwell_sec=min_dwell_sec,
                                         overlap=overlap)
        subs = split_scene_by_speaker(scene, segments, tracks, frame_height,
                                      decide_strategy, scores=scores)
        log(f"   speaker-focus: scene {idx + 1} -> {len(subs)} segment(s) from "
            f"{len(tracks)} face track(s)")
        cover_scene(subs, full)
        out.extend(subs)
        debug[idx] = {"tracks": tracks, "scores": scores, "segments": segments,
                      "start_frame": span[0]}
    return out, debug


def render_debug_overlay(video_path, out_path, scenes_analysis, debug,
                         frame_width, frame_height, fps, resolve_region):
    """Write the source video with tracks, speaker scores and framing drawn on.

    Boxes: face tracks (yellow; green when the current sub-scene targets that
    track), the active crop region (magenta) and a text strip with the scene
    strategy, boundary kind and per-track scores for the frame.
    """
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (frame_width, frame_height))
    scene_of_frame = []
    for si, scene in enumerate(scenes_analysis):
        scene_of_frame.append((scene["start_frame"], scene["end_frame"], si))
    debug_of_frame = {}
    for orig_idx, info in debug.items():
        for track in info["tracks"]:
            for n in track["boxes"]:
                debug_of_frame.setdefault(n, []).append((orig_idx, track))
    n = 0
    si = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        while si + 1 < len(scene_of_frame) and n >= scene_of_frame[si][1]:
            si += 1
        scene = scenes_analysis[scene_of_frame[si][2]] if scene_of_frame else None
        target_track = None
        if scene and scene.get("speaker", {}).get("kind") == "track":
            target_track = scene["speaker"]["track_id"]
        for orig_idx, track in debug_of_frame.get(n, []):
            box = track["boxes"][n]
            color = (0, 220, 0) if track["id"] == target_track else (0, 220, 220)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            label = f"t{track['id']}"
            scores = debug[orig_idx]["scores"]
            if scores and track["id"] in scores:
                rel = n - debug[orig_idx]["start_frame"]
                seq = scores[track["id"]]
                if 0 <= rel < len(seq):
                    label += f" {float(seq[rel]):.2f}"
            cv2.putText(frame, label, (box[0], max(14, box[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if scene:
            x, y, w, h = resolve_region(scene, n, frame_width, frame_height)
            cv2.rectangle(frame, (int(x), int(y)), (int(x + w) - 1, int(y + h) - 1),
                          (255, 0, 255), 2)
            kind = scene.get("boundary_kind", "")
            spk = scene.get("speaker") or {}
            text = (f"f{n} {scene['strategy']} {kind} "
                    f"{spk.get('kind', '')}"
                    f"{' t' + str(spk['track_id']) if 'track_id' in spk else ''}")
            cv2.rectangle(frame, (0, frame_height - 28), (frame_width, frame_height),
                          (0, 0, 0), -1)
            cv2.putText(frame, text, (8, frame_height - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    return n

