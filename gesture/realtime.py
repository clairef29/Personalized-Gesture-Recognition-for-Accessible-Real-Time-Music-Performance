"""Real-time components: hand landmarker, hysteresis trigger, MIDI output."""
import os
import time
import urllib.request

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")


def open_camera(index=0, width=640, height=480, warmup_s=5.0):
    """Open a webcam and wait until it delivers frames.

    On macOS the first reads after opening often fail or return black frames while the
    camera adjusts its exposure, so we wait for up to warmup_s seconds for a frame that
    is not black instead of giving up on the first failure.
    """
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    t0, got_frame, brightness = time.perf_counter(), False, 0.0
    while time.perf_counter() - t0 < warmup_s:
        ok, frame = cap.read()
        if ok and frame is not None:
            got_frame, brightness = True, float(frame.mean())
            if brightness > 5:  # 0-255 scale; black warm-up frames are ~0
                print(f"camera {index}: {frame.shape[1]}x{frame.shape[0]}, brightness {brightness:.0f}/255, "
                      f"ready after {time.perf_counter() - t0:.1f} s")
                return cap
        time.sleep(0.05)
    if got_frame:
        print(f"WARNING: camera {index} still returns black frames after {warmup_s:.0f} s "
              f"(brightness {brightness:.1f}/255). Is the lens covered or the room dark?")
        return cap
    cap.release()
    raise RuntimeError(
        f"Camera {index} opened but returned no frames after {warmup_s:.0f} s. Check that no other app "
        "(Zoom, FaceTime, Photo Booth) is using it, that this terminal app has camera permission "
        "(System Settings > Privacy & Security > Camera), or try another index with --camera 1.")


class HandTracker:
    """MediaPipe Tasks HandLandmarker in VIDEO mode (synchronous, one hand).

    process(frame_bgr, t_ms) -> (keypoints (21, 3) or NaN array, handedness +1/-1/0)
    """

    def __init__(self, num_hands=1, min_conf=0.5, video=True):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        if not os.path.exists(MODEL_PATH):
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            print("Downloading hand landmarker model...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.mp, self.video = mp, video
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr, t_ms=0):
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            t_ms = max(int(t_ms), self._last_ts + 1)  # timestamps must increase strictly
            self._last_ts = t_ms
            res = self.lm.detect_for_video(img, t_ms)
        else:
            res = self.lm.detect(img)
        if not res.hand_landmarks:
            return np.full((21, 3), np.nan, np.float32), 0
        kp = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)
        side = res.handedness[0][0].category_name.lower()
        return kp, (1 if side == "right" else -1)

    def process_all(self, frame_bgr, t_ms=0):
        """All detected hands: list of (keypoints (21, 3), handedness +1/-1)."""
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        t_ms = max(int(t_ms), self._last_ts + 1)
        self._last_ts = t_ms
        res = self.lm.detect_for_video(img, t_ms) if self.video else self.lm.detect(img)
        return [(np.array([[p.x, p.y, p.z] for p in lm], np.float32),
                 1 if h[0].category_name.lower() == "right" else -1)
                for lm, h in zip(res.hand_landmarks, res.handedness)]

    def close(self):
        self.lm.close()


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


def draw_hand(frame, kp, color=(0, 255, 0)):
    import cv2
    if np.isnan(kp).any():
        return
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in kp]
    for a, b in HAND_EDGES:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 3, (255, 255, 255), -1)


class Trigger:
    """Temporal hysteresis: switch to label k only after n_on consecutive predictions of k,
    release after n_off consecutive 'no gesture' predictions. Returns events."""

    def __init__(self, n_on=3, n_off=3):
        self.n_on, self.n_off = n_on, n_off
        self.active = 0
        self.cand, self.count = 0, 0

    def update(self, k):
        if k == self.cand:
            self.count += 1
        else:
            self.cand, self.count = k, 1
        events = []
        if k != self.active:
            need = self.n_off if k == 0 else self.n_on
            if self.count >= need:
                if self.active:
                    events.append(("off", self.active))
                if k:
                    events.append(("on", k))
                self.active = k
        return events


# Chords in C major, the I-V-vi-IV / I-IV-V-vi family. Gesture k plays CHORDS[k-1].
CHORDS = {
    "I": [60, 64, 67], "IV": [65, 69, 72], "V": [67, 71, 74], "vi": [69, 72, 76],
    "ii": [62, 65, 69], "iii": [64, 67, 71], "V7": [67, 71, 74, 77], "I8": [72, 76, 79],
}
DEFAULT_PROGRESSION = ["I", "IV", "V", "vi", "ii", "iii", "V7", "I8"]


class MidiOut:
    """Plays chords on a MIDI output port (on Windows the built-in 'Microsoft GS Wavetable Synth'
    works with no setup, but it adds latency; loopMIDI + a soft synth is faster)."""

    def __init__(self, port_substring=None, program=0, velocity=90):
        import pygame.midi as pm
        pm.init()
        outs = [(i, pm.get_device_info(i)[1].decode()) for i in range(pm.get_count()) if pm.get_device_info(i)[3]]
        if not outs:
            raise RuntimeError("No MIDI output port found.")
        dev, name = next(((i, n) for i, n in outs if port_substring and port_substring.lower() in n.lower()),
                         (pm.get_default_output_id(), dict(outs).get(pm.get_default_output_id(), outs[0][1])))
        self.pm, self.port, self.velocity = pm, pm.Output(dev, latency=0), velocity
        self.port.set_instrument(program)
        self.sounding = []
        print(f"MIDI out: {name}   (available: {[n for _, n in outs]})")

    def play(self, notes):
        self.stop()
        for n in notes:
            self.port.note_on(n, self.velocity)
        self.sounding = list(notes)

    def stop(self):
        for n in self.sounding:
            self.port.note_off(n, 0)
        self.sounding = []

    def close(self):
        self.stop()
        self.port.close()
        self.pm.quit()


class LatencyLog:
    def __init__(self):
        self.rows = {}

    def add(self, name, ms):
        self.rows.setdefault(name, []).append(ms)

    def summary(self):
        return {k: (float(np.mean(v)), float(np.percentile(v, 95)), len(v)) for k, v in self.rows.items()}

    def print(self):
        for k, (m, p95, n) in self.summary().items():
            print(f"  {k:<22} mean {m:6.1f} ms   p95 {p95:6.1f} ms   (n={n})")


now_ms = lambda: time.perf_counter() * 1000.0
