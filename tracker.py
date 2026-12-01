"""Live video with the frame rate on screen, and a tracker that keeps a box on a person's face while it moves.

The tracker finds a frontal face with Viola-Jones (detect_rescuer.py) and follows it with a Kalman filter that
assumes constant velocity: each frame it predicts where the face will be, looks for it only around that prediction,
and corrects the prediction with what it finds. When a frame shows no face the box carries on along the prediction
for a few frames, which bridges a turned head or a blurred frame; after that the face is lost and is searched for in
the whole frame again.

Run on its own it tracks faces from the laptop's webcam:
  python tracker.py           live window with the FPS on screen; Q quits
  python tracker.py --record  also saves the video to tracker.mp4
"""

import argparse
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from detect_rescuer import MIN_FACE_PX, MIN_NEIGHBORS, SCALE_FACTOR, face_detector

# Faces are searched in a half-size frame: about four times faster, and a 50 px face is still 25 px there.
DETECTION_SCALE = 0.5
# Around the prediction, a window this many times the face's size: room for a face moving fast between two frames.
SEARCH_WINDOW_FACTOR = 2.5
# Frames the box keeps following the prediction without a face, about half a second at 30 frames per second.
MAX_MISSED_FRAMES = 15
# Kalman noise, in px. The detector's box wobbles by a few pixels; a face can speed up or turn by a few more.
MEASUREMENT_NOISE_PX = 4.0
PROCESS_NOISE_PX = 2.0
# The box's size follows the detections smoothly: this share of each new size, the rest from before.
SIZE_SMOOTHING = 0.3
# The frame rate shown averages this share of each new frame, so the number stays readable.
FPS_SMOOTHING = 0.1
RECORD_FPS = 20.0

TRACKED_BGR = (0, 200, 0)
PREDICTED_BGR = (0, 200, 255)


@dataclass(frozen=True)
class Track:
    """Where the tracked face is: its box (x, y, width, height) in px, and whether this frame saw it or only
    predicted it."""

    box: tuple[int, int, int, int]
    seen: bool


def kalman_filter(centre: np.ndarray) -> cv2.KalmanFilter:
    """Constant velocity in the image: the state is the face's centre and its velocity, in px and px per frame;
    only the centre is measured."""
    kalman = cv2.KalmanFilter(4, 2)
    kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * PROCESS_NOISE_PX ** 2
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * MEASUREMENT_NOISE_PX ** 2
    kalman.statePost = np.array([[centre[0]], [centre[1]], [0], [0]], np.float32)
    # The first position is a detection, the velocity is unknown.
    kalman.errorCovPost = np.diag([MEASUREMENT_NOISE_PX ** 2] * 2 + [100.0] * 2).astype(np.float32)
    return kalman


def find_faces(frame: np.ndarray, region: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Frontal faces as rows of (x, y, width, height) in frame px, searched only inside region when given."""
    x0, y0 = 0, 0
    if region is not None:
        x0, y0, w, h = region
        frame = frame[y0:y0 + h, x0:x0 + w]
    small = cv2.resize(frame, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE, interpolation=cv2.INTER_AREA)
    grey = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    min_size = round(MIN_FACE_PX * DETECTION_SCALE)
    faces = face_detector().detectMultiScale(grey, scaleFactor=SCALE_FACTOR, minNeighbors=MIN_NEIGHBORS,
                                             minSize=(min_size, min_size))
    faces = np.reshape(faces, (-1, 4)).astype(float) / DETECTION_SCALE
    return (faces + [x0, y0, 0, 0]).round().astype(int)


class FaceTracker:
    def __init__(self, detect=find_faces) -> None:
        self.detect = detect
        self.kalman: cv2.KalmanFilter | None = None
        self.size = 0.0
        self.missed = 0

    def search_region(self, centre: np.ndarray, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        half = SEARCH_WINDOW_FACTOR * self.size / 2
        height, width = frame_shape[:2]
        x0, y0 = max(int(centre[0] - half), 0), max(int(centre[1] - half), 0)
        x1, y1 = min(int(centre[0] + half), width), min(int(centre[1] + half), height)
        return x0, y0, x1 - x0, y1 - y0

    def update(self, frame: np.ndarray) -> Track | None:
        """The face in this frame, seen or predicted, or None when no face is being tracked."""
        if self.kalman is None:
            faces = self.detect(frame)
            if len(faces) == 0:
                return None
            # The nearest face is the widest; it is the rescuer, as in the guide.
            x, y, w, h = faces[np.argmax(faces[:, 2])]
            self.kalman = kalman_filter(np.array([x + w / 2, y + h / 2]))
            self.size, self.missed = float(w), 0
            return Track((int(x), int(y), int(w), int(h)), True)

        predicted = self.kalman.predict()[:2, 0]
        faces = self.detect(frame, self.search_region(predicted, frame.shape))
        if len(faces) == 0:
            self.missed += 1
            if self.missed > MAX_MISSED_FRAMES:
                self.kalman = None
                return None
            centre, seen = predicted, False
        else:
            # Of several faces near the prediction, the one closest to it is the same person.
            centres = faces[:, :2] + faces[:, 2:] / 2
            nearest = int(np.argmin(np.linalg.norm(centres - predicted, axis=1)))
            corrected = self.kalman.correct(centres[nearest].astype(np.float32).reshape(2, 1))
            self.size = (1 - SIZE_SMOOTHING) * self.size + SIZE_SMOOTHING * faces[nearest, 2]
            self.missed = 0
            centre, seen = corrected[:2, 0], True
        half = self.size / 2
        return Track((int(centre[0] - half), int(centre[1] - half), int(self.size), int(self.size)), seen)


def draw(frame: np.ndarray, track: Track | None, fps: float, status: str) -> np.ndarray:
    """The frame with the tracked face boxed (green when seen, orange when predicted), the status and the FPS."""
    image = frame.copy()
    if track is not None:
        x, y, w, h = track.box
        colour = TRACKED_BGR if track.seen else PREDICTED_BGR
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, 3)
        cv2.putText(image, "tracking" if track.seen else "predicted", (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, colour, 2, cv2.LINE_AA)
    for row, text in enumerate([f"FPS: {fps:.1f}", status]):
        if text:
            position = (10, 30 + 32 * row)
            cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return image


class LiveView:
    """Shows frames from a source as fast as they come, in its own thread, with the tracker and the frame rate on
    them, and records what it shows. The mission keeps running in the main thread."""

    def __init__(self, frame_source, record_path: Path | None = None, show: bool = True,
                 status=lambda: "", tracking=lambda: True) -> None:
        """status and tracking are asked at every frame: the text to show, and whether to track yet."""
        self.frame_source = frame_source
        self.record_path = record_path
        self.show = show
        self.status = status
        self.tracking = tracking
        self.tracker = FaceTracker()
        self.fps = 0.0
        self.frames = 0
        self.last = 0.0
        self.record_size = (0, 0)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "LiveView":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(timeout=5)

    def step(self, writer=None) -> np.ndarray | None:
        """Process one frame: track, draw, show and record it. Returns the image shown."""
        frame = self.frame_source()
        if frame is None:
            return None
        now = time.perf_counter()
        if self.frames:
            rate = 1.0 / max(now - self.last, 1e-6)
            self.fps = rate if self.frames == 1 else (1 - FPS_SMOOTHING) * self.fps + FPS_SMOOTHING * rate
        self.last = now
        self.frames += 1
        track = self.tracker.update(frame) if self.tracking() else None
        image = draw(frame, track, self.fps, self.status())
        if writer is not None:
            writer.write(cv2.resize(image, self.record_size))
        if self.show:
            cv2.imshow("SkyLead", image)
            cv2.waitKey(1)
        return image

    def _run(self) -> None:
        writer = None
        try:
            while not self.stopping.is_set():
                if writer is None and self.record_path is not None:
                    frame = self.frame_source()
                    if frame is not None:
                        self.record_size = (frame.shape[1], frame.shape[0])
                        self.record_path.parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS,
                                                 self.record_size)
                if self.step(writer) is None:
                    time.sleep(0.01)
        finally:
            if writer is not None:
                writer.release()
            if self.show:
                cv2.destroyWindow("SkyLead")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="also save the video to tracker.mp4")
    args = parser.parse_args()

    camera = cv2.VideoCapture(0)

    def webcam_frame():
        ok, frame = camera.read()
        return frame if ok else None

    view = LiveView(webcam_frame, show=False)
    writer = None
    try:
        while True:
            image = view.step(writer)
            if image is None:
                raise RuntimeError("No image from the webcam")
            if args.record and writer is None:
                view.record_size = (image.shape[1], image.shape[0])
                writer = cv2.VideoWriter("tracker.mp4", cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, view.record_size)
            cv2.imshow("SkyLead", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
