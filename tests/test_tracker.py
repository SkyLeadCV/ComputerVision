import numpy as np
import pytest

import tracker
from security_check import O, OK, S, SecurityGate
from test_exploration import synthetic_mission
from test_security_check import code, shown_cards
from tracker import FaceTracker, LiveView, find_faces

FRAME = np.zeros((720, 960, 3), np.uint8)


class MovingFace:
    """A face detector that sees one 100 px face moving 8 px right per frame, except on the frames listed as hidden,
    and records the region it was asked to search."""

    def __init__(self, hidden=()):
        self.frame = 0
        self.hidden = set(hidden)
        self.regions = []

    def x(self, frame):
        return 200 + 8 * frame

    def __call__(self, frame, region=None):
        self.regions.append(region)
        x = self.x(self.frame)
        self.frame += 1
        if self.frame - 1 in self.hidden:
            return np.empty((0, 4), int)
        face = np.array([[x, 300, 100, 100]])
        if region is not None:
            rx, ry, rw, rh = region
            # A face outside the region is not found there.
            if not (rx <= x and x + 100 <= rx + rw and ry <= 300 and 400 <= ry + rh):
                return np.empty((0, 4), int)
        return face


def test_the_box_follows_a_moving_face():
    detector = MovingFace()
    face_tracker = FaceTracker(detector)
    tracks = [face_tracker.update(FRAME) for _ in range(20)]
    assert all(track.seen for track in tracks)
    # After a few frames the filter has learned the velocity and the box sits on the face.
    assert abs(tracks[-1].box[0] - detector.x(19)) <= 4


def test_once_found_the_face_is_searched_only_near_it():
    detector = MovingFace()
    face_tracker = FaceTracker(detector)
    for _ in range(5):
        face_tracker.update(FRAME)
    assert detector.regions[0] is None
    x, y, w, h = detector.regions[-1]
    assert w < FRAME.shape[1] and h < FRAME.shape[0]


def test_a_hidden_face_is_predicted_along_its_path():
    detector = MovingFace(hidden=range(15, 20))
    face_tracker = FaceTracker(detector)
    tracks = [face_tracker.update(FRAME) for _ in range(20)]
    hidden = tracks[15:]
    assert not any(track.seen for track in hidden)
    # The box keeps moving right at the face's speed while it is not seen.
    assert hidden[-1].box[0] > hidden[0].box[0]
    assert abs(hidden[-1].box[0] - detector.x(19)) <= 15


def test_a_face_hidden_too_long_is_lost_and_searched_everywhere():
    detector = MovingFace(hidden=range(5, 5 + tracker.MAX_MISSED_FRAMES + 2))
    face_tracker = FaceTracker(detector)
    tracks = [face_tracker.update(FRAME) for _ in range(5 + tracker.MAX_MISSED_FRAMES + 2)]
    assert tracks[-1] is None
    face_tracker.update(FRAME)
    assert detector.regions[-1] is None


def test_of_two_faces_the_one_near_the_prediction_is_kept():
    faces = iter([np.array([[400, 300, 100, 100]])] + [np.array([[100, 300, 120, 120], [404, 300, 100, 100]])] * 3)
    face_tracker = FaceTracker(lambda frame, region=None: next(faces))
    tracks = [face_tracker.update(FRAME) for _ in range(4)]
    # The other face is wider, so it would win a fresh search, but it is far from where this one was.
    assert all(abs(track.box[0] - 400) <= 10 for track in tracks)


def test_no_face_on_a_plain_frame():
    assert find_faces(np.full((720, 960, 3), 128, np.uint8)).shape == (0, 4)


def test_the_live_view_shows_the_frame_rate_and_tracks_only_when_asked():
    detector = MovingFace()
    view = LiveView(lambda: FRAME, show=False, tracking=lambda: False)
    view.tracker = FaceTracker(detector)
    for _ in range(3):
        image = view.step()
    assert image.shape == FRAME.shape and view.fps > 0
    assert detector.frame == 0
    view.tracking = lambda: True
    view.step()
    assert detector.frame == 1


def test_the_mission_unlocks_only_with_the_right_code(camera_matrix, output_dirs, monkeypatch):
    drone, _, exploration = synthetic_mission(camera_matrix, monkeypatch)
    assert exploration.unlocked
    for cards, unlocked in (((S, O, S, OK), True), ((O, S, O, OK), False)):
        drone, _, exploration = synthetic_mission(camera_matrix, monkeypatch)
        take_photo, _ = shown_cards(drone, code(*cards))
        exploration.gate = SecurityGate(take_photo)
        exploration.unlocked = False
        exploration.run("test")
        assert exploration.unlocked is unlocked
