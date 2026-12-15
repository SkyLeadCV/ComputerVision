import json

import cv2
import numpy as np
import pytest

import security_check as sc
from security_check import O, OK, RESET, S, SecurityGate, SequenceDecoder, make_card, read_card
from test_exploration import recorded_messages, synthetic_mission

FX = 931.5
# The classroom's green-grey wall behind the team, as the Tello sees it.
WALL_BGR = (140, 165, 150)


def scene(pattern: str | None, distance_cm: float = 150.0, angle_deg: float = 8.0, tilt: float = 0.05) -> np.ndarray:
    """A 960 x 720 photo of the wall with the card held up, turned and seen a little at an angle, then blurred and
    compressed as the drone's video is."""
    rng = np.random.default_rng(0)
    photo = np.clip(np.full((720, 960, 3), WALL_BGR, float) + rng.normal(0, 6, (720, 960, 3)), 0, 255).astype(np.uint8)
    if pattern is not None:
        card = make_card(pattern)
        h, w = card.shape[:2]
        scale = FX * sc.CARD_MM[0] / 10 / distance_cm / w
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        a = np.radians(angle_deg)
        points = ((corners - [w / 2, h / 2]) * scale) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        points[:, 0] *= [1 - tilt, 1 + tilt, 1 + tilt, 1 - tilt]
        transform = cv2.getPerspectiveTransform(corners, np.float32(points + [480, 360]))
        warped = cv2.warpPerspective(card, transform, (960, 720), flags=cv2.INTER_AREA)
        inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), transform, (960, 720)) > 0
        # Paper under the lamps is not pure white.
        photo[inside] = (warped[inside] * 0.85).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)
    return cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


@pytest.mark.parametrize("pattern", [S, O, OK, RESET])
@pytest.mark.parametrize("distance_cm", [100, 200, 250])
def test_each_card_is_read(pattern, distance_cm):
    assert read_card(scene(pattern, distance_cm)).pattern == pattern


def test_the_wall_alone_is_no_card():
    assert read_card(scene(None)).pattern is None


def test_a_card_cut_by_the_image_border_is_not_read():
    photo = scene(S, distance_cm=100)
    # Shift it so its left part leaves the photo.
    shifted = np.roll(photo, -430, axis=1)
    shifted[:, -430:] = WALL_BGR
    assert read_card(shifted).pattern is None


def feed(decoder: SequenceDecoder, *cards: str | None) -> list[str]:
    """Each card held up for STABLE_PHOTOS photos, with a photo of nothing before it."""
    statuses = []
    for card in cards:
        statuses.append(decoder.update(None))
        statuses.extend(decoder.update(card) for _ in range(sc.STABLE_PHOTOS))
    return statuses


def test_the_right_code_opens():
    assert feed(SequenceDecoder(), S, O, S, OK)[-1] == "open"


def test_a_wrong_order_blocks_and_is_forgotten():
    decoder = SequenceDecoder()
    assert feed(decoder, S, S, O, OK)[-1] == "blocked"
    assert decoder.memory == []
    # A blocked code does not stop a right one shown after it.
    assert feed(decoder, S, O, S, OK)[-1] == "open"


def test_reset_forgets_what_was_shown():
    decoder = SequenceDecoder()
    feed(decoder, S, O)
    assert feed(decoder, RESET)[-1] == "reset" and decoder.memory == []
    assert feed(decoder, S, O, S, OK)[-1] == "open"


def test_a_card_held_up_long_counts_once():
    decoder = SequenceDecoder()
    for _ in range(10):
        decoder.update(S)
    assert decoder.memory == [S]


def test_a_single_misread_photo_adds_nothing():
    decoder = SequenceDecoder()
    decoder.update(None)
    decoder.update(O)
    decoder.update(None)
    assert decoder.memory == []


def test_what_was_shown_is_forgotten_after_a_while():
    decoder = SequenceDecoder()
    feed(decoder, S, O)
    statuses = [decoder.update(None) for _ in range(sc.FORGET_PHOTOS)]
    assert "forgotten" in statuses and decoder.memory == []


def shown_cards(drone, cards):
    """The photos the team shows the drone, recording the drone's yaw and height when each is taken."""
    photos = {card: scene(card) for card in set(cards)}
    seen = []

    def take_photo():
        seen.append((drone.yaw_deg, drone.height_cm))
        return photos[cards[min(len(seen), len(cards)) - 1]]
    return take_photo, seen


def code(*cards):
    """The photos of a team showing these cards one after another, with nothing in view between them."""
    photos = []
    for card in cards:
        photos += [None] + [card] * sc.STABLE_PHOTOS
    return photos


def test_the_mission_starts_after_the_right_code(camera_matrix, output_dirs, monkeypatch):
    drone, map_link, exploration = synthetic_mission(camera_matrix, monkeypatch)
    take_photo, seen = shown_cards(drone, code(S, O, S, OK))
    exploration.gate = SecurityGate(take_photo)
    assert exploration.run("test").startswith("back_at_start")

    # Facing the team behind the pad while reading, then explored as usual.
    assert len(seen) == len(code(S, O, S, OK)) and all(abs(abs(yaw) - 180) <= 1 for yaw, _ in seen)
    observations = [m for m in recorded_messages(map_link) if m["type"] == "observation"]
    assert observations and observations[0]["pose"]["yaw_deg"] == 0.0


def test_a_wrong_code_lands_the_drone(camera_matrix, output_dirs, monkeypatch):
    drone, map_link, exploration = synthetic_mission(camera_matrix, monkeypatch)
    # The right code shown afterwards no longer counts: the drone is already landing.
    take_photo, _ = shown_cards(drone, code(O, S, O, OK, S, O, S, OK))
    exploration.gate = SecurityGate(take_photo)
    assert exploration.run("test").startswith("access_denied")

    assert drone.height_cm == 0
    messages = recorded_messages(map_link)
    assert not any(m["type"] == "observation" for m in messages)
    assert messages[-1]["reason"] == "access_denied"
    lines = (output_dirs / "flights" / "test" / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum(json.loads(line).get("status") == "blocked" for line in lines) == 1
