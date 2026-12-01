"""Security block: the team shows SOS in Morse on printed cards, and the mission only starts if the order is right.

Each card is white inside a thick black frame, with black shapes: S is three circles (dots), O is three bars (dashes), OK is one big circle that
closes the code, and RESET is a cross that forgets what has been shown. The code is S, O, S, OK.

Detection uses only classical image processing (course themes 3-5): grey levels and Gaussian smoothing, a threshold
relative to the white around each shape, opening and closing, and connected components, each classified as a circle,
a bar or a cross by the shape of its bounding box. Counting shapes does not depend on the card's distance or a small
tilt, which template matching would.

Run on its own:
  python security_check.py --cards DIR     write the four cards to print (A4 landscape, 300 dpi)
  python security_check.py --image PHOTO   save every step of the detection next to the photo
  python security_check.py --webcam        read cards live from the laptop's camera, with the FPS on screen
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from guide import TEAM_HEADING_DEG
from image_io import read_image, write_image

S, O, OK, RESET = "S", "O", "OK", "RESET"
# SOS in Morse, then OK so that the decoder holds four patterns, as the project brief asks.
KEY = (S, O, S, OK)

# Printed cards: A4 landscape at 300 dpi.
CARD_MM = (297, 210)
CARD_PX_PER_MM = 300 / 25.4
# A black frame isolates the white inside from whatever is behind the card: without it, paper next to the bright
# floor or a white wall became one region that was no longer card-shaped. It starts 10 mm in, clear of the margin
# printers leave blank.
FRAME_MARGIN_MM, FRAME_MM = 10, 15
# Sizes chosen so the shapes stay apart and over MIN_SHAPE_AREA_PX from 3 m: a 45 mm dot is 14 px wide there
# (fx = 931.5). Every shape keeps 20 mm from its neighbours and about 30 mm from the frame, 9 px from 3 m: with only
# 11 mm, the outer dashes merged with the frame from 2.5 m.
DOT_MM, DOT_GAP_MM = 45, 25
DASH_MM, DASH_GAP_MM = (50, 17), 20
OK_DOT_MM = 90
CROSS_MM = (120, 20)
CAPTION_GREY = 190

# Smoothing before the threshold, as for any derivative or threshold on a noisy camera image (theme 3).
BLUR_PX = 5
# The card's paper is the brightest thing near the team: over this fraction of the photo's 95th percentile. A
# percentile, not the maximum, so one lamp or reflection does not move the threshold (theme 3, contrast adjustment).
PAPER_PERCENTILE = 95
BRIGHT_RATIO = 0.65
# Its shapes are under half the paper's own brightness: printed black is 30-60 grey levels, paper 170-230.
DARK_RATIO = 0.5
# An opening cuts thin bright bridges across the frame, where it is worn or the light glares on it.
OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
# The white inside the frame is 1.54 times wider than tall; seen at an angle it looks narrower or wider. With its
# shapes it fills most of its smallest enclosing rectangle, which turns with the card; the floor or a wall seen in
# pieces does not.
CARD_ASPECT = (1.0, 2.3)
CARD_MIN_FILL = 0.8
# The inside of the frame 3 m away is about 77 x 50 px.
MIN_CARD_AREA_PX = 3000
# Smaller holes are print specks or the light grey caption; a 50 mm dot from 3 m is about 200 px.
MIN_SHAPE_AREA_PX = 100
# A filled circle fills pi/4 = 0.785 of its bounding box, a bar almost all of it, and a cross of two bars about 0.45.
CIRCLE_MAX_ASPECT, CIRCLE_FILL = 1.4, (0.65, 0.9)
BAR_MIN_ASPECT, BAR_MIN_FILL = 2.2, 0.7
CROSS_MAX_ASPECT, CROSS_MAX_FILL = 1.4, 0.6
# Shapes of one card are about the same size and lie on one line.
SAME_SIZE_RATIO = 2.0
LINE_TOLERANCE = 0.6

# A card counts after this many photos in a row show it, so a single misread photo adds nothing; between two cards
# the camera must see none for GAP_PHOTOS, which is how S, O, S counts two S and not one S held up for long.
STABLE_PHOTOS = 3
GAP_PHOTOS = 1
# What has been shown is forgotten after this many photos without a new card, about half a minute on the drone.
FORGET_PHOTOS = 30
# On the drone: photos before giving up, about two minutes, and wrong codes allowed before landing.
MAX_PHOTOS = 120
MAX_ATTEMPTS = 3
# The webcam gives about 30 frames a second, the drone about one photo; feeding the decoder at a pace close to the
# drone's keeps the photo counts above meaningful in both.
WEBCAM_DECODE_S = 0.3


@dataclass
class Shape:
    kind: str
    box: tuple[int, int, int, int]
    area: int

    @property
    def centre(self) -> np.ndarray:
        x, y, w, h = self.box
        return np.array([x + w / 2, y + h / 2])

    @property
    def size(self) -> float:
        return float(max(self.box[2], self.box[3]))


@dataclass
class Reading:
    pattern: str | None
    shapes: list[Shape] = field(default_factory=list)
    steps: dict[str, np.ndarray] = field(default_factory=dict)


def classify(pixels: np.ndarray) -> str | None:
    """A circle, a bar or a cross by how elongated its smallest enclosing rectangle is and how much of it the shape
    fills. The rectangle turns with the shape, so a card held a little askew reads the same: an upright box would make
    a bar turned 12 degrees look half as elongated and much emptier."""
    (_, (w, h), _) = cv2.minAreaRect(pixels.astype(np.float32))
    # The rectangle runs through pixel centres, half a pixel inside the shape on every side.
    w, h = w + 1, h + 1
    aspect = max(w, h) / min(w, h)
    fill = len(pixels) / (w * h)
    if aspect <= CIRCLE_MAX_ASPECT and CIRCLE_FILL[0] <= fill <= CIRCLE_FILL[1]:
        return "circle"
    if aspect >= BAR_MIN_ASPECT and fill >= BAR_MIN_FILL:
        return "bar"
    if aspect <= CROSS_MAX_ASPECT and fill <= CROSS_MAX_FILL:
        return "cross"
    return None


def card_shapes(grey: np.ndarray, card: np.ndarray, box: tuple[int, int, int, int]) -> list[Shape] | None:
    """The shapes printed on one candidate card: the dark holes the paper surrounds. None when it is not a card."""
    x, y, w, h = box
    # A one-pixel margin of background all round, so whatever is not paper and reaches it lies outside the card.
    paper = np.pad(card[y:y + h, x:x + w], 1).astype(np.uint8)
    outside = paper.copy()
    cv2.floodFill(outside, None, (0, 0), 1)
    holes = (outside == 0)[1:-1, 1:-1]
    filled = holes | paper[1:-1, 1:-1].astype(bool)
    rows, columns = np.nonzero(filled)
    (_, (rect_w, rect_h), _) = cv2.minAreaRect(np.column_stack([columns, rows]).astype(np.float32))
    rect_w, rect_h = rect_w + 1, rect_h + 1
    if (not CARD_ASPECT[0] <= max(rect_w, rect_h) / min(rect_w, rect_h) <= CARD_ASPECT[1]
            or len(rows) < CARD_MIN_FILL * rect_w * rect_h):
        return None
    region = grey[y:y + h, x:x + w]
    paper_grey = float(np.median(region[paper[1:-1, 1:-1].astype(bool)]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    shapes = []
    for label in range(1, count):
        hx, hy, hw, hh, area = (int(v) for v in stats[label])
        if area < MIN_SHAPE_AREA_PX:
            continue
        # Printed ink, not a fold or a shadow on the paper.
        if np.median(region[labels == label]) >= DARK_RATIO * paper_grey:
            continue
        rows, columns = np.nonzero(labels == label)
        kind = classify(np.column_stack([columns, rows]))
        if kind is None:
            return None
        shapes.append(Shape(kind, (x + hx, y + hy, hw, hh), area))
    return shapes


def candidate_cards(frame: np.ndarray, keep_steps: bool = False):
    """Bright regions that may be a card, with their bounding boxes, and the images of each step when asked."""
    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (BLUR_PX, BLUR_PX), 0)
    bright = (grey >= BRIGHT_RATIO * np.percentile(grey, PAPER_PERCENTILE)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, OPEN_KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    height, width = grey.shape
    candidates = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        # A card cut by the image border cannot be read whole.
        if area < MIN_CARD_AREA_PX or x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        candidates.append((labels == label, (x, y, w, h)))
    steps = {"1_grey": grey, "2_bright": bright * 255} if keep_steps else {}
    return grey, candidates, steps


def in_a_row(shapes: list[Shape]) -> bool:
    """Three shapes of about the same size on one line, as the dots or dashes of one Morse letter."""
    areas = np.array([shape.area for shape in shapes], float)
    if areas.max() > SAME_SIZE_RATIO * areas.min():
        return False
    centres = np.array([shape.centre for shape in shapes])
    order = np.argsort(centres[:, 0])
    first, last = centres[order[0]], centres[order[-1]]
    direction = (last - first) / max(np.linalg.norm(last - first), 1e-9)
    relative = centres - first
    offsets = np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0])
    return bool(offsets.max() <= LINE_TOLERANCE * np.mean([shape.size for shape in shapes]))


def pattern_of(shapes: list[Shape]) -> str | None:
    circles = [shape for shape in shapes if shape.kind == "circle"]
    bars = [shape for shape in shapes if shape.kind == "bar"]
    crosses = [shape for shape in shapes if shape.kind == "cross"]
    if len(crosses) == 1 and len(shapes) == 1:
        return RESET
    if len(circles) == 3 and len(shapes) == 3 and in_a_row(circles):
        return S
    if len(bars) == 3 and len(shapes) == 3 and in_a_row(bars):
        return O
    if len(circles) == 1 and len(shapes) == 1:
        return OK
    return None


def read_card(frame: np.ndarray, keep_steps: bool = False) -> Reading:
    """The card in view, or None when there is none or its shapes do not make one of the four cards."""
    grey, candidates, steps = candidate_cards(frame, keep_steps)
    if keep_steps:
        steps["3_cards"] = np.zeros_like(grey)
    for card, box in candidates:
        shapes = card_shapes(grey, card, box)
        if shapes is None:
            continue
        if keep_steps:
            steps["3_cards"][card] = 255
        pattern = pattern_of(shapes)
        if pattern is not None:
            return Reading(pattern, shapes, steps)
    return Reading(None, [], steps)


class SequenceDecoder:
    """Remembers up to len(key) cards in the order shown, and opens or blocks once it has them all."""

    def __init__(self, key: tuple[str, ...] = KEY) -> None:
        self.key = tuple(key)
        self.memory: list[str] = []
        self.candidate: str | None = None
        self.repeats = 0
        self.blanks = GAP_PHOTOS
        self.idle = 0

    def forget(self) -> None:
        self.memory.clear()
        self.idle = 0

    def update(self, pattern: str | None) -> str:
        """Feed the card read in one photo; returns what happened: waiting, added, reset, forgotten, open or blocked."""
        self.idle += 1
        if pattern is None:
            self.blanks += 1
            self.candidate, self.repeats = None, 0
            if self.memory and self.idle >= FORGET_PHOTOS:
                self.forget()
                return "forgotten"
            return "waiting"
        self.repeats = self.repeats + 1 if pattern == self.candidate else 1
        self.candidate = pattern
        # Accepted once it is steady, and only if the card before it was taken away first.
        if self.repeats < STABLE_PHOTOS or self.blanks < GAP_PHOTOS:
            return "waiting"
        self.blanks = 0
        self.idle = 0
        if pattern == RESET:
            self.forget()
            return "reset"
        self.memory.append(pattern)
        if len(self.memory) < len(self.key):
            return "added"
        # Judged only with the whole code in: stopping at the first wrong card would tell which one it was.
        correct = tuple(self.memory) == self.key
        self.forget()
        return "open" if correct else "blocked"


def draw(frame: np.ndarray, reading: Reading, decoder: SequenceDecoder, status: str, fps: float | None = None) -> np.ndarray:
    """The photo with each shape boxed by kind, the card read and the code so far."""
    image = frame.copy()
    colours = {"circle": (0, 160, 0), "bar": (200, 100, 0), "cross": (0, 0, 200)}
    for shape in reading.shapes:
        x, y, w, h = shape.box
        cv2.rectangle(image, (x, y), (x + w, y + h), colours[shape.kind], 2)
    shown = " ".join(decoder.memory) or "-"
    lines = [f"card: {reading.pattern or '-'}", f"code: {shown}", f"status: {status}"]
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    for row, text in enumerate(lines):
        cv2.putText(image, text, (10, 30 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, (10, 30 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


class SecurityGate:
    """The security block of the mission: after take-off, face the team, read their cards and only go on with the
    right code (docs/mission.md)."""

    def __init__(self, take_photo) -> None:
        self.take_photo = take_photo
        self.decoder = SequenceDecoder()

    def run(self, explorer) -> bool:
        """Whether the team showed the right code; the drone ends facing the way it took off when it did."""
        explorer.turn(TEAM_HEADING_DEG - explorer.yaw_deg)
        explorer.log.note("security", f"facing the team at yaw {explorer.yaw_deg:.0f}: waiting for the cards",
                          yaw_deg=explorer.yaw_deg)
        wrong = 0
        for photo_number in range(1, MAX_PHOTOS + 1):
            photo = self.take_photo()
            reading = read_card(photo)
            status = self.decoder.update(reading.pattern)
            write_image(explorer.output_dir / f"0_security_{photo_number:03d}.png", draw(photo, reading, self.decoder, status))
            if status != "waiting":
                explorer.log.note("security", f"photo {photo_number}: card {reading.pattern}, {status}; code so far "
                                  f"{' '.join(self.decoder.memory) or '-'}", card=reading.pattern, status=status,
                                  memory=list(self.decoder.memory))
            if status == "open":
                explorer.turn(-explorer.yaw_deg)
                return True
            if status == "blocked":
                wrong += 1
                if wrong >= MAX_ATTEMPTS:
                    explorer.log.note("security", f"{MAX_ATTEMPTS} wrong codes: access denied")
                    return False
            # The Tello lands by itself after 15 s without a command; this one only answers ok.
            explorer.drone.send("command")
        explorer.log.note("security", f"no right code in {MAX_PHOTOS} photos: access denied")
        return False


def make_card(pattern: str) -> np.ndarray:
    """One printable card: black shapes centred on white inside a black frame, with a light grey caption the
    detector ignores."""
    width, height = (round(mm * CARD_PX_PER_MM) for mm in CARD_MM)
    card = np.full((height, width, 3), 255, np.uint8)
    px = lambda mm: round(mm * CARD_PX_PER_MM)
    outer, inner = px(FRAME_MARGIN_MM), px(FRAME_MARGIN_MM + FRAME_MM)
    cv2.rectangle(card, (outer, outer), (width - outer, height - outer), (0, 0, 0), -1)
    cv2.rectangle(card, (inner, inner), (width - inner, height - inner), (255, 255, 255), -1)
    centre = np.array([width / 2, height / 2])
    if pattern == S:
        step = px(DOT_MM + DOT_GAP_MM)
        for k in (-1, 0, 1):
            cv2.circle(card, (round(centre[0] + k * step), round(centre[1])), px(DOT_MM / 2), (0, 0, 0), -1)
    elif pattern == O:
        dash_w, dash_h = px(DASH_MM[0]), px(DASH_MM[1])
        step = px(DASH_MM[0] + DASH_GAP_MM)
        for k in (-1, 0, 1):
            x = round(centre[0] + k * step - dash_w / 2)
            cv2.rectangle(card, (x, round(centre[1] - dash_h / 2)), (x + dash_w, round(centre[1] + dash_h / 2)), (0, 0, 0), -1)
    elif pattern == OK:
        cv2.circle(card, (round(centre[0]), round(centre[1])), px(OK_DOT_MM / 2), (0, 0, 0), -1)
    elif pattern == RESET:
        length, thickness = px(CROSS_MM[0]), px(CROSS_MM[1])
        half = length / (2 * np.sqrt(2))
        for sign in (1, -1):
            start = (round(centre[0] - half), round(centre[1] - sign * half))
            end = (round(centre[0] + half), round(centre[1] + sign * half))
            cv2.line(card, start, end, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(card, pattern, (inner + px(5), height - inner - px(5)), cv2.FONT_HERSHEY_SIMPLEX, 2, (CAPTION_GREY,) * 3, 4,
                cv2.LINE_AA)
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cards", metavar="DIR", type=Path, help="write the four cards to print")
    mode.add_argument("--image", metavar="PHOTO", type=Path, help="save every detection step next to the photo")
    mode.add_argument("--webcam", action="store_true", help="read cards live from the laptop's camera")
    args = parser.parse_args()

    if args.cards:
        args.cards.mkdir(parents=True, exist_ok=True)
        for pattern in (S, O, OK, RESET):
            write_image(args.cards / f"card_{pattern}.png", make_card(pattern))
        print(f"Saved the cards to {args.cards}/: print them on A4, landscape, at 100 %")
    elif args.image:
        photo = read_image(args.image)
        reading = read_card(photo, keep_steps=True)
        for name, step in reading.steps.items():
            write_image(args.image.with_name(f"{args.image.stem}_{name}.png"), step)
        write_image(args.image.with_name(f"{args.image.stem}_4_shapes.png"), draw(photo, reading, SequenceDecoder(), "-"))
        print(f"card {reading.pattern}: {[shape.kind for shape in reading.shapes]}")
    else:
        camera = cv2.VideoCapture(0)
        decoder, status, fps, last = SequenceDecoder(), "waiting", 0.0, time.perf_counter()
        last_decoded = 0.0
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("No image from the webcam")
            reading = read_card(frame)
            now = time.perf_counter()
            if now - last_decoded >= WEBCAM_DECODE_S:
                status, last_decoded = decoder.update(reading.pattern), now
            # Smoothed so the number on screen can be read.
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
            last = now
            cv2.imshow("security", draw(frame, reading, decoder, status, fps))
            if status in ("open", "blocked"):
                print(status)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
