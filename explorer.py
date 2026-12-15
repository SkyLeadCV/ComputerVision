"""Explore the classroom: build a 2D grid of what the drone sees, stream it to the map and fly back to take-off.

At each stop the drone takes three photos (left, ahead, right), adds them to the grid and picks the
next move on the grid: right only when a whole step is clear there, otherwise ahead, otherwise left,
always towards floor it has not seen yet. A fresh photo confirms the move before it flies. When no
reachable floor is left unseen, it returns to the take-off pad along an A* path over seen floor and, if it
found a victim, guides the rescuer there (guide.py).

Every decision goes to flights/<session>/decisions.jsonl with the numbers behind it, and in words to the terminal.

Run with --synthetic it flies a stand-in drone inside the measured classroom (docs/classroom.md),
seeing by casting rays instead of taking photos, so the logic can be checked without a drone.
"""

import argparse
import heapq
import json
import math
import socket
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detect_rescuer import FACE_BOX_WIDTH_CM, Rescuer, find_rescuer
from drone_interface import DroneInterface, TelloDrone, UnityDrone
from find_free_space import (
    DRONE_RADIUS_CM, MAX_FORWARD_CM, MAX_RANGE_CM, MIN_FORWARD_CM, RAY_STEP_CM, SAFETY_MARGIN_CM, STEP_LIMIT_CM,
    STOP_OBSTACLE, STOP_RANGE, SWEEP_STEP_DEG, allowed_distances, drone_safe_area, free_polygon_from_drone,
)
from free_space_fast import FreeSpace, analyze_frame
from guide import CLIMB_CM, Guide, land
from security_check import SecurityGate
from tracker import LiveView
from image_io import write_image
from victim_detection import Victim, VictimDetector

CALIBRATION_FILE = Path("calibration/camera_calibration.npz")
FLIGHTS_DIR = Path("flights")
OUTPUT_DIR = Path("explorer")
MAP_PORT = 5005

# The same size as the map's voxels, so the brain and Unity carve the room at the same resolution.
CELL_CM = 10.0
# 12 x 12 m around take-off: the grid must not depend on the room it explores, and this holds any classroom.
GRID_HALF_SIZE_CM = 600.0
UNKNOWN, FREE, OBSTACLE = 0, 1, 2

# Just under the 54.5 degree field of view, so the three photos of a stop leave no gap between them.
SWEEP_TURN_DEG = 54
# The next photo on each side, so that five photos cover about 270 degrees when the usual three found no tile.
WIDE_TURN_DEG = 2 * SWEEP_TURN_DEG
# Candidate headings for the next move, relative to the heading the stop started with.
HEADING_STEP_DEG = 5
MAX_HEADING_DEG = 80
# Headings beyond this from straight ahead count as a turn to the right or to the left.
SIDE_SECTOR_DEG = 30
# Less new floor than one 60 cm tile is not worth a stop; it also ignores stray unknown cells along walls.
MIN_NEW_CELLS = 36
# Rays of the "what would a photo from here see" estimate. It only needs to count cells roughly,
# and it runs for every candidate heading and frontier spot.
NEW_AREA_RAY_STEP_DEG = 2.5
# A safety cap: the measured classroom takes about 15 stops, so reaching this means the planner is looping.
MAX_STOPS = 100
# The map is complete after this many stops in a row that add less than MIN_NEW_CELLS of seen floor (docs/mission.md).
# Near walls the photos often show no whole tile, so floor there stays unmeasured and the planner could chase it for
# ever. Three stops leave room for one whose photos all happen to miss a tile.
STOPS_WITHOUT_NEW_FLOOR = 3
MAX_CONFIRMATIONS = 3
# A move or frontier target ending within one 60 cm tile of an earlier stop is skipped: that spot was already
# swept, and returning to it only makes the drone shuttle between two stops.
REVISIT_CM = 60.0
FRONTIER_HEADINGS_DEG = range(0, 360, 45)
# The routes back, home and to the victim, keep to the trail, which the drone has flown without touching anything.
# The shortest route hugs the edge of the safe area, only 24 cm from what the photos saw, and the drone's position is
# only as good as its dead reckoning. A cell off the trail costs this much more, so the route only leaves the trail for
# a shortcut at least this many times shorter.
OFF_TRAIL_COST = 3.0
# Off the trail, closer than this to a seen obstacle is avoided unless there is no other way: the photos see where
# things meet the floor, and a table top reaches out past its legs at about the flight height.
KEEP_CLEAR_CM = 50.0
NEAR_OBSTACLE_COST = 10.0
# The Tello needs some margin to land and to fly back; below this it returns to take-off at once.
LOW_BATTERY_PCT = 20

# Rough Tello speeds, only used to time the synthetic flight so its recording replays at a real pace.
SYNTHETIC_FORWARD_SPEED_CM_S = 50.0
SYNTHETIC_YAW_SPEED_DEG_S = 90.0
SYNTHETIC_PHOTO_TIME_S = 1.0
# The simulator's take-off height (docs/simulator.md).
SYNTHETIC_HEIGHT_CM = 80.0
# The Tello's camera looks down this much from its body (docs/simulator.md, measured on the tiles in the first
# flight's photo), which brings the blind zone to about 1.25 m instead of the 2 m of a level camera.
CAMERA_TILT_DEG = 11.0
# docs/classroom.md: free floor of the measured classroom and the take-off pad, in the room frame.
CLASSROOM_FLOOR_CM = [(0, 0), (120, 0), (120, 310), (370, 310), (370, 0), (460, 0), (460, 560), (0, 560)]
CLASSROOM_TAKEOFF_CM = (60, 60)
# Where the simulator places its victim (ClassroomLayout.Victim, room frame): the footprint's centre and the heading
# its length points along. It sits at the dead end of the right arm, back against the bottom wall and legs out up the
# arm, which covers about 100 x 45 cm of floor.
CLASSROOM_VICTIMS = [((415.0, 55.0), 0.0)]
VICTIM_BODY_CM = (100.0, 45.0)
# Where the rescuer waits while the drone explores, in the room frame: behind the take-off pad, out of the camera's view.
CLASSROOM_RESCUER_CM = (60.0, 20.0)
# The synthetic rescuer walks to stand this far in front of the camera, at most SYNTHETIC_RESCUER_WALK_CM in the
# second a photo takes: a careful walk, half a normal pace.
SYNTHETIC_RESCUER_FOLLOW_CM = 100.0
SYNTHETIC_RESCUER_WALK_CM = 60.0
# Where Viola-Jones finds the face from the guiding height: closer, it leaves the top of the view; farther, its
# box is under MIN_FACE_PX.
SYNTHETIC_FACE_RANGE_CM = (50.0, 400.0)
# YOLO found every class victim up to 3 m away; the synthetic drone sees them a little further, as the simulator would.
SYNTHETIC_VICTIM_RANGE_CM = 400.0
SYNTHETIC_VICTIM_CONFIDENCE = 0.9
# docs/protocol.md: a detection closer than this to a known victim is the same one.
SAME_VICTIM_CM = 300.0

TOP_VIEW_PX_PER_CELL = 4
UNKNOWN_BGR = (150, 150, 150)
GIVEN_UP_BGR = (110, 110, 110)
FREE_BGR = (255, 255, 255)
SAFE_BGR = (200, 240, 200)
OBSTACLE_BGR = (0, 0, 0)
TRAIL_BGR = (255, 120, 0)
DRONE_BGR = (0, 0, 255)
CHOICE_BGR = (0, 170, 0)
ROOM_BGR = (0, 140, 255)
VICTIM_BGR = (0, 0, 200)


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def direction(heading_deg: float) -> np.ndarray:
    """Unit vector of a heading measured clockwise from +y, as yaw_deg is defined in docs/protocol.md."""
    radians = math.radians(heading_deg)
    return np.array([math.sin(radians), math.cos(radians)])


def camera_fov(camera_matrix: np.ndarray, size: tuple[int, int] = (960, 720)) -> dict[str, float]:
    """Field of view on each side of the optical axis, from the calibrated intrinsics."""
    fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
    width, height = size
    return {
        "left_deg": math.degrees(math.atan(cx / fx)),
        "right_deg": math.degrees(math.atan((width - cx) / fx)),
        "up_deg": math.degrees(math.atan(cy / fy)),
        "down_deg": math.degrees(math.atan((height - cy) / fy)),
    }


def trusted_rays(free_space: FreeSpace) -> dict[str, np.ndarray]:
    """Cut every ray at the trusted range of docs/protocol.md: the blind zone plus one step."""
    limit = free_space.entry_cm + STEP_LIMIT_CM
    cut = free_space.stop_cm > limit
    return {
        "angle_deg": free_space.angle_deg,
        "entry_cm": free_space.entry_cm,
        "stop_cm": np.where(cut, limit, free_space.stop_cm),
        "kind": np.where(cut, STOP_RANGE, free_space.kind),
    }


class Grid:
    """What the drone knows about the floor, in cells of the map frame. Unseen floor counts as blocked."""

    def __init__(self) -> None:
        size = int(2 * GRID_HALF_SIZE_CM / CELL_CM)
        self.cells = np.full((size, size), UNKNOWN, np.uint8)
        self.trail = np.zeros((size, size), bool)
        self.given_up = np.zeros((size, size), bool)

    def index(self, points_cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the rows, columns and in-grid mask of points given as (x, y) in cm."""
        points_cm = np.atleast_2d(points_cm)
        columns = np.floor((points_cm[:, 0] + GRID_HALF_SIZE_CM) / CELL_CM).astype(int)
        rows = np.floor((points_cm[:, 1] + GRID_HALF_SIZE_CM) / CELL_CM).astype(int)
        inside = (rows >= 0) & (rows < self.cells.shape[0]) & (columns >= 0) & (columns < self.cells.shape[1])
        return np.clip(rows, 0, self.cells.shape[0] - 1), np.clip(columns, 0, self.cells.shape[1] - 1), inside

    def centre(self, row: int, column: int) -> np.ndarray:
        return (np.array([column, row]) + 0.5) * CELL_CM - GRID_HALF_SIZE_CM

    def add_observation(self, position: np.ndarray, yaw_deg: float, rays: dict[str, np.ndarray]) -> None:
        for angle, entry, stop, kind in zip(rays["angle_deg"], rays["entry_cm"], rays["stop_cm"], rays["kind"]):
            # The blind zone is clear only if the camera saw floor at the entry (occlusion, as in
            # allowed_distances). A ray stopped at its entry saw something closer, so nothing is known.
            if stop <= entry:
                continue
            unit = direction(yaw_deg + angle)
            rows, columns, inside = self.index(position + np.arange(0.0, stop, CELL_CM / 2)[:, None] * unit)
            rows, columns = rows[inside], columns[inside]
            # Obstacles win over free floor: a cell holding a wall is blocked even if a ray grazed it.
            keep = self.cells[rows, columns] != OBSTACLE
            self.cells[rows[keep], columns[keep]] = FREE
            if kind == STOP_OBSTACLE:
                # stop_cm is the last free floor; the obstacle's foot is one ray step further.
                row, column, inside = self.index(position + (stop + RAY_STEP_CM) * unit)
                if inside[0]:
                    self.cells[row[0], column[0]] = OBSTACLE

    def add_trail(self, start: np.ndarray, end: np.ndarray) -> None:
        """Mark the cells the drone flew through; its own body proves them free."""
        length = np.linalg.norm(end - start)
        points = start + np.linspace(0.0, 1.0, max(2, int(length / (CELL_CM / 2)) + 1))[:, None] * (end - start)
        rows, columns, inside = self.index(points)
        self.trail[rows[inside], columns[inside]] = True
        self.cells[rows[inside], columns[inside]] = FREE

    def safe_area(self) -> np.ndarray:
        """Cells where the drone's centre can be: seen free floor eroded by the drone's radius plus margin."""
        radius = int(math.ceil((DRONE_RADIUS_CM + SAFETY_MARGIN_CM) / CELL_CM))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.erode((self.cells == FREE).astype(np.uint8), disc) > 0

    def passable(self, safe: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Where a path may go: safe cells, the trail, where the drone's centre has already flown without
        hitting anything, and the seen-free floor around the drone, which it may need to cross first."""
        rows, columns, _ = self.index(position)
        radius = int(math.ceil((DRONE_RADIUS_CM + SAFETY_MARGIN_CM) / CELL_CM)) + 1
        near = np.zeros_like(safe)
        cv2.circle(near.view(np.uint8), (int(columns[0]), int(rows[0])), radius, 1, -1)
        return safe | self.trail | (near & (self.cells == FREE))

    def clearance_cm(self) -> np.ndarray:
        """Distance from each cell to the nearest seen obstacle."""
        return cv2.distanceTransform((self.cells != OBSTACLE).astype(np.uint8), cv2.DIST_L2, 5) * CELL_CM

    def route_costs(self) -> np.ndarray:
        """What each cell costs a route back: the trail least, then floor well clear of obstacles."""
        clear = self.clearance_cm() >= KEEP_CLEAR_CM
        return np.where(self.trail, 1.0, np.where(clear, OFF_TRAIL_COST, NEAR_OBSTACLE_COST))

    def comfortable(self, passable: np.ndarray) -> np.ndarray:
        """Where a route back may run straight: the trail, or passable floor well clear of obstacles."""
        return passable & (self.trail | (self.clearance_cm() >= KEEP_CLEAR_CM))

    def clear_distance(self, safe: np.ndarray, position: np.ndarray, heading_deg: float) -> float:
        """How far the drone can fly straight along a heading, up to one step.

        As in allowed_distances, the floor between the drone and the safe area only has to be seen
        free: the photos see the floor in front, so nothing there can hit the drone, while the safety
        margin cannot be checked yet beside a drone that has just seen a narrow wedge ahead of it.
        From the first safe cell on, the path must stay inside the safe area.
        """
        distances = np.arange(0.0, STEP_LIMIT_CM + 1e-9, CELL_CM / 2)
        rows, columns, inside = self.index(position + distances[:, None] * direction(heading_deg))
        free = inside & (self.cells[rows, columns] == FREE)
        in_safe = inside & safe[rows, columns]
        limit = int(np.argmax(~free)) if not free.all() else len(distances)
        if not in_safe[:limit].any():
            return 0.0
        entered = int(np.argmax(in_safe[:limit]))
        leaves = ~in_safe[entered:limit]
        end = entered + (int(np.argmax(leaves)) if leaves.any() else limit - entered)
        return float(distances[end - 1])

    def unseen_in_view(self, position: np.ndarray, heading_deg: float, reach_cm: float, half_fov_deg: float) -> set[tuple[int, int]]:
        """Unknown cells, not yet given up on, that photos from here would cover, stopping at known obstacles."""
        angles = np.arange(-half_fov_deg, half_fov_deg + 1e-9, NEW_AREA_RAY_STEP_DEG)
        distances = np.arange(0.0, reach_cm, CELL_CM / 2)
        unseen = set()
        for angle in angles:
            rows, columns, inside = self.index(position + distances[:, None] * direction(heading_deg + angle))
            values = np.where(inside, self.cells[rows, columns], OBSTACLE)
            end = int(np.argmax(values == OBSTACLE)) if (values == OBSTACLE).any() else len(values)
            rows, columns = rows[:end], columns[:end]
            unknown = (values[:end] == UNKNOWN) & ~self.given_up[rows, columns]
            unseen.update(zip(rows[unknown].tolist(), columns[unknown].tolist()))
        return unseen

    def new_cells(self, position: np.ndarray, heading_deg: float, reach_cm: float, half_fov_deg: float) -> int:
        return len(self.unseen_in_view(position, heading_deg, reach_cm, half_fov_deg))

    def give_up(self, cells: set[tuple[int, int]]) -> None:
        """Stop counting cells a stop's photos covered without seeing them.

        With a 1-2 m blind zone, floor close to a wall in a narrow arm is never seen: from near, the
        wall hides it; from far, it lies beyond the trusted range. Left unknown, it would draw the
        drone back to the same spot forever.
        """
        for row, column in cells:
            if self.cells[row, column] == UNKNOWN:
                self.given_up[row, column] = True


def segment_is_passable(grid: Grid, passable: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    points = start + np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(end - start) / (CELL_CM / 2)) + 1))[:, None] * (end - start)
    rows, columns, inside = grid.index(points[1:])
    return bool(np.all(inside & passable[rows, columns]))


def astar(passable: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
          cell_costs: np.ndarray | None = None) -> list[tuple[int, int]] | None:
    """Cheapest 8-connected path over passable cells: each step costs its length times the cost of the cell it enters,
    1 everywhere without cell_costs, which gives the shortest path. They must be at least 1 for the heuristic to hold."""
    def heuristic(cell: tuple[int, int]) -> float:
        return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    queue = [(heuristic(start), 0.0, start)]
    parents, costs = {start: None}, {start: 0.0}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cell == goal:
            path = [cell]
            while parents[path[-1]] is not None:
                path.append(parents[path[-1]])
            return path[::-1]
        if cost > costs[cell]:
            continue
        for d_row in (-1, 0, 1):
            for d_column in (-1, 0, 1):
                neighbour = (cell[0] + d_row, cell[1] + d_column)
                if neighbour == cell or not (0 <= neighbour[0] < passable.shape[0] and 0 <= neighbour[1] < passable.shape[1]):
                    continue
                if not passable[neighbour]:
                    continue
                new_cost = cost + math.hypot(d_row, d_column) * (1.0 if cell_costs is None else cell_costs[neighbour])
                if new_cost < costs.get(neighbour, math.inf):
                    costs[neighbour], parents[neighbour] = new_cost, cell
                    heapq.heappush(queue, (new_cost + heuristic(neighbour), new_cost, neighbour))
    return None


class MapLink:
    """Records every map message to flights/<session>.jsonl and streams it to Unity when it can.

    The map is not critical (docs/protocol.md): if Unity is down, the flight goes on and the
    connection is retried now and then, re-sending session_start first as the protocol requires.
    """

    RECONNECT_INTERVAL_S = 5.0
    CONNECT_TIMEOUT_S = 1.0

    def __init__(self, session: str, host: str | None) -> None:
        FLIGHTS_DIR.mkdir(exist_ok=True)
        self.path = FLIGHTS_DIR / f"{session}.jsonl"
        self.log = self.path.open("w", encoding="utf-8")
        self.host = host
        self.connection = None
        self.last_attempt = -math.inf
        self.seq = 0
        self.session_start = ""

    def send(self, message_type: str, t: float, **fields) -> None:
        line = json.dumps({"type": message_type, "seq": self.seq, "t": round(t, 2), **fields}) + "\n"
        self.seq += 1
        if message_type == "session_start":
            self.session_start = line
        self.log.write(line)
        self.log.flush()
        if self.host:
            self._stream(line)

    def _stream(self, line: str) -> None:
        if self.connection is None:
            if time.monotonic() - self.last_attempt < self.RECONNECT_INTERVAL_S:
                return
            self.last_attempt = time.monotonic()
            try:
                self.connection = socket.create_connection((self.host, MAP_PORT), timeout=self.CONNECT_TIMEOUT_S)
                if line != self.session_start:
                    self.connection.sendall(self.session_start.encode("utf-8"))
            except OSError:
                self.connection = None
                return
        try:
            self.connection.sendall(line.encode("utf-8"))
        except OSError:
            self.connection.close()
            self.connection = None

    def close(self) -> None:
        self.log.close()
        if self.connection is not None:
            self.connection.close()


def victim_body(centre: np.ndarray, heading_deg: float) -> np.ndarray:
    """The four floor corners of a victim's footprint centred at centre, its length along heading_deg."""
    length, width = VICTIM_BODY_CM
    along, across = direction(heading_deg) * length / 2, direction(heading_deg + 90.0) * width / 2
    return np.array([centre - along - across, centre + along - across, centre + along + across, centre - along + across])


def nearest_point(polygon: np.ndarray, point: np.ndarray) -> np.ndarray:
    """The point of a polygon's outline nearest to point."""
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edges = ends - starts
    t = np.clip(np.einsum("ij,ij->i", point - starts, edges) / np.einsum("ij,ij->i", edges, edges), 0.0, 1.0)
    candidates = starts + t[:, None] * edges
    return candidates[np.argmin(np.linalg.norm(candidates - point, axis=1))]


def plain(value):
    """numpy values as plain Python ones, for JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


class DecisionLog:
    """Why the drone did what it did: one JSON line per decision with every number it was based on, in
    flights/<session>/decisions.jsonl, and the same decision in words on the terminal."""

    def __init__(self, path: Path | None, clock) -> None:
        self.clock = clock
        self.file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("w", encoding="utf-8")

    def note(self, event: str, text: str, **data) -> None:
        t = round(float(self.clock()), 2)
        print(f"[{t:7.1f} s] {event:<9} {text}")
        if self.file is not None:
            self.file.write(json.dumps({"t": t, "event": event, "text": text, **data}, default=plain) + "\n")
            # A crash or Ctrl+C must not lose the last decisions, which are the ones that explain it.
            self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


class FlightRecorder:
    """A drone that also keeps what the map never gets: every photo, and every command with its reply and the
    drone's state, in one folder per flight, to see afterwards why the drone did what it did."""

    def __init__(self, drone: DroneInterface, folder: Path, clock) -> None:
        self.drone, self.folder, self.clock = drone, folder, clock
        folder.mkdir(parents=True, exist_ok=True)
        self.log = (folder / "commands.log").open("w", encoding="utf-8")
        self.photos = 0

    def send(self, command: str) -> str:
        try:
            reply = self.drone.send(command)
        except Exception as error:
            self.write(f"{command:12} -> {type(error).__name__}: {error}")
            raise
        self.write(f"{command:12} -> {reply:24} {self.drone.get_state()}")
        return reply

    def take_photo(self) -> np.ndarray:
        photo = self.drone.take_photo()
        self.photos += 1
        # PNG keeps the frame exactly as the explorer analysed it: a JPEG's small losses move the tile edges enough to
        # change the analysis when the photos are run again offline.
        name = f"photo_{self.photos:03d}.png"
        write_image(self.folder / name, photo)
        self.write(name)
        return photo

    def get_state(self) -> dict:
        return self.drone.get_state()

    def close(self) -> None:
        try:
            self.drone.close()
        finally:
            self.log.close()

    def write(self, line: str) -> None:
        self.log.write(f"{self.clock():8.1f} s  {line}\n")
        # A crash or Ctrl+C must not lose the last lines, which are the ones that explain it.
        self.log.flush()


class Eyes:
    """Free space and victims from one photo.

    A photo without a reference tile still places its victims on the last floor measured: turning on the spot and
    flying at the same height change neither the camera's tilt nor its height, so that floor holds.
    """

    def __init__(self, camera_matrix: np.ndarray, detector: VictimDetector) -> None:
        self.camera_matrix, self.detector = camera_matrix, detector
        self.floor: tuple[np.ndarray, float] | None = None

    def look(self, photo: np.ndarray) -> tuple[FreeSpace | None, list[Victim]]:
        free_space = analyze_frame(photo, self.camera_matrix)
        if free_space is not None:
            self.floor = (free_space.floor_normal, free_space.camera_height_cm)
        victims = self.detector.find_victims(photo, *self.floor) if self.floor is not None else []
        return free_space, victims


class SyntheticDrone(DroneInterface):
    """A stand-in for the simulator inside the measured classroom: exact moves, and rays instead of photos."""

    def __init__(self, camera_matrix: np.ndarray) -> None:
        super().__init__()
        floor = np.array(CLASSROOM_FLOOR_CM, float) - CLASSROOM_TAKEOFF_CM
        self.floor_contour = floor.astype(np.float32).reshape(-1, 1, 2)
        self.bodies = [victim_body(np.array(centre) - CLASSROOM_TAKEOFF_CM, heading) for centre, heading in CLASSROOM_VICTIMS]
        self.segments = np.concatenate([np.stack([outline, np.roll(outline, -1, axis=0)], axis=1)
                                        for outline in [floor, *self.bodies]])
        self.camera_matrix = camera_matrix
        self.fov = camera_fov(camera_matrix)
        self.position = np.zeros(2)
        self.yaw_deg = 0.0
        self.height_cm = 0.0
        self.clock_s = 0.0
        self.rescuer = np.array(CLASSROOM_RESCUER_CM) - CLASSROOM_TAKEOFF_CM
        self.following = False

    def _send(self, command: str, timeout_s: int | None = None) -> str:
        # Moves end at once here, so there is nothing to time out.
        name, _, value = command.partition(" ")
        if name in ("command", "streamon"):
            return "ok"
        if name in ("takeoff", "land"):
            self.height_cm = SYNTHETIC_HEIGHT_CM if name == "takeoff" else 0.0
            return "ok"
        amount = float(value)
        if name in ("cw", "ccw"):
            self.yaw_deg = wrap_deg(self.yaw_deg + (amount if name == "cw" else -amount))
            self.clock_s += amount / SYNTHETIC_YAW_SPEED_DEG_S
            return "ok"
        if name in ("up", "down"):
            self.height_cm += amount if name == "up" else -amount
            self.clock_s += amount / SYNTHETIC_FORWARD_SPEED_CM_S
            return "ok"
        if name in ("forward", "back"):
            self.clock_s += amount / SYNTHETIC_FORWARD_SPEED_CM_S
            unit = direction(self.yaw_deg) * (1.0 if name == "forward" else -1.0)
            for distance in np.arange(1.0, amount + 1e-9, 1.0):
                if self.clearance(self.position + distance * unit) < DRONE_RADIUS_CM:
                    # Like the simulator, stop at the contact point and report the planning bug.
                    self.position = self.position + (distance - 1.0) * unit
                    return "error collision"
            self.position = self.position + amount * unit
            return "ok"
        return "error unknown command"

    def clearance(self, point: np.ndarray) -> float:
        """Distance from a point to the nearest wall, furniture or body; negative inside one."""
        point = tuple(map(float, point))
        return min([cv2.pointPolygonTest(self.floor_contour, point, True)]
                   + [-cv2.pointPolygonTest(body.astype(np.float32).reshape(-1, 1, 2), point, True) for body in self.bodies])

    def hits(self, headings_deg: np.ndarray) -> np.ndarray:
        """Distance along each heading to the first wall, furniture or body."""
        units = np.stack([np.sin(np.radians(headings_deg)), np.cos(np.radians(headings_deg))], axis=1)
        starts, edges = self.segments[:, 0], self.segments[:, 1] - self.segments[:, 0]
        # Ray-segment intersection for every ray against every segment at once: position + t·u = start + s·edge.
        denominator = units[:, None, 0] * edges[None, :, 1] - units[:, None, 1] * edges[None, :, 0]
        offset = starts[None] - self.position
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (offset[..., 0] * edges[None, :, 1] - offset[..., 1] * edges[None, :, 0]) / denominator
            s = (offset[..., 0] * units[:, None, 1] - offset[..., 1] * units[:, None, 0]) / denominator
        return np.where((np.abs(denominator) > 1e-9) & (t > 0) & (s >= 0) & (s <= 1), t, np.inf).min(axis=1)

    def entry_cm(self, angles_deg: np.ndarray) -> np.ndarray:
        """Start of the visible floor along each ray: a flat floor seen from the flight height through the tilted camera."""
        lowest_view = math.radians(self.fov["down_deg"] + CAMERA_TILT_DEG)
        return SYNTHETIC_HEIGHT_CM / math.tan(lowest_view) / np.cos(np.radians(angles_deg))

    def see(self) -> tuple[FreeSpace, list[Victim]]:
        self.clock_s += SYNTHETIC_PHOTO_TIME_S
        angles = np.arange(-self.fov["left_deg"], self.fov["right_deg"], SWEEP_STEP_DEG)
        angles = np.round(angles / SWEEP_STEP_DEG) * SWEEP_STEP_DEG
        hits = self.hits(self.yaw_deg + angles)
        entry = self.entry_cm(angles)

        in_range = hits < MAX_RANGE_CM
        # stop_cm is the last free sample before the wall, as find_free_space.py reports it. A wall inside
        # the blind zone hides all floor, so the pipeline cannot measure it and reports stop_cm = entry_cm.
        stop = np.where(in_range, np.maximum(np.floor(hits / RAY_STEP_CM) * RAY_STEP_CM - RAY_STEP_CM, entry), MAX_RANGE_CM)
        kind = np.where(in_range, STOP_OBSTACLE, STOP_RANGE)
        allowed = allowed_distances(drone_safe_area(free_polygon_from_drone(angles, stop)), angles, entry)
        # Straight down, seen from a camera tilted down: mostly along the image's y axis, partly along its view.
        tilt = math.radians(CAMERA_TILT_DEG)
        floor_normal = np.array([0.0, math.cos(tilt), math.sin(tilt)])
        free_space = FreeSpace(angles, entry, stop, kind, allowed, "", SYNTHETIC_HEIGHT_CM, floor_normal)
        return free_space, [victim for body in self.bodies if (victim := self.spot(body)) is not None]

    def spot(self, body: np.ndarray) -> Victim | None:
        """The victim as YOLO and victim_detection would report it: its body's nearest point, if in sight."""
        nearest = nearest_point(body, self.position)
        offset = nearest - self.position
        distance = float(np.linalg.norm(offset))
        heading = math.degrees(math.atan2(offset[0], offset[1]))
        angle = wrap_deg(heading - self.yaw_deg)
        if not -self.fov["left_deg"] <= angle <= self.fov["right_deg"]:
            return None
        if not self.entry_cm(np.array([angle]))[0] < distance <= SYNTHETIC_VICTIM_RANGE_CM:
            return None
        # Anything in between hides it; the body itself is hit right at the nearest point.
        if self.hits(np.array([heading]))[0] < distance - 1.0:
            return None
        floor_cm = np.array([offset @ direction(self.yaw_deg + 90.0), offset @ direction(self.yaw_deg)])
        return Victim(floor_cm, SYNTHETIC_VICTIM_CONFIDENCE, 0.0, np.zeros(4))

    def find_rescuer(self) -> Rescuer | None:
        """The rescuer as detect_rescuer would report it, if its face is in view; then it walks during the photo."""
        self.clock_s += SYNTHETIC_PHOTO_TIME_S
        offset = self.rescuer - self.position
        angle = wrap_deg(math.degrees(math.atan2(offset[0], offset[1])) - self.yaw_deg)
        # detect_rescuer measures the distance along the camera's axis.
        distance = float(offset @ direction(self.yaw_deg))
        nearest, farthest = SYNTHETIC_FACE_RANGE_CM
        seen = (self.height_cm >= SYNTHETIC_HEIGHT_CM + CLIMB_CM and -self.fov["left_deg"] <= angle <= self.fov["right_deg"]
                and nearest <= distance <= farthest)
        rescuer = None
        if seen:
            # The box Viola-Jones would draw: as wide as the face at that distance, centred where it projects.
            fx, cx = self.camera_matrix[0, 0], self.camera_matrix[0, 2]
            width = fx * FACE_BOX_WIDTH_CM / distance
            centre = cx + fx * float(offset @ direction(self.yaw_deg + 90.0)) / distance
            rescuer = Rescuer((round(centre - width / 2), 0, round(width), round(width)), distance)
        walk = self.position + SYNTHETIC_RESCUER_FOLLOW_CM * direction(self.yaw_deg) - self.rescuer
        self.rescuer = self.rescuer + walk * min(1.0, SYNTHETIC_RESCUER_WALK_CM / max(float(np.linalg.norm(walk)), 1e-9))
        # The rescuer first walks to stand in front of the camera; once seen, it follows and never steps away from
        # the drone, so the guide's last measure stays an upper bound.
        self.following |= seen
        away = self.rescuer - self.position
        if self.following and np.linalg.norm(away) > np.linalg.norm(offset):
            self.rescuer = self.position + away * np.linalg.norm(offset) / np.linalg.norm(away)
        return rescuer

    def take_photo(self) -> np.ndarray:
        raise NotImplementedError("The synthetic drone sees by casting rays; use see()")

    def get_state(self) -> dict:
        return {"yaw_deg": self.yaw_deg, "pitch_deg": 0.0, "height_cm": self.height_cm, "battery_pct": 100.0}

    def _emergency(self) -> None:
        # Motors off: the stand-in drops to the floor where it is.
        self.height_cm = 0.0

    def _disconnect(self) -> None:
        pass


class Explorer:
    """The EXPLORING phase: stops, grid, choice of the next move, and the flight back to take-off."""

    def __init__(self, drone: DroneInterface, see, clock, fov: dict[str, float], map_link: MapLink, room: np.ndarray | None,
                 guide: Guide | None = None, gate: SecurityGate | None = None) -> None:
        self.drone, self.see, self.clock, self.fov, self.map = drone, see, clock, fov, map_link
        self.room, self.guide, self.gate = room, guide, gate
        # Whether the security check has let the mission go on; with no check there is nothing to unlock.
        self.unlocked = gate is None
        self.grid = Grid()
        self.position = np.zeros(2)
        self.yaw_deg = 0.0
        # The Tello counts yaw from where it was switched on, not from take-off (124° on the first exploration).
        self.takeoff_yaw_deg = 0.0
        self.state = {}
        self.blind_zone_cm = STEP_LIMIT_CM
        self.stop_positions: list[np.ndarray] = []
        self.stops = 0
        # Heading and length of the last forward, whose trail the drone may back off along.
        self.last_forward: tuple[float, float] | None = None
        # Each known victim: its id and every map position it was seen at; the marker sits at their mean.
        self.victims: list[tuple[int, list[np.ndarray]]] = []
        self.output_dir = OUTPUT_DIR
        self.log = DecisionLog(None, clock)

    def pose(self) -> dict:
        return {"x": round(float(self.position[0]), 1), "y": round(float(self.position[1]), 1), "yaw_deg": round(self.yaw_deg, 1)}

    def read_state(self) -> None:
        self.state = self.drone.get_state()
        self.yaw_deg = wrap_deg(self.state["yaw_deg"] - self.takeoff_yaw_deg)

    def command(self, command: str) -> None:
        start = self.pose()
        reply = self.drone.send(command)
        if reply != "ok":
            raise RuntimeError(f"{command}: {reply}")
        name, _, value = command.partition(" ")
        if name == "forward":
            self.last_forward = (self.yaw_deg, float(value))
        if name in ("forward", "back"):
            end = self.position + (1.0 if name == "forward" else -1.0) * float(value) * direction(self.yaw_deg)
            self.grid.add_trail(self.position, end)
            self.position = end
        self.read_state()
        self.map.send("move", self.clock(), command=command, **{"from": start, "to": self.pose()})

    def turn(self, relative_deg: float) -> None:
        turn = round(wrap_deg(relative_deg))
        if turn:
            self.command(f"cw {turn}" if turn > 0 else f"ccw {-turn}")

    def look(self) -> FreeSpace | None:
        """Take a photo and add it to the grid and the map; None when it has no reference tile.

        A photo without a tile is not retaken: taken at once, the retake is the same video frame. Turning or moving is
        what brings a tile into view (sweep, recover).
        """
        free_space, victims = self.see()
        self.note_photo(free_space, victims)
        self.report_victims(victims)
        if free_space is None:
            return None
        rays = trusted_rays(free_space)
        self.grid.add_observation(self.position, self.yaw_deg, rays)
        self.blind_zone_cm = float(np.median(free_space.entry_cm))
        # docs/protocol.md wants the camera's pitch, which looks CAMERA_TILT_DEG below the body's.
        pitch = self.state["pitch_deg"] - CAMERA_TILT_DEG
        pose = {**self.pose(), "z": round(self.state["height_cm"], 1), "pitch_deg": round(pitch, 1)}
        self.map.send("observation", self.clock(), pose=pose, rays={
            "angle_deg": [float(a) for a in rays["angle_deg"]],
            "entry_cm": [round(float(e)) for e in rays["entry_cm"]],
            "stop_cm": [round(float(s)) for s in rays["stop_cm"]],
            "kind": [int(k) for k in rays["kind"]],
        })
        return free_space

    def note_photo(self, free_space: FreeSpace | None, victims: list[Victim]) -> None:
        """Everything the photo told the explorer, tied to its file by number when the flight is recorded."""
        photo = getattr(self.drone, "photos", None)
        name = f"photo {photo}" if photo else "photo"
        found = [{"right_cm": v.floor_cm[0], "forward_cm": v.floor_cm[1], "confidence": v.confidence, "top_cm": v.top_cm}
                 for v in victims]
        common = dict(photo=photo, position=self.position, yaw_deg=self.yaw_deg, victims=found)
        if free_space is None:
            self.log.note("photo", f"{name} at yaw {self.yaw_deg:.0f}: no reference tile, this direction stays unknown; "
                          f"{len(victims)} victims", **common)
            return
        ahead = int(np.argmin(np.abs(free_space.angle_deg)))
        kinds = {name: int(np.sum(free_space.kind == kind)) for name, kind in
                 (("obstacle", STOP_OBSTACLE), ("range", STOP_RANGE))}
        self.log.note("photo", f"{name} at yaw {self.yaw_deg:.0f}: blind zone {np.median(free_space.entry_cm):.0f} cm, "
                      f"ahead floor to {free_space.stop_cm[ahead]:.0f} cm, allowed {free_space.allowed_cm[ahead]:.0f} cm, "
                      f"rays stopped by obstacles {kinds['obstacle']} of {len(free_space.angle_deg)}, "
                      f"camera at {free_space.camera_height_cm:.0f} cm; {len(victims)} victims", **common,
                      camera_height_cm=free_space.camera_height_cm, rays={
                          "angle_deg": free_space.angle_deg, "entry_cm": free_space.entry_cm,
                          "stop_cm": free_space.stop_cm, "kind": free_space.kind, "allowed_cm": free_space.allowed_cm})

    def report_victims(self, victims: list[Victim]) -> None:
        """Place each victim on the map, as a new one or as a known one if it lies within SAME_VICTIM_CM."""
        for victim in victims:
            right, forward = victim.floor_cm
            point = self.position + right * direction(self.yaw_deg + 90.0) + forward * direction(self.yaw_deg)
            known = next((entry for entry in self.victims if np.linalg.norm(np.mean(entry[1], axis=0) - point) < SAME_VICTIM_CM), None)
            new = known is None
            if new:
                known = (len(self.victims) + 1, [])
                self.victims.append(known)
            known[1].append(point)
            x, y = np.mean(known[1], axis=0)
            self.log.note("victim", f"{'new' if new else 'known'} victim {known[0]} seen at ({point[0]:.0f}, {point[1]:.0f}), "
                          f"confidence {victim.confidence:.2f}, top {victim.top_cm:.0f} cm; marker at ({x:.0f}, {y:.0f}) "
                          f"from {len(known[1])} sightings", id=known[0], new=new, seen_at=point, marker=(x, y),
                          confidence=victim.confidence, top_cm=victim.top_cm)
            self.map.send("victim", self.clock(), id=known[0], x=round(float(x), 1), y=round(float(y), 1),
                          confidence=round(victim.confidence, 2))

    def sweep(self) -> tuple[float, int]:
        """Photos ahead, to the right and to the left; returns the heading the stop is planned from and how many of
        the photos had a tile."""
        centre = self.yaw_deg
        tiles = self.look() is not None
        self.turn(SWEEP_TURN_DEG)
        tiles += self.look() is not None
        self.turn(-2 * SWEEP_TURN_DEG)
        tiles += self.look() is not None
        return centre, tiles

    def recover(self, centre_deg: float) -> tuple[float, int]:
        """A sweep without a single tile: most likely a wall inside the blind zone, which leaves too thin a strip of
        floor for a whole tile when the drone stops 1.3-1.5 m from a wall.

        Face the way the last forward went, towards the wall, and back off half of it: the camera keeps looking at
        the wall while the drone retraces its own trail, which it flew and so is free though the camera cannot see
        behind. The sweep from there sees a row of tiles and the floor up to the wall, which measures how far the
        wall is. If there is still no tile, or nothing to back off along, open the fan with a photo further round
        on each side. Returns the heading to plan from and how many photos had a tile.
        """
        tiles = 0
        if self.last_forward is not None and self.last_forward[1] / 2 >= MIN_FORWARD_CM:
            heading, distance = self.last_forward
            back = int(distance / 2)
            self.log.note("recover", f"no tile in the sweep: facing yaw {heading:.0f} again and backing off {back} cm "
                          f"along the trail of its last forward ({distance:.0f} cm) to see the floor up to the wall",
                          heading_deg=heading, back_cm=back)
            self.turn(heading - self.yaw_deg)
            self.command(f"back {back}")
            # Only once per move: the next sweep starts from here.
            self.last_forward = None
            centre_deg, tiles = self.sweep()
        if tiles == 0:
            self.log.note("recover", f"still no tile: photos {WIDE_TURN_DEG} deg either side of yaw {centre_deg:.0f}",
                          centre_deg=centre_deg)
            for relative in (WIDE_TURN_DEG, -WIDE_TURN_DEG):
                self.turn(centre_deg + relative - self.yaw_deg)
                tiles += self.look() is not None
        return centre_deg, tiles

    def revisits(self, point: np.ndarray) -> bool:
        return any(np.linalg.norm(point - old) < REVISIT_CM for old in self.stop_positions)

    def sweep_half_fov(self) -> float:
        """Half the angle the three photos of a stop cover, which is what the next stop will see."""
        return SWEEP_TURN_DEG + (self.fov["left_deg"] + self.fov["right_deg"]) / 2

    def candidates(self, centre_deg: float) -> list[tuple[float, float]]:
        """Return (relative heading, clear distance) of every heading worth taking, best first.

        Right only when a whole step is clear there, so a narrow gap does not wedge the drone against
        a wall; otherwise ahead, then left, each by the longest clear step and then the smallest turn.
        A tie between equal turns to either side goes to the right, like the rest of the rule.
        """
        safe = self.grid.safe_area()
        reach = self.blind_zone_cm + STEP_LIMIT_CM
        right, ahead, left = [], [], []
        verdicts = []
        for relative in range(-MAX_HEADING_DEG, MAX_HEADING_DEG + 1, HEADING_STEP_DEG):
            heading = centre_deg + relative
            clear = self.grid.clear_distance(safe, self.position, heading)
            sector = "right" if relative > SIDE_SECTOR_DEG else "left" if relative < -SIDE_SECTOR_DEG else "ahead"
            verdict = {"relative_deg": relative, "heading_deg": heading, "sector": sector, "clear_cm": clear}
            verdicts.append(verdict)
            if clear < MIN_FORWARD_CM:
                verdict["verdict"] = f"blocked: clear {clear:.0f} < {MIN_FORWARD_CM} cm"
                continue
            arrival = self.position + clear * direction(heading)
            if self.revisits(arrival):
                verdict["verdict"] = f"revisit: arrival within {REVISIT_CM:.0f} cm of an earlier stop"
                continue
            new = self.grid.new_cells(arrival, heading, reach, self.sweep_half_fov())
            verdict["new_cells"] = new
            if new < MIN_NEW_CELLS:
                verdict["verdict"] = f"nothing new: {new} < {MIN_NEW_CELLS} unseen cells"
                continue
            if relative > SIDE_SECTOR_DEG:
                if clear >= STEP_LIMIT_CM:
                    right.append((-new, relative, clear))
                    verdict["verdict"] = "valid"
                else:
                    verdict["verdict"] = f"right needs a whole step: clear {clear:.0f} < {STEP_LIMIT_CM} cm"
            elif relative < -SIDE_SECTOR_DEG:
                left.append((-math.floor(clear / CELL_CM), abs(relative), -relative, relative, clear))
                verdict["verdict"] = "valid"
            else:
                ahead.append((-math.floor(clear / CELL_CM), abs(relative), -relative, relative, clear))
                verdict["verdict"] = "valid"
        options = [(r, c) for _, r, c in sorted(right)] + [(r, c) for *_, r, c in sorted(ahead)] + [(r, c) for *_, r, c in sorted(left)]
        counts = {sector: sum(v["sector"] == sector and v["verdict"] == "valid" for v in verdicts) for sector in ("right", "ahead", "left")}
        reasons = {}
        for v in verdicts:
            if v["verdict"] != "valid":
                key = v["verdict"].split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
        best = f"best {options[0][0]:+.0f} deg, {options[0][1]:.0f} cm" if options else "no valid heading"
        self.log.note("headings", f"from yaw {centre_deg:.0f}: valid right {counts['right']}, ahead {counts['ahead']}, "
                      f"left {counts['left']}; rejected {reasons}; {best}", centre_deg=centre_deg, position=self.position,
                      blind_zone_cm=self.blind_zone_cm, options=options, headings=verdicts)
        return options

    def advance(self, centre_deg: float, options: list[tuple[float, float]]) -> bool:
        """Turn to the best option, confirm it with a fresh photo and fly; try the next one if it is not clear.

        The photo limits the step only where it can measure. If it sees floor ahead, the blind zone up
        to that floor is clear by occlusion and allowed_cm rules beyond it. If a wall stands inside its
        blind zone, it cannot tell how far, and the grid, which saw that floor from farther away, rules.
        """
        for attempt, (relative, clear) in enumerate(options[:MAX_CONFIRMATIONS], 1):
            self.turn(centre_deg + relative - self.yaw_deg)
            photo = self.look()
            if photo is None:
                self.log.note("confirm", f"option {attempt} ({relative:+.0f} deg): no tile to confirm it, next option",
                              attempt=attempt, relative_deg=relative, grid_clear_cm=clear)
                continue
            ahead = int(np.argmin(np.abs(photo.angle_deg)))
            grid_clear = clear
            sees_floor = bool(photo.stop_cm[ahead] > photo.entry_cm[ahead])
            if sees_floor:
                clear = min(clear, max(photo.allowed_cm[ahead], photo.entry_cm[ahead]))
            step = int(min(clear, STEP_LIMIT_CM, MAX_FORWARD_CM))
            data = dict(attempt=attempt, relative_deg=relative, grid_clear_cm=grid_clear, photo_sees_floor=sees_floor,
                        photo_entry_cm=photo.entry_cm[ahead], photo_stop_cm=photo.stop_cm[ahead],
                        photo_allowed_cm=photo.allowed_cm[ahead], step_cm=step)
            how = (f"photo sees floor to {photo.stop_cm[ahead]:.0f}, allows {photo.allowed_cm[ahead]:.0f}" if sees_floor
                   else "photo sees no floor ahead (wall in its blind zone), the grid rules")
            if step >= MIN_FORWARD_CM:
                self.log.note("confirm", f"option {attempt} ({relative:+.0f} deg): grid {grid_clear:.0f} cm, {how}: "
                              f"forward {step}", **data)
                self.command(f"forward {step}")
                return True
            self.log.note("confirm", f"option {attempt} ({relative:+.0f} deg): grid {grid_clear:.0f} cm, {how}: step "
                          f"{step} < {MIN_FORWARD_CM} cm, next option", **data)
        return False

    def legs(self, path: list[tuple[int, int]], keep_clear: bool = False):
        """Yield where each straight leg of an A* path ends, each at most one step from where the drone is when
        it starts it. The path only crosses floor already seen safe or flown, so the legs need no new photo.
        With keep_clear, as on the routes back, a leg only runs straight over the trail or floor well clear of
        obstacles, so it does not cut back the corners the route kept away from."""
        passable = self.grid.passable(self.grid.safe_area(), self.position)
        if keep_clear:
            passable = self.grid.comfortable(passable)
        points = [self.grid.centre(*cell) for cell in path]
        index = 0
        while index < len(points) - 1:
            target = index + 1
            while (target + 1 < len(points) and np.linalg.norm(points[target + 1] - self.position) <= STEP_LIMIT_CM
                   and segment_is_passable(self.grid, passable, self.position, points[target + 1])):
                target += 1
            index = target
            yield points[target]

    def fly_path(self, path: list[tuple[int, int]], keep_clear: bool = False) -> None:
        for target in self.legs(path, keep_clear):
            offset = target - self.position
            distance = float(np.linalg.norm(offset))
            self.log.note("leg", f"leg to ({target[0]:.0f}, {target[1]:.0f}), {distance:.0f} cm"
                          + (f": skipped, under {MIN_FORWARD_CM} cm" if distance < MIN_FORWARD_CM else ""),
                          start=self.position, target=target, distance_cm=distance)
            if distance < MIN_FORWARD_CM:
                continue
            self.turn(math.degrees(math.atan2(offset[0], offset[1])) - self.yaw_deg)
            self.command(f"forward {int(distance)}")

    def go_to_frontier(self) -> bool:
        """Fly to the nearest reachable spot that still faces unseen floor, then face it."""
        safe = self.grid.safe_area()
        reach = self.blind_zone_cm + STEP_LIMIT_CM
        half_fov = self.sweep_half_fov()
        rows, columns = np.nonzero(safe)
        spots = [self.grid.centre(r, c) for r, c in zip(rows[::2], columns[::2])]
        spots.sort(key=lambda spot: np.linalg.norm(spot - self.position))
        start = tuple(int(v[0]) for v in self.grid.index(self.position)[:2])
        skipped = {"revisit": 0, "nothing new": 0, "no path": 0}
        for spot in spots:
            if self.revisits(spot):
                skipped["revisit"] += 1
                continue
            best = max(FRONTIER_HEADINGS_DEG, key=lambda h: self.grid.new_cells(spot, h, reach, half_fov))
            new = self.grid.new_cells(spot, best, reach, half_fov)
            if new < MIN_NEW_CELLS:
                skipped["nothing new"] += 1
                continue
            path = astar(self.grid.passable(safe, self.position), start, tuple(int(v[0]) for v in self.grid.index(spot)[:2]))
            if path is None:
                skipped["no path"] += 1
                continue
            self.log.note("frontier", f"go to ({spot[0]:.0f}, {spot[1]:.0f}), {np.linalg.norm(spot - self.position):.0f} cm "
                          f"away, facing {best} deg: {new} unseen cells; path {len(path)} cells; skipped {skipped} "
                          f"of {len(spots)} safe spots", spot=spot, heading_deg=best, new_cells=new, path=path,
                          skipped=skipped, spots=len(spots))
            self.fly_path(path)
            self.turn(best - self.yaw_deg)
            return True
        self.log.note("frontier", f"none left: of {len(spots)} safe spots {skipped}; given up cells "
                      f"{int(self.grid.given_up.sum())}, unknown cells near the explored area remain unreachable",
                      skipped=skipped, spots=len(spots), given_up_cells=int(self.grid.given_up.sum()))
        return False

    def path_to(self, point: np.ndarray) -> list[tuple[int, int]] | None:
        """A route back over safe floor and the trail to the reachable cell nearest a point, keeping to the trail
        and clear of obstacles (route_costs), or None if the drone's own cell is not passable."""
        passable = self.grid.passable(self.grid.safe_area(), self.position)
        start = tuple(int(v[0]) for v in self.grid.index(self.position)[:2])
        if not passable[start]:
            return None
        # Only the cells connected to the drone's: the nearest passable cell may lie beyond a wall.
        _, labels = cv2.connectedComponents(passable.astype(np.uint8), connectivity=8)
        reachable = np.argwhere(labels == labels[start])
        row, column, _ = self.grid.index(point)
        goal = reachable[np.argmin(np.hypot(reachable[:, 0] - row[0], reachable[:, 1] - column[0]))]
        return astar(passable, start, (int(goal[0]), int(goal[1])), self.grid.route_costs())

    def return_home(self) -> float | None:
        """Fly back to take-off over safe floor and the trail, which always leads back to the pad.
        Returns the distance left to the pad, or None when there is no path."""
        if np.linalg.norm(self.position) < MIN_FORWARD_CM:
            # Already home: its own cell may never have been seen free, if it never left the pad.
            return float(np.linalg.norm(self.position))
        path = self.path_to(np.zeros(2))
        if path is None:
            self.log.note("home", "no path home: the drone's cell is not passable", position=self.position)
            return None
        self.log.note("home", f"path home from ({self.position[0]:.0f}, {self.position[1]:.0f}): {len(path)} cells",
                      position=self.position, path=path)
        self.fly_path(path, keep_clear=True)
        self.log.note("home", f"{np.linalg.norm(self.position):.0f} cm from take-off", position=self.position)
        return float(np.linalg.norm(self.position))

    def draw(self, title: str, choice: tuple[float, float] | None = None) -> np.ndarray:
        safe = self.grid.safe_area()
        image = np.zeros((*self.grid.cells.shape, 3), np.uint8)
        image[:] = UNKNOWN_BGR
        image[self.grid.given_up] = GIVEN_UP_BGR
        image[self.grid.cells == FREE] = FREE_BGR
        image[safe] = SAFE_BGR
        image[self.grid.cells == OBSTACLE] = OBSTACLE_BGR
        image[self.grid.trail] = TRAIL_BGR
        # Rows grow downwards in the image, y grows forward in the map.
        image = cv2.resize(image[::-1], None, fx=TOP_VIEW_PX_PER_CELL, fy=TOP_VIEW_PX_PER_CELL, interpolation=cv2.INTER_NEAREST)

        def px(point: np.ndarray) -> tuple[int, int]:
            scale = TOP_VIEW_PX_PER_CELL / CELL_CM
            return round((point[0] + GRID_HALF_SIZE_CM) * scale), round((GRID_HALF_SIZE_CM - point[1]) * scale)

        if self.room is not None:
            cv2.polylines(image, [np.array([px(p) for p in self.room], np.int32)], True, ROOM_BGR, 1)
        for victim_id, points in self.victims:
            centre = px(np.mean(points, axis=0))
            cv2.circle(image, centre, 9, VICTIM_BGR, -1)
            cv2.putText(image, str(victim_id), (centre[0] + 11, centre[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, VICTIM_BGR, 1)
        cv2.circle(image, px(self.position), 6, DRONE_BGR, -1)
        cv2.arrowedLine(image, px(self.position), px(self.position + 40 * direction(self.yaw_deg)), DRONE_BGR, 2)
        if choice is not None:
            heading, clear = choice
            cv2.arrowedLine(image, px(self.position), px(self.position + clear * direction(heading)), CHOICE_BGR, 3, tipLength=0.1)
        known = np.argwhere(self.grid.cells[::-1] != UNKNOWN)
        if len(known):
            (top, left), (bottom, right) = known.min(axis=0) * TOP_VIEW_PX_PER_CELL, (known.max(axis=0) + 1) * TOP_VIEW_PX_PER_CELL
            pad = 20 * TOP_VIEW_PX_PER_CELL
            image = image[max(top - pad, 0):bottom + pad, max(left - pad, 0):right + pad].copy()
        cv2.putText(image, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return image

    def run(self, session: str) -> str:
        camera = {"hfov_deg": round(self.fov["left_deg"] + self.fov["right_deg"], 1),
                  "vfov_up_deg": round(self.fov["up_deg"], 1), "vfov_down_deg": round(self.fov["down_deg"], 1)}
        self.output_dir = OUTPUT_DIR / session
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log = DecisionLog(FLIGHTS_DIR / session / "decisions.jsonl", self.clock)
        self.map.send("session_start", self.clock(), version=1, session=session, camera=camera,
                      drone_radius_cm=DRONE_RADIUS_CM, safety_margin_cm=SAFETY_MARGIN_CM)
        # Every way out of the mission closes the session, so the recording and the map never miss its end.
        reason = "error"
        try:
            reason, outcome = self.fly()
            if reason == "back_at_start" and self.victims and self.guide is not None:
                reason, outcome = self.guide.run(self)
            elif reason in ("back_at_start", "low_battery"):
                # Back at the pad with no one to guide (docs/mission.md): land where it took off.
                self.log.note("land", f"{reason}, no guiding: landing at take-off, {outcome}", reason=reason,
                              position=self.position)
                land(self)
            return f"{reason}, {outcome}"
        except KeyboardInterrupt:
            reason = "user_stop"
            raise
        except Exception as error:
            # Also when the flight itself went well and the guiding failed: the session did not end as fly() said.
            reason = "error"
            self.log.note("crash", f"{type(error).__name__}: {error}", error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            self.log.note("end", f"session ends: {reason}", reason=reason, position=self.position, stops=self.stops)
            self.log.close()
            self.map.send("session_end", self.clock(), reason=reason)

    def victim_found(self) -> bool:
        """Whether the exploration ends here because a victim has been found (docs/mission.md): the team is led to it
        at once instead of after mapping the rest of the room."""
        if not self.victims:
            return False
        victim_id, points = self.victims[0]
        x, y = np.mean(points, axis=0)
        self.log.note("explore", f"victim {victim_id} found at ({x:.0f}, {y:.0f}): exploration ends, going home",
                      victim=victim_id, marker=(x, y))
        return True

    def fly(self) -> tuple[str, str]:
        """Take off, explore until a victim is found, the map is complete or the battery runs low, and fly back to
        take-off."""
        self.map.send("state", self.clock(), mode="exploring", person_distance_cm=-1.0)
        for command in ("command", "streamon", "takeoff"):
            reply = self.drone.send(command)
            if reply != "ok":
                raise RuntimeError(f"{command}: {reply}")
        # docs/protocol.md measures yaw from take-off.
        self.takeoff_yaw_deg = self.drone.get_state()["yaw_deg"]
        self.read_state()
        self.log.note("takeoff", f"in the air: {self.state}", state=self.state)
        if self.gate is not None:
            if not self.gate.run(self):
                self.log.note("land", "access denied: landing at take-off")
                land(self)
                return "access_denied", "wrong card code"
            self.unlocked = True

        reason = "back_at_start"
        floor_seen = 0
        stops_without_new_floor = 0
        while self.stops < MAX_STOPS:
            # A confirmation photo may have found it on the way here.
            if self.victim_found():
                break
            if self.state["battery_pct"] < LOW_BATTERY_PCT:
                reason = "low_battery"
                self.log.note("explore", f"battery {self.state['battery_pct']:.0f} % < {LOW_BATTERY_PCT} %: going home",
                              state=self.state)
                break
            self.stops += 1
            self.stop_positions.append(self.position.copy())
            self.log.note("stop", f"stop {self.stops} at ({self.position[0]:.0f}, {self.position[1]:.0f}), yaw "
                          f"{self.yaw_deg:.0f}, height {self.state['height_cm']:.0f} cm, battery {self.state['battery_pct']:.0f} %",
                          stop=self.stops, position=self.position, yaw_deg=self.yaw_deg, state=self.state)
            centre, tiles = self.sweep()
            if tiles == 0:
                centre, _ = self.recover(centre)
            if self.victim_found():
                break
            # The three photos just covered these cells within reach and still could not see them.
            unseen = self.grid.unseen_in_view(self.position, centre, self.blind_zone_cm + STEP_LIMIT_CM, self.sweep_half_fov())
            self.grid.give_up(unseen)
            self.log.note("give_up", f"{len(unseen)} cells in reach that the sweep could not see are given up",
                          cells=len(unseen))
            # Since the last stop's sweep: this sweep and the photos and moves in between.
            seen = int(np.sum(self.grid.cells == FREE))
            new_floor, floor_seen = seen - floor_seen, seen
            stops_without_new_floor = 0 if new_floor >= MIN_NEW_CELLS else stops_without_new_floor + 1
            self.log.note("progress", f"{new_floor} cells of new floor ({seen} seen); {stops_without_new_floor} of "
                          f"{STOPS_WITHOUT_NEW_FLOOR} stops in a row without new floor", new_cells=new_floor,
                          seen_cells=seen, stops_without_new_floor=stops_without_new_floor)
            if stops_without_new_floor >= STOPS_WITHOUT_NEW_FLOOR:
                self.log.note("explore", f"map complete: {STOPS_WITHOUT_NEW_FLOOR} stops in a row added no new floor")
                break
            options = self.candidates(centre)
            if not options:
                # A dead end: look behind before deciding there is nothing left here.
                self.log.note("dead_end", "no valid heading ahead: turning round to sweep behind")
                self.turn(centre + 180 - self.yaw_deg)
                centre, _ = self.sweep()
                if self.victim_found():
                    break
                options = self.candidates(centre)
            write_image(self.output_dir / f"1_grid_stop{self.stops:02d}.png",
                        self.draw(f"stop {self.stops}", (centre + options[0][0], options[0][1]) if options else None))
            if options and self.advance(centre, options):
                continue
            if not self.go_to_frontier():
                self.log.note("explore", "nothing reachable left unseen: exploration ends")
                break
        else:
            self.log.note("explore", f"{MAX_STOPS} stops reached: exploration ends")

        home = self.return_home()
        if home is None:
            reason, outcome = "no_path_home", "no path home"
        else:
            outcome = f"{home:.0f} cm from take-off"
        write_image(self.output_dir / "2_final.png", self.draw(f"final: {self.stops} stops, {outcome}"))
        return reason, outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--synthetic", action="store_true", help="a stand-in drone in the measured classroom")
    target.add_argument("--sim", metavar="HOST", help="the Unity simulator's address")
    target.add_argument("--tello", action="store_true", help="the real drone, over its own wifi")
    parser.add_argument("--map", metavar="HOST", help="Unity map's address; without it the flight is only recorded")
    parser.add_argument("--security", action="store_true",
                        help="after take-off, read the team's cards and only explore with the right code (security_check.py)")
    parser.add_argument("--live", action="store_true",
                        help="show the drone's video live with its frame rate, tracking faces once unlocked (tracker.py)")
    args = parser.parse_args()
    if args.security and args.synthetic:
        parser.error("--security needs a camera: the synthetic drone takes no photos")
    if args.live and not args.tello:
        parser.error("--live needs the real drone's video stream")

    with np.load(CALIBRATION_FILE) as calibration:
        camera_matrix = calibration["camera_matrix"]
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    room = None
    if args.synthetic:
        drone = SyntheticDrone(camera_matrix)
        see, clock = drone.see, lambda: drone.clock_s
        guide = Guide(drone.find_rescuer, camera_matrix)
        room = np.array(CLASSROOM_FLOOR_CM, float) - CLASSROOM_TAKEOFF_CM
    else:
        start = time.monotonic()
        clock = lambda: time.monotonic() - start
        drone = FlightRecorder(UnityDrone(args.sim) if args.sim else TelloDrone(), FLIGHTS_DIR / session, clock)
        eyes = Eyes(camera_matrix, VictimDetector(camera_matrix))
        see = lambda: eyes.look(drone.take_photo())
        guide = Guide(lambda: find_rescuer(drone.take_photo(), camera_matrix), camera_matrix)
    gate = SecurityGate(drone.take_photo) if args.security else None

    map_link = MapLink(session, args.map)
    explorer = Explorer(drone, see, clock, camera_fov(camera_matrix), map_link, room, guide, gate)
    live = None
    if args.live:
        video = drone.drone.video
        # The Tello's stream arrives in RGB; everything else here works in OpenCV's BGR.
        live = LiveView(lambda: cv2.cvtColor(video.frame, cv2.COLOR_RGB2BGR), FLIGHTS_DIR / session / "live.mp4",
                        status=lambda: f"stop {explorer.stops}  victims {len(explorer.victims)}"
                                       + ("" if explorer.unlocked else "  locked"),
                        tracking=lambda: explorer.unlocked).start()
    try:
        result = explorer.run(session)
    finally:
        if live is not None:
            live.stop()
        drone.close()
        map_link.close()
    print(f"{result}: {explorer.stops} stops, {len(explorer.victims)} victims, {map_link.seq} messages in {map_link.path}, decisions in {FLIGHTS_DIR / session}/, grid images in {explorer.output_dir}/")


if __name__ == "__main__":
    main()
