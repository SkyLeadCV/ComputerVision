"""Fly the real Tello or the Unity simulator through the same four methods (docs/simulator.md).

Run on its own it is the first-flight check: take off, save a photo and the state before and
after a 90 degree clockwise turn, and land. The yaw must grow by about 90, as docs/simulator.md
requires; if it does not, TelloDrone has to convert the sign.
"""

import argparse
import json
import socket
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from djitellopy import Tello

from image_io import write_image

CALIBRATION_FILE = Path("calibration/camera_calibration.npz")
OUTPUT_DIR = Path("photos")

# The simulator contract's limit, also used for the real drone: djitellopy's 7 s default is too
# short for a slow take-off, which djitellopy itself gives 20 s. An int, because djitellopy's
# type check rejects a float timeout.
REPLY_TIMEOUT_S = 20
# Landing at the end of a flight waits this long and no more: a landing from the flight height takes about 3 s, and a
# drone that has not landed by then is cut off with emergency instead of leaving the operator 20 s without control.
LAND_TIMEOUT_S = 5
# The Tello lands by itself after 15 s without a command, and the brain can think for longer between two commands:
# on 30-11 the first photo took 15.2 s and the drone was on the ground when the next turn went out. A command every
# 5 s leaves room for a slow reply before the 15 s run out.
KEEPALIVE_S = 5
# Answered "ok" in any state and SDK version without moving the drone; djitellopy's "keepalive" needs SDK 3.0.
KEEPALIVE_COMMAND = "command"
SIMULATOR_PORT = 5006
FRAME_SHAPE = (720, 960)
# The H.264 stream lags behind the camera, so a frame grabbed right after "ok" can still show the move.
STREAM_SETTLE_S = 1.0
VIDEO_POLL_S = 0.1


def state_from_fields(fields: dict) -> dict:
    """Build get_state() from the Tello state packet fields, which both drones send."""
    return {
        "yaw_deg": float(fields["yaw"]),
        "pitch_deg": float(fields["pitch"]),
        "height_cm": float(fields["tof"]),
        "battery_pct": float(fields["bat"]),
    }


class DroneInterface(ABC):
    def __init__(self) -> None:
        # Commands go out as plain text, so the drone classes cannot tell take-off from any other
        # reply; tracking it here is what lets close() land only when needed.
        self.flying = False

    def send(self, command: str, timeout_s: int | None = None) -> str:
        """Send one SDK command and return the reply once the move has finished."""
        # A take-off can time out and still happen, so the drone counts as flying from the moment
        # it is asked to take off. Landing a drone that never left the ground only returns an error.
        if command == "takeoff":
            self.flying = True
        # Read at call time rather than as a default argument, so the module's value always applies.
        reply = self._send(command, REPLY_TIMEOUT_S if timeout_s is None else timeout_s)
        if command == "land" and reply == "ok":
            self.flying = False
        return reply

    def close(self) -> None:
        """Land if still flying, or stop the motors if it does not land, and close the connection."""
        try:
            if self.flying:
                self.land_or_stop()
        finally:
            self._disconnect()

    def land_or_stop(self) -> None:
        """Land; if the drone does not confirm it within LAND_TIMEOUT_S, or Ctrl+C comes again, stop the motors."""
        try:
            reply = self.send("land", LAND_TIMEOUT_S)
        except (TimeoutError, OSError, KeyboardInterrupt):
            reply = None
        if reply != "ok":
            self.emergency()

    def emergency(self) -> None:
        """Stop the motors at once, without waiting for any reply: the last resort when landing fails."""
        self._emergency()
        self.flying = False

    @abstractmethod
    def _send(self, command: str, timeout_s: int) -> str: ...

    @abstractmethod
    def _emergency(self) -> None: ...

    @abstractmethod
    def take_photo(self) -> np.ndarray:
        """Return the current view as an undistorted 960x720 BGR image."""

    @abstractmethod
    def get_state(self) -> dict:
        """Return yaw_deg, pitch_deg, height_cm and battery_pct."""

    @abstractmethod
    def _disconnect(self) -> None: ...


class UnityDrone(DroneInterface):
    def __init__(self, host: str, port: int = SIMULATOR_PORT) -> None:
        super().__init__()
        # The timeout applies to every read, so a silent simulator raises TimeoutError
        # instead of blocking the brain forever.
        self.connection = socket.create_connection((host, port), timeout=REPLY_TIMEOUT_S)
        self.reader = self.connection.makefile("rb")

    def _request(self, command: str, timeout_s: int | None = None) -> str:
        self.connection.settimeout(REPLY_TIMEOUT_S if timeout_s is None else timeout_s)
        self.connection.sendall(f"{command}\n".encode("ascii"))
        line = self.reader.readline()
        if not line:
            raise ConnectionError("The simulator closed the connection")
        # The contract ends lines with "\n", but a stray "\r" (C#'s WriteLine on Windows) must not turn
        # "ok" into something else and stop close() from landing.
        return line.decode("ascii").strip()

    def _send(self, command: str, timeout_s: int) -> str:
        return self._request(command, timeout_s)

    def _emergency(self) -> None:
        # The simulator has no emergency command (docs/simulator.md); dropping the connection ends the flight, since
        # a new connection resets its drone to the take-off pad.
        self.connection.close()

    def take_photo(self) -> np.ndarray:
        header = self._request("photo")
        name, size = header.split()
        if name != "photo":
            raise RuntimeError(f"Unexpected reply to photo: {header}")
        data = self.reader.read(int(size))
        if len(data) != int(size):
            raise ConnectionError("The simulator closed the connection in the middle of a photo")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The simulator sent a photo that is not a valid JPEG")
        return image

    def get_state(self) -> dict:
        line = self._request("state?")
        return state_from_fields(dict(field.split(":") for field in line.strip(";").split(";")))

    def _disconnect(self) -> None:
        self.reader.close()
        self.connection.close()


class TelloDrone(DroneInterface):
    def __init__(self) -> None:
        super().__init__()
        with np.load(CALIBRATION_FILE) as calibration:
            self.camera_matrix = calibration["camera_matrix"]
            self.distortion_coefficients = calibration["distortion_coefficients"]
        self.tello = Tello()
        self.tello.connect()
        self.tello.streamon()
        self.video = self.tello.get_frame_read()
        self.last_reply_time = time.monotonic()
        self.last_sent_time = time.monotonic()
        # djitellopy hands each command the first reply waiting, so two commands out at once would swap their replies.
        self.lock = threading.Lock()
        self.closing = threading.Event()

        # Until the first frame is decoded djitellopy serves a small black placeholder.
        deadline = time.monotonic() + REPLY_TIMEOUT_S
        while self.video.frame.shape[:2] != FRAME_SHAPE:
            if time.monotonic() > deadline:
                raise TimeoutError("No video from the Tello")
            time.sleep(VIDEO_POLL_S)
        threading.Thread(target=self._keep_alive, daemon=True).start()

    def _send(self, command: str, timeout_s: int) -> str:
        with self.lock:
            reply = self._exchange(command, timeout_s)
        self.last_reply_time = time.monotonic()
        # djitellopy reports a timeout as a reply text instead of raising.
        if reply.startswith("Aborting command"):
            raise TimeoutError(reply)
        return reply

    def _exchange(self, command: str, timeout_s: int) -> str:
        # With the lock held no other command is waiting, so any reply already queued belongs to an earlier one, and
        # djitellopy would hand it to this command. On 30-11 a garbled first packet shifted every reply by one: takeoff
        # got streamon's "ok" at once, the explorer took it as airborne at 10 cm and its turn failed with Not joystick.
        self.tello.get_own_udp_object()["responses"].clear()
        self.last_sent_time = time.monotonic()
        return self.tello.send_command_with_return(command, timeout=timeout_s)

    def _keep_alive(self) -> None:
        """While flying, send KEEPALIVE_COMMAND whenever no command has gone out for KEEPALIVE_S."""
        while True:
            with self.lock:
                idle_s = time.monotonic() - self.last_sent_time
                if self.flying and not self.closing.is_set() and idle_s >= KEEPALIVE_S:
                    try:
                        # The full reply timeout, not a short one: a reply arriving after giving up on it would be
                        # handed to the next flight command as its own.
                        self._exchange(KEEPALIVE_COMMAND, REPLY_TIMEOUT_S)
                    except OSError:
                        pass  # The next flight command finds the broken link and reports it.
                    idle_s = 0.0
            # On the ground there is nothing to keep alive, so check again a full period later.
            if self.closing.wait(KEEPALIVE_S - idle_s if self.flying else KEEPALIVE_S):
                return

    def take_photo(self) -> np.ndarray:
        time.sleep(max(0.0, STREAM_SETTLE_S - (time.monotonic() - self.last_reply_time)))
        # djitellopy 2.5 decodes frames as RGB; the vision pipeline expects OpenCV's BGR.
        frame = cv2.cvtColor(self.video.frame, cv2.COLOR_RGB2BGR)
        return cv2.undistort(frame, self.camera_matrix, self.distortion_coefficients)

    def get_state(self) -> dict:
        return state_from_fields(self.tello.get_current_state())

    def _emergency(self) -> None:
        # djitellopy sends it without waiting for a reply, so it goes out even when the link has stopped answering.
        self.tello.emergency()

    def close(self) -> None:
        # From here on only the landing, or the emergency stop, may go out: on 30-11 a keepalive waiting for the
        # failed landing to release the lock went out after the emergency, and alongside streamoff.
        self.closing.set()
        super().close()

    def _disconnect(self) -> None:
        with self.lock:
            self.tello.end()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--sim", metavar="HOST", help="the Unity simulator's address")
    target.add_argument("--tello", action="store_true", help="the real drone, over its own wifi")
    args = parser.parse_args()

    drone = UnityDrone(args.sim) if args.sim else TelloDrone()
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(exist_ok=True)
    try:
        for command in ("command", "streamon", "takeoff"):
            print(f"{command}: {drone.send(command)}")
        states = {}
        for label, command in (("before", None), ("after_cw_90", "cw 90")):
            if command:
                print(f"{command}: {drone.send(command)}")
            states[label] = drone.get_state()
            write_image(OUTPUT_DIR / f"{session}_{label}.jpg", drone.take_photo())
            print(f"{label}: {states[label]}")
        (OUTPUT_DIR / f"{session}_state.json").write_text(json.dumps(states, indent=2), encoding="utf-8")
    finally:
        drone.close()
    print(f"Saved photos and state to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
