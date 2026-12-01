import math

import cv2
import numpy as np
import pytest

from find_free_space import fill_floor_marks
from segment_floor import segment_floor

CAMERA_HEIGHT_CM = 84.0
CAMERA_TILT_DEG = 11.0
# Measured on a real flight photo: the floor next to a stain, the stain itself, and a dark plinth.
FLOOR_HSV = (32, 23, 173)
STAIN_HSV = (25, 26, 173)
DARK_HSV = (25, 60, 100)


def hsv_colour(hsv):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


@pytest.fixture
def floor_to_image(camera_matrix):
    """A camera CAMERA_HEIGHT_CM above the floor looking CAMERA_TILT_DEG down, x right and y ahead on the floor."""
    tilt = math.radians(CAMERA_TILT_DEG)
    # Camera axes: x right, y down, z ahead; a floor point (x, y) is (x, y, -height) from the camera.
    extrinsics = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -math.sin(tilt), CAMERA_HEIGHT_CM * math.cos(tilt)],
        [0.0, math.cos(tilt), CAMERA_HEIGHT_CM * math.sin(tilt)],
    ])
    return camera_matrix @ extrinsics


def project(floor_to_image, camera_matrix, points_cm):
    """Pixels of 3D points (x, y, z) in cm, z up from the floor."""
    tilt = math.radians(CAMERA_TILT_DEG)
    x, y, z = np.asarray(points_cm, float).T
    camera = np.vstack([x, -y * math.sin(tilt) - (z - CAMERA_HEIGHT_CM) * math.cos(tilt),
                        y * math.cos(tilt) - (z - CAMERA_HEIGHT_CM) * math.sin(tilt)])
    pixels = camera_matrix @ camera
    return (pixels[:2] / pixels[2]).T.round().astype(np.int32)


def floor_photo(camera_matrix, floor_to_image, shapes):
    """A photo of bare floor with each (corners in cm, HSV colour) painted on it, and its threshold mask."""
    frame = np.full((720, 960, 3), hsv_colour(FLOOR_HSV), np.uint8)
    for corners, hsv in shapes:
        cv2.fillPoly(frame, [project(floor_to_image, camera_matrix, corners)], hsv_colour(hsv))
    return frame, segment_floor(frame)


def square_on_floor(centre_x, centre_y, side):
    half = side / 2
    return [(centre_x - half, centre_y - half, 0), (centre_x + half, centre_y - half, 0),
            (centre_x + half, centre_y + half, 0), (centre_x - half, centre_y + half, 0)]


def test_a_stain_on_the_floor_is_filled(camera_matrix, floor_to_image):
    frame, mask = floor_photo(camera_matrix, floor_to_image, [(square_on_floor(-10, 210, 20), STAIN_HSV)])
    assert (mask == 0).sum() > 300, "the threshold must miss the stain, as it does on the real tiles"
    assert (fill_floor_marks(frame, mask, np.linalg.inv(floor_to_image)) > 0).all()


def test_a_dark_mark_stays(camera_matrix, floor_to_image):
    # A plinth or a wheel: as small as the stain, but darker than the floor around it.
    frame, mask = floor_photo(camera_matrix, floor_to_image, [(square_on_floor(-10, 210, 20), DARK_HSV)])
    filled = fill_floor_marks(frame, mask, np.linalg.inv(floor_to_image))
    np.testing.assert_array_equal(filled, mask)


def test_something_standing_stays_though_floor_coloured(camera_matrix, floor_to_image):
    # A 40 cm tall box of the stain's colour, 15 cm wide: its top stretches far beyond its foot on the floor plane.
    box = [(-8, 200, 0), (8, 200, 0), (8, 200, 40), (-8, 200, 40)]
    frame, mask = floor_photo(camera_matrix, floor_to_image, [(box, STAIN_HSV)])
    assert (mask == 0).sum() > 300
    np.testing.assert_array_equal(fill_floor_marks(frame, mask, np.linalg.inv(floor_to_image)), mask)


def test_a_hole_at_the_image_border_stays(camera_matrix, floor_to_image):
    frame, mask = floor_photo(camera_matrix, floor_to_image, [])
    cv2.rectangle(frame, (0, 600), (40, 640), hsv_colour(STAIN_HSV), -1)
    mask = segment_floor(frame)
    np.testing.assert_array_equal(fill_floor_marks(frame, mask, np.linalg.inv(floor_to_image)), mask)
