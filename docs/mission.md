# Mission v1

What the drone does from take-off to landing, decided by the team on 2026-11-30. `explorer.py` and `guide.py`
follow it; the reasons that end a session are those of `docs/protocol.md`.

## 1. Setting up

- The take-off pad is where the rescue team comes in. **The team waits behind the pad**, so there is nothing behind it
  to explore, and no victim.
- The drone takes off facing into the room. That heading is yaw 0 of the map (`docs/protocol.md`), so the team is at
  yaw 180.

## 2. Security check

With `explorer.py --security`, right after take-off the drone turns to yaw 180, towards the team, and reads the
cards they hold up (`security_check.py`): A4 cards with a black frame, S as three dots and O as three dashes (Morse),
OK as one big dot and RESET as a cross. The code is **S, O, S, OK**.

- Each card counts after 3 photos in a row show it, and only if the camera saw no card before it, so S, O, S counts
  two S. RESET forgets what was shown, and so do 30 photos without a new card.
- With the four cards in, the right code turns the drone back to yaw 0 and the exploration starts. **A wrong code
  lands the drone on the pad at once** (`access_denied`), and so do about 2 minutes (120 photos) without the right
  one. RESET is how the team takes back a card shown by mistake, before the fourth.
- The drone reads at its take-off height, about 80 cm, without climbing. Its camera looks 11 degrees down and sees
  up to 9.4 degrees above the horizontal, so only up to about 105 cm high 1.5 m away (121 cm at 2.5 m): hold the card
  at **waist height**, its centre 80-95 cm from the floor, 1 to 2.5 m from the drone. From 3 m the dashes are too thin
  to read, and a card cut by the edge of the photo is not read.

- With `--live` as well, the live video window starts tracking the team's faces (`tracker.py`) as soon as the right
  code is accepted.

## 3. Exploring

- At each stop the drone sweeps ahead, right and left, and moves on towards floor it has not seen yet
  (`explorer.py`).
- **A victim ends the exploration at once**: as soon as a photo finds one (YOLO, `victim_detection.py`), the drone
  stops exploring and flies home to lead the team to it, without mapping the rest of the room. Its route there only
  crosses floor seen up to then.
- Without a victim, **the map is complete** when, for **3 stops in a row**, the photos add less than one 60 cm tile of new floor
  (36 cells of 10 cm). On 2026-11-30 the whole U was mapped by stop 5, and stops 6-8 in the dead end of the right arm
  added nothing: the photos there show no whole tile, so they cannot measure the floor.
- It also ends when no reachable spot faces unseen floor, after 100 stops, or with the battery under 20 %.

## 4. Back at the pad

When exploring ends the drone flies back to the take-off pad over floor it has already seen, **along its own trail**,
which it has flown without touching anything. It only leaves the trail for a shortcut at least three times shorter,
and keeps 50 cm from any obstacle it has seen unless there is no other way (`explorer.py`, `route_costs`): on
2026-11-30 the shortest way home hugged the table block, and two flights home ended in Motor stop with the nose
tipped 14 and 48 degrees. The route to the victim follows the
same rules. Then:

| Found a victim? | What the drone does | `reason` |
|---|---|---|
| No | Lands on the pad, facing any way. | `back_at_start` |
| Yes | Turns to **yaw 180**, towards the team, climbs 100 cm to face height and waits for a face (section 5). | see section 5 |

With the battery low it does not guide: it lands on the pad (`low_battery`). With no path home it lands where it is
(`no_path_home`).

## 5. Guiding

- The drone waits, facing the team, until a rescuer's face is within 130 cm (Viola-Jones, `detect_rescuer.py`), so
  that its shortest step, 20 cm, keeps them within 150 cm. With no one within reach in about a minute (60 photos) it
  lands on the pad (`rescuer_lost`).
- It then flies the route to the first victim found **backwards**, facing the rescuer who follows, and never lets them
  fall more than 150 cm behind. If they do for about a minute, it lands where it is (`rescuer_lost`).
- It lands 100 cm before the victim (`at_victim`). With no route to the victim over seen floor, it lands on the pad
  (`back_at_start`).
