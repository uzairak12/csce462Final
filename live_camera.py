#!/usr/bin/env python3
"""
live_camera.py — Live camera feed viewer for Raspberry Pi.

Usage:
    python live_camera.py               # 640x480, default
    python live_camera.py --res 1280 720
    python live_camera.py --fps 60

Controls:
    Q or ESC  — quit
    S         — save snapshot to ./snapshot_<timestamp>.jpg
    W / w     — increase / decrease red gain  (fix blue tint)
    E / e     — increase / decrease blue gain (fine-tune)
"""

import argparse
import time
from datetime import datetime

import cv2
import numpy as np
from picamera2 import Picamera2


# Manual colour gains that work well for OV5647 under fluorescent light.
# Red gain > 1 warms up the image; blue gain < 1 cuts the blue cast.
# Press W/w and E/e at runtime to fine-tune without restarting.
DEFAULT_RED_GAIN  = 1   # increase if still too blue/cool
DEFAULT_BLUE_GAIN = 1   # decrease if still too blue


def parse_args():
    p = argparse.ArgumentParser(description="RPi live camera feed")
    p.add_argument("--res", nargs=2, type=int, default=[640, 480],
                   metavar=("W", "H"), help="Resolution (default: 640 480)")
    p.add_argument("--fps", type=int, default=30,
                   help="Target frame rate (default: 30)")
    p.add_argument("--flip", action="store_true",
                   help="Flip frame 180° (camera mounted upside-down)")
    return p.parse_args()


def draw_overlay(frame, fps_actual, rg, bg):
    """Draw a minimal HUD: FPS, timestamp, and current colour gains."""
    h, w = frame.shape[:2]
    now = datetime.now().strftime("%H:%M:%S")

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 28), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    cv2.putText(frame, f"{fps_actual:.1f} fps", (8, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"R:{rg:.2f} B:{bg:.2f}  W/E to adjust", (80, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 220, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, now, (w - 80, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    w, h = args.res

    print(f"Starting camera  {w}x{h} @ {args.fps} fps")
    print("Controls: Q/ESC = quit  |  S = snapshot  |  W/w = red gain  |  E/e = blue gain")

    red_gain  = DEFAULT_RED_GAIN
    blue_gain = DEFAULT_BLUE_GAIN

    cam = Picamera2()
    config = cam.create_video_configuration(
        main={"size": (w, h), "format": "BGR888"},
        controls={"FrameRate": args.fps}
    )
    cam.configure(config)

    # Disable auto white balance and set manual colour gains.
    # ColourGains = (red_gain, blue_gain)
    cam.set_controls({
        "AwbEnable": True,
        "AwbMode": 4,
    })

    cam.start()
    time.sleep(1.0)   # let AEC settle (AWB is off so no need to wait for it)

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera", w, h)

    frame_times = []
    fps_display = 0.0

    try:
        while True:
            t0 = time.perf_counter()

            frame = cam.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            if args.flip:
                frame = cv2.rotate(frame, cv2.ROTATE_180)

            # rolling FPS over last 20 frames
            frame_times.append(t0)
            if len(frame_times) > 20:
                frame_times.pop(0)
            if len(frame_times) >= 2:
                fps_display = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            draw_overlay(frame, fps_display, red_gain, blue_gain)
            cv2.imshow("Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):        # Q or ESC
                break
            elif key == ord("s"):
                fname = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(fname, frame)
                print(f"Saved {fname}")
            elif key == ord("W"):            # increase red (warmer)
                red_gain = min(red_gain + 0.1, 8.0)
                cam.set_controls({"ColourGains": (red_gain, blue_gain)})
                print(f"ColourGains  red={red_gain:.2f}  blue={blue_gain:.2f}")
            elif key == ord("w"):            # decrease red (cooler)
                red_gain = max(red_gain - 0.1, 0.1)
                cam.set_controls({"ColourGains": (red_gain, blue_gain)})
                print(f"ColourGains  red={red_gain:.2f}  blue={blue_gain:.2f}")
            elif key == ord("E"):            # increase blue
                blue_gain = min(blue_gain + 0.1, 8.0)
                cam.set_controls({"ColourGains": (red_gain, blue_gain)})
                print(f"ColourGains  red={red_gain:.2f}  blue={blue_gain:.2f}")
            elif key == ord("e"):            # decrease blue
                blue_gain = max(blue_gain - 0.1, 0.1)
                cam.set_controls({"ColourGains": (red_gain, blue_gain)})
                print(f"ColourGains  red={red_gain:.2f}  blue={blue_gain:.2f}")

    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        cam.close()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()