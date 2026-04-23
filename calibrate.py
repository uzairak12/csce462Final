#!/usr/bin/env python3
"""
Quick axis calibration.

Tilts each servo independently and watches which direction the ball
moves.  Determines swap_axes, invert_x, invert_y from just 2 tilt
tests (~10 seconds), then verifies with a short PID run.

Usage:
    python calibrate.py
"""

import json
import math
import time

from camera import BallTracker
from config import (
    SERVO_X_CH, SERVO_Y_CH, SERVO_MIN, SERVO_MAX,
    NEUTRAL_X, NEUTRAL_Y, MIN_PULSE, MAX_PULSE,
    CAMERA_RES, CAMERA_ROI, CALIBRATION_FILE,
)
from pid import PID
from servo import Servo

TILT_AMOUNT = 20       # degrees — enough to make the ball roll visibly
MIN_MOVEMENT = 5       # pixels — minimum to trust a direction reading


def read_ball_stable(tracker, samples=10):
    """Read ball position, taking median of multiple samples."""
    xs, ys = [], []
    for _ in range(samples):
        p = tracker.get_ball_position()
        if p:
            xs.append(p[0])
            ys.append(p[1])
        time.sleep(0.05)
    if len(xs) < samples // 3:
        return None
    xs.sort()
    ys.sort()
    m = len(xs) // 2
    return (xs[m], ys[m])


def wait_for_ball(tracker):
    """Block until ball is detected, return its position."""
    print("  Looking for ball...")
    while True:
        p = read_ball_stable(tracker)
        if p is not None:
            return p
        time.sleep(0.2)


def tilt_test(servo, tracker, axis, tilt):
    """
    Pulse one servo briefly (+tilt for 0.3s, then back to neutral).
    Measures ball displacement from the impulse.
    Returns (dx, dy) in pixels.
    """
    before = read_ball_stable(tracker, samples=8)
    if before is None:
        return None

    if axis == "x":
        servo.set_angles(NEUTRAL_X + tilt, NEUTRAL_Y)
    else:
        servo.set_angles(NEUTRAL_X, NEUTRAL_Y + tilt)
    time.sleep(0.3)
    servo.set_angles(NEUTRAL_X, NEUTRAL_Y)

    time.sleep(0.7)
    after = read_ball_stable(tracker, samples=8)

    if after is None:
        return None

    return (after[0] - before[0], after[1] - before[1])


def verify_config(servo, tracker, swap, inv_x, inv_y, duration=5.0):
    """Run PID briefly with the determined config to verify it works."""
    max_defl = min(NEUTRAL_X - SERVO_MIN, SERVO_MAX - NEUTRAL_X, 35.0)
    pid_x = PID(kp=0.30, ki=0.06, kd=0.15,
                output_limits=(-max_defl, max_defl))
    pid_y = PID(kp=0.30, ki=0.06, kd=0.15,
                output_limits=(-max_defl, max_defl))

    t0 = time.time()
    lost_frames = 0
    errors = []

    while time.time() - t0 < duration:
        pos = tracker.get_ball_position()
        if pos is None:
            lost_frames += 1
            if lost_frames > 15:
                break
            servo.set_angles(NEUTRAL_X, NEUTRAL_Y)
            time.sleep(0.02)
            continue

        bx, by = pos
        lost_frames = 0
        errors.append(math.hypot(bx, by))

        cx = pid_x.compute(0, bx)
        cy = pid_y.compute(0, by)
        if swap:
            cx, cy = cy, cx
        if inv_x:
            cx = -cx
        if inv_y:
            cy = -cy
        servo.set_angles(NEUTRAL_X + cx, NEUTRAL_Y + cy)

        elapsed = time.time() - t0
        err = math.hypot(bx, by)
        print(f"\r    [{elapsed:4.1f}s] err={err:5.1f}px  "
              f"ball=({bx:+6.1f},{by:+6.1f})", end="", flush=True)
        time.sleep(0.02)

    servo.set_angles(NEUTRAL_X, NEUTRAL_Y)
    print()

    survival = time.time() - t0
    avg_err = sum(errors) / len(errors) if errors else 9999
    return survival >= duration - 0.5, avg_err


def main():
    print("╔═══════════════════════════════════════════════════╗")
    print("║            Quick Calibration                       ║")
    print("╠═══════════════════════════════════════════════════╣")
    print("║  Tilts each servo to detect axis mapping.          ║")
    print("║  Then verifies with a 5-second balance test.       ║")
    print("║  Total time: ~15 seconds.                          ║")
    print("╚═══════════════════════════════════════════════════╝\n")

    tracker = BallTracker(resolution=CAMERA_RES, roi=CAMERA_ROI)
    tracker.start()
    time.sleep(1.0)

    servo = Servo(
        x_channel=SERVO_X_CH, y_channel=SERVO_Y_CH,
        min_angle=SERVO_MIN, max_angle=SERVO_MAX,
        neutral_x=NEUTRAL_X, neutral_y=NEUTRAL_Y,
        min_pulse=MIN_PULSE, max_pulse=MAX_PULSE,
    )
    servo.set_angles(NEUTRAL_X, NEUTRAL_Y)

    input("Place ball near center, press Enter... ")
    wait_for_ball(tracker)
    print()

    # ── Test 1: Tilt servo X ────────────────────────────────────────
    print("  Test 1: Tilting X servo...")
    delta_x = tilt_test(servo, tracker, "x", TILT_AMOUNT)
    if delta_x is None:
        print("  ERROR: Ball lost during X tilt test. Try again.")
        tracker.stop()
        return

    dx1, dy1 = delta_x
    print(f"    Ball moved: dx={dx1:+.0f}, dy={dy1:+.0f}")
    time.sleep(1.5)

    # ── Test 2: Tilt servo Y ────────────────────────────────────────
    print("  Test 2: Tilting Y servo...")
    delta_y = tilt_test(servo, tracker, "y", TILT_AMOUNT)
    if delta_y is None:
        print("  ERROR: Ball lost during Y tilt test. Try again.")
        tracker.stop()
        return

    dx2, dy2 = delta_y
    print(f"    Ball moved: dx={dx2:+.0f}, dy={dy2:+.0f}")

    # ── Determine configuration ─────────────────────────────────────
    mag1 = math.hypot(dx1, dy1)
    mag2 = math.hypot(dx2, dy2)

    if mag1 < MIN_MOVEMENT or mag2 < MIN_MOVEMENT:
        print(f"\n  WARNING: Movement too small "
              f"(mag1={mag1:.0f}, mag2={mag2:.0f}).")
        tracker.stop()
        return

    x_servo_affects_cam_x = abs(dx1) > abs(dy1)
    y_servo_affects_cam_y = abs(dy2) > abs(dx2)

    if x_servo_affects_cam_x and y_servo_affects_cam_y:
        swap = False
        invert_x = dx1 < 0
        invert_y = dy2 < 0
    elif (not x_servo_affects_cam_x) and (not y_servo_affects_cam_y):
        swap = True
        invert_x = dy1 < 0
        invert_y = dx2 < 0
    else:
        print("\n  WARNING: Inconsistent axis mapping. Using no-swap.")
        swap = False
        invert_x = dx1 < 0
        invert_y = dy2 < 0

    print(f"\n  Detected: {'swap' if swap else 'norm'}, "
          f"invert_x={invert_x}, invert_y={invert_y}")

    # ── Verify with PID ─────────────────────────────────────────────
    print(f"\n  Verifying — 5-second balance test...")
    input("  Place ball near center, press Enter... ")
    wait_for_ball(tracker)

    passed, avg_err = verify_config(servo, tracker, swap, invert_x, invert_y)

    if passed:
        print(f"  Verification passed! (avg error: {avg_err:.0f}px)")
    else:
        print(f"  WARNING: Ball didn't stay on. Avg error: {avg_err:.0f}px")
        print("  Saving anyway — you can re-run calibration.")

    # ── Save ─────────────────────────────────────────────────────────
    cal = {
        "swap_axes": swap,
        "invert_x": invert_x,
        "invert_y": invert_y,
        "neutral_x": NEUTRAL_X,
        "neutral_y": NEUTRAL_Y,
        "suggested_kp": 0.25,
    }
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(cal, f, indent=2)

    print(f"\n  Saved to {CALIBRATION_FILE}")
    print(f"  Run:  python main.py --mode 1")

    tracker.stop()


def load_calibration():
    """Load saved calibration. Returns dict or None."""
    try:
        with open(CALIBRATION_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


if __name__ == "__main__":
    main()
