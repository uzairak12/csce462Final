#!/usr/bin/env python3
"""
Laser-follow mode for the ball-balancing platform.

The ball chases a hand-held green laser pointer detected by the overhead
camera.  When the laser disappears briefly the system holds the last
known target; after a timeout it returns the ball to center.

Standalone:
    python laser.py
    python laser.py --debug

Or imported from main.py:
    from laser import run_laser_follow
    run_laser_follow(tracker, servo, pid_x, pid_y, swap_axes=False)
"""

import argparse
import json
import math
import time

from camera import BallTracker
from config import (
    SERVO_X_CH, SERVO_Y_CH, SERVO_MIN, SERVO_MAX,
    NEUTRAL_X, NEUTRAL_Y, MIN_PULSE, MAX_PULSE,
    CAMERA_RES, CAMERA_ROI, CAMERA_FPS,
    KP, KI, KD, LOOP_HZ,
    PID_DEADBAND, PID_DERIVATIVE_FILTER, PID_INTEGRAL_CLAMP,
    PID_VELOCITY_DEADBAND,
    BALL_LOST_CENTER_DELAY, BALL_OFF_PLATFORM_TIME,
    LASER_LOST_TIMEOUT, LASER_TARGET_SAFE_FRAC,
    LASER_OBSCURES_BALL_RADIUS, CALIBRATION_FILE,
)
from controller import BallFilter
from pid import PID
from servo import Servo


def run_laser_follow(tracker=None, servo=None, pid_x=None, pid_y=None,
                     swap_axes=False, debug=False):
    """Run the laser-follow control loop until Ctrl-C."""
    owns_tracker = tracker is None
    owns_servo = servo is None

    # ── Load calibration ─────────────────────────────────────────────
    invert_x = False
    invert_y = False
    kp = KP

    try:
        with open(CALIBRATION_FILE) as f:
            cal = json.load(f)
        invert_x = cal.get("invert_x", False)
        invert_y = cal.get("invert_y", False)
        swap_axes = cal.get("swap_axes", swap_axes)
        kp = cal.get("suggested_kp", KP)
        print("Loaded calibration.json")
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        print("No calibration.json — run calibrate.py first")

    # ── Init hardware (only if not provided) ─────────────────────────
    if tracker is None:
        print("Initializing camera...")
        tracker = BallTracker(resolution=CAMERA_RES, roi=CAMERA_ROI,
                              fps=CAMERA_FPS)
        tracker.start()
        time.sleep(1.0)

    if servo is None:
        print("Initializing servos...")
        servo = Servo(
            x_channel=SERVO_X_CH, y_channel=SERVO_Y_CH,
            min_angle=SERVO_MIN, max_angle=SERVO_MAX,
            neutral_x=NEUTRAL_X, neutral_y=NEUTRAL_Y,
            min_pulse=MIN_PULSE, max_pulse=MAX_PULSE,
            invert_x=invert_x, invert_y=invert_y,
            debug=debug,
        )
    servo.center()

    if pid_x is None:
        eff_x = servo.max_defl_x
        eff_y = servo.max_defl_y
        pid_x = PID(kp=kp, ki=KI, kd=KD,
                     output_limits=(-eff_x, eff_x),
                     derivative_filter=PID_DERIVATIVE_FILTER,
                     integral_clamp=PID_INTEGRAL_CLAMP,
                     deadband=PID_DEADBAND,
                     velocity_deadband=PID_VELOCITY_DEADBAND,
                     debug=debug)
        pid_y = PID(kp=kp, ki=KI, kd=KD,
                     output_limits=(-eff_y, eff_y),
                     derivative_filter=PID_DERIVATIVE_FILTER,
                     integral_clamp=PID_INTEGRAL_CLAMP,
                     deadband=PID_DEADBAND,
                     velocity_deadband=PID_VELOCITY_DEADBAND,
                     debug=debug)

    # ── State ────────────────────────────────────────────────────────
    ball = BallFilter()
    target_x, target_y = 0.0, 0.0
    laser_last_seen = 0.0
    loop_period = 1.0 / LOOP_HZ

    # Safe zone for the commanded target — ball never asked to chase
    # a laser pointed at the edge.  Computed from the ROI so it scales
    # with whatever CAMERA_ROI is calibrated to.
    safe_half_w = (CAMERA_ROI[2] // 2) * LASER_TARGET_SAFE_FRAC
    safe_half_h = (CAMERA_ROI[3] // 2) * LASER_TARGET_SAFE_FRAC

    print(f"Laser-follow mode — {LOOP_HZ} Hz — Ctrl+C to stop")
    print(f"Laser target clamped to ±({safe_half_w:.0f}, {safe_half_h:.0f}) px "
          f"from center (ROI half: {CAMERA_ROI[2]//2}, {CAMERA_ROI[3]//2})\n")

    # ── Control loop ─────────────────────────────────────────────────
    try:
        while True:
            t_start = time.time()
            now = t_start

            ball_pos, laser_pos = tracker.get_positions()

            # Laser-near-ball fallback.  A bright (Class 3a) laser
            # within ~one ball diameter of the ball corrupts the
            # orange HSV mask two ways:
            #   (a) completely — ball mask is empty, `ball_pos` is
            #       None.  Check last-known ball position.
            #   (b) partially — ball mask is lopsided (the side
            #       facing the laser is washed out), so the detected
            #       centroid shifts toward the lit side.  Feeding
            #       those shifted positions to the PID makes the
            #       servos jitter.  Check the detection vs laser.
            # In both cases, if the laser is within
            # LASER_OBSCURES_BALL_RADIUS of *either* the current
            # detection or the last confirmed ball position, the
            # laser position is the more reliable ball estimate.
            # (In mode 3 the ball *chases* the laser, so ball ≈ laser
            # is exactly the successful state.)
            if laser_pos is not None:
                lx, ly = laser_pos
                near_laser = False
                if ball_pos is not None:
                    if math.hypot(ball_pos[0] - lx,
                                  ball_pos[1] - ly) \
                            < LASER_OBSCURES_BALL_RADIUS:
                        near_laser = True
                elif ball.initialized:
                    if math.hypot(ball.x - lx, ball.y - ly) \
                            < LASER_OBSCURES_BALL_RADIUS:
                        near_laser = True
                if near_laser:
                    ball_pos = laser_pos

            filtered = ball.update(ball_pos, now)

            # ── Ball lost ────────────────────────────────────────────
            if filtered is None:
                lost = ball.lost_duration
                if lost > BALL_OFF_PLATFORM_TIME:
                    servo.center()
                    pid_x.reset()
                    pid_y.reset()
                    ball.reset()
                    print("\rBall off platform — place it back near center",
                          end="", flush=True)
                    wait_start = time.time()
                    while True:
                        if time.time() - wait_start > 60.0:
                            print("\nTimeout. Exiting.")
                            raise KeyboardInterrupt
                        time.sleep(0.05)
                        pos = tracker.get_ball_position()
                        if pos is not None:
                            time.sleep(0.5)
                            ball.x, ball.y = pos
                            ball.initialized = True
                            ball.last_seen = time.time()
                            pid_x.reset()
                            pid_y.reset()
                            print("\rBall detected — resuming"
                                  + " " * 30, flush=True)
                            break
                    continue
                elif lost > BALL_LOST_CENTER_DELAY:
                    servo.center()
                    pid_x.reset()
                    pid_y.reset()
                    _sleep_remainder(t_start, loop_period)
                    continue

            bx, by = ball.x, ball.y

            # ── Update target from laser ─────────────────────────────
            # Clamp the commanded target to the safe zone so the ball
            # is never asked to go off the platform, no matter where
            # the user points the laser.
            if laser_pos is not None:
                laser_last_seen = now
                lx, ly = laser_pos
                target_x = max(-safe_half_w, min(safe_half_w, lx))
                target_y = max(-safe_half_h, min(safe_half_h, ly))
            elif now - laser_last_seen > LASER_LOST_TIMEOUT:
                target_x, target_y = 0.0, 0.0

            # ── PID + actuate ────────────────────────────────────────
            # D-on-measurement — see controller.py for rationale.
            cx = pid_x.compute(target_x, bx,
                               measurement_derivative=ball.vx)
            cy = pid_y.compute(target_y, by,
                               measurement_derivative=ball.vy)
            if swap_axes:
                cx, cy = cy, cx
            servo.move_by_pid(cx, cy)

            # ── Status line ──────────────────────────────────────────
            if not debug and int(now * 2) != int((now - 0.02) * 2):
                err = math.hypot(bx - target_x, by - target_y)
                laser_status = "LOCKED" if laser_pos is not None else "lost"
                print(f"\r  err={err:5.1f}px  "
                      f"ball=({bx:+6.1f},{by:+6.1f})  "
                      f"target=({target_x:+6.1f},{target_y:+6.1f})  "
                      f"laser={laser_status}", end="")

            _sleep_remainder(t_start, loop_period)

    except KeyboardInterrupt:
        print("\nStopping laser-follow mode...")
    finally:
        servo.center()
        if owns_tracker:
            tracker.stop()
        print("Done.")


def _sleep_remainder(t_start, period):
    elapsed = time.time() - t_start
    if elapsed < period:
        time.sleep(period - elapsed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Laser-follow mode (standalone)")
    p.add_argument("--debug", action="store_true")
    run_laser_follow(debug=p.parse_args().debug)
