#!/usr/bin/env python3
"""
Ball-balancing platform controller.

Modes
-----
1  Balance   — Hold the ball at the platform center.
2  Shape     — Guide the ball along a closed shape (circle, heart, star, …).
3  Laser     — Ball chases a hand-held green laser pointer.

Usage
-----
    python main.py                          # interactive menu
    python main.py --mode 1                 # balance at center
    python main.py --mode 2 --shape heart   # trace a heart
    python main.py --mode 3                 # laser-follow
    python main.py --mode 1 --debug         # verbose PID / servo prints
    python main.py --mode 1 --display       # live OpenCV debug window
"""

import argparse
import json
import math
import sys
import time

from camera import BallTracker
from config import (
    KP, KI, KD, SHAPE_SCALE, SHAPE_NUM_POINTS, SHAPE_PERIOD,
    POLY_VMAX, POLY_RAMP_FRACTION,
    PID_DEADBAND, PID_DERIVATIVE_FILTER, PID_INTEGRAL_CLAMP,
    PID_TRACKING_TIME_CONST, PID_VELOCITY_DEADBAND,
    PID_GAIN_BOOST_THRESHOLD, PID_GAIN_BOOST_MAX, PID_GAIN_BOOST_RAMP,
    SERVO_X_CH, SERVO_Y_CH, SERVO_MIN, SERVO_MAX,
    NEUTRAL_X, NEUTRAL_Y, MIN_PULSE, MAX_PULSE,
    CAMERA_RES, CAMERA_ROI, CAMERA_FPS, CALIBRATION_FILE,
)
from controller import BalanceController
from laser import run_laser_follow
from pid import PID
from servo import Servo
from shapes import SHAPES, star_vertices


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Ball-balancing platform")
    p.add_argument("--mode", type=int, choices=[1, 2, 3],
                   help="1=balance  2=shape  3=laser")
    p.add_argument("--shape", default="circle",
                   help="Shape for mode 2: circle, heart, star, figure_eight, "
                        "or a number (3=triangle, 4=square, etc.)")
    p.add_argument("--scale", type=float, default=SHAPE_SCALE,
                   help="Shape scale in pixels (default: %(default)s)")
    p.add_argument("--vmax", type=float, default=POLY_VMAX,
                   help="Peak target speed in px/s for polygon mode "
                        "(default: %(default)s). Higher = straighter edges "
                        "via ball momentum, but more overshoot risk.")
    p.add_argument("--ramp-fraction", type=float, default=POLY_RAMP_FRACTION,
                   help="Fraction of each edge's duration spent on the "
                        "cosine ramp at each end (default: %(default)s). "
                        "Lower = longer plateau at v_max, faster edges, "
                        "same corner smoothness. Clamped to [0.05, 0.5].")
    p.add_argument("--period", type=float, default=SHAPE_PERIOD,
                   help="Seconds per full loop for curve shapes (circle, "
                        "heart, star, figure_eight). Default: %(default)s. "
                        "Lower = faster trace.")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                   help="Camera ROI for platform region")
    p.add_argument("--kp", type=float, default=KP)
    p.add_argument("--ki", type=float, default=KI)
    p.add_argument("--kd", type=float, default=KD)
    p.add_argument("--invert-x", action="store_true", default=True,
                   help="Flip servo X direction (default: True)")
    p.add_argument("--no-invert-x", dest="invert_x", action="store_false",
                   help="Don't flip servo X direction")
    p.add_argument("--invert-y", action="store_true",
                   help="Flip servo Y direction")
    p.add_argument("--debug", action="store_true",
                   help="Print PID / servo values every loop")
    p.add_argument("--display", action="store_true",
                   help="Show live OpenCV debug window")
    return p.parse_args()


def interactive_menu():
    """Prompt the user to choose a mode (and shape if applicable)."""
    print("\n╔══════════════════════════════════╗")
    print("║   Ball-Balancing Platform        ║")
    print("╠══════════════════════════════════╣")
    print("║  1 — Balance (hold at center)    ║")
    print("║  2 — Shape tracing               ║")
    print("║  3 — Laser following              ║")
    print("║  q — Quit                         ║")
    print("╚══════════════════════════════════╝")

    while True:
        choice = input("\nSelect mode: ").strip().lower()
        if choice == "q":
            sys.exit(0)
        if choice in ("1", "2", "3"):
            break
        print("  Invalid — enter 1, 2, 3, or q.")

    mode = int(choice)
    shape_name = "circle"

    if mode == 2:
        names = ", ".join(SHAPES.keys())
        shape_name = input(f"  Shape [{names}, or number for polygon] "
                           f"(default circle): ").strip()
        if not shape_name:
            shape_name = "circle"

    return mode, shape_name


def load_calibration():
    """Load saved calibration if it exists."""
    try:
        with open(CALIBRATION_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


# ────────────────────────────────────────────────────────────────────
# Startup & dispatch
# ────────────────────────────────────────────────────────────────────

def run(args):
    # --- Determine mode ---------------------------------------------------
    if args.mode is not None:
        mode = args.mode
        shape_name = args.shape
    else:
        mode, shape_name = interactive_menu()

    print(f"\nMode {mode}")

    # --- Init camera ------------------------------------------------------
    print("Initializing camera...")
    roi = tuple(args.roi) if args.roi else CAMERA_ROI
    tracker = BallTracker(resolution=CAMERA_RES, roi=roi, fps=CAMERA_FPS)
    tracker.start()
    time.sleep(1.0)

    # --- Init servos ------------------------------------------------------
    print("Initializing servos...")
    servo = Servo(
        x_channel=SERVO_X_CH, y_channel=SERVO_Y_CH,
        min_angle=SERVO_MIN, max_angle=SERVO_MAX,
        neutral_x=NEUTRAL_X, neutral_y=NEUTRAL_Y,
        min_pulse=MIN_PULSE, max_pulse=MAX_PULSE,
        debug=args.debug,
    )

    # --- Load calibration -------------------------------------------------
    cal = load_calibration()
    swap_axes = False
    if cal is not None:
        swap_axes = cal.get("swap_axes", False)
        servo.invert_x = cal.get("invert_x", False)
        servo.invert_y = cal.get("invert_y", False)
        print(f"Loaded calibration: swap={swap_axes}, "
              f"invert_x={servo.invert_x}, invert_y={servo.invert_y}")
    else:
        print("No calibration.json — using defaults "
              "(run calibrate.py to change)")

    # --- Init PID ---------------------------------------------------------
    eff_x = servo.max_defl_x
    eff_y = servo.max_defl_y
    print(f"PID: kp={args.kp}, ki={args.ki}, kd={args.kd}  "
          f"deflection: X=±{eff_x:.1f}°, Y=±{eff_y:.1f}°")
    pid_x = PID(kp=args.kp, ki=args.ki, kd=args.kd,
                output_limits=(-eff_x, eff_x),
                derivative_filter=PID_DERIVATIVE_FILTER,
                integral_clamp=PID_INTEGRAL_CLAMP,
                deadband=PID_DEADBAND,
                tracking_time_const=PID_TRACKING_TIME_CONST,
                gain_boost_threshold=PID_GAIN_BOOST_THRESHOLD,
                gain_boost_max=PID_GAIN_BOOST_MAX,
                gain_boost_ramp=PID_GAIN_BOOST_RAMP,
                velocity_deadband=PID_VELOCITY_DEADBAND,
                debug=args.debug)
    pid_y = PID(kp=args.kp, ki=args.ki, kd=args.kd,
                output_limits=(-eff_y, eff_y),
                derivative_filter=PID_DERIVATIVE_FILTER,
                integral_clamp=PID_INTEGRAL_CLAMP,
                deadband=PID_DEADBAND,
                tracking_time_const=PID_TRACKING_TIME_CONST,
                gain_boost_threshold=PID_GAIN_BOOST_THRESHOLD,
                gain_boost_max=PID_GAIN_BOOST_MAX,
                gain_boost_ramp=PID_GAIN_BOOST_RAMP,
                velocity_deadband=PID_VELOCITY_DEADBAND,
                debug=args.debug)

    # --- Mode 3: laser ----------------------------------------------------
    if mode == 3:
        run_laser_follow(tracker=tracker, servo=servo,
                         pid_x=pid_x, pid_y=pid_y,
                         swap_axes=swap_axes, debug=args.debug)
        return

    # --- Build controller -------------------------------------------------
    ctrl = BalanceController(
        tracker=tracker, servo=servo,
        pid_x=pid_x, pid_y=pid_y,
        swap_axes=swap_axes,
        debug=args.debug, display=args.display,
    )

    # --- Mode 1: balance --------------------------------------------------
    if mode == 1:
        ctrl.run_balance()
        return

    # --- Mode 2: shape ----------------------------------------------------
    poly_vertices = None
    waypoints = None

    if shape_name.isdigit():
        sides = int(shape_name)
        # Orient polygons the way users expect: odd-sided shapes have a
        # vertex at the top (triangle, pentagon point up), even-sided
        # shapes are axis-aligned (sides=4 becomes a real square, not a
        # diamond; sides=6 is a flat-top hexagon).  Edges along the
        # world axes are much easier for the PID to track than diagonals.
        phase = -math.pi / 2
        if sides % 2 == 0:
            phase += math.pi / sides
        poly_vertices = [
            (args.scale * math.cos(2 * math.pi * i / sides + phase),
             args.scale * math.sin(2 * math.pi * i / sides + phase))
            for i in range(sides)
        ]
        edge_len = 2 * args.scale * math.sin(math.pi / sides)
        shape_name = f"{sides}-gon"
        print(f"  Shape '{shape_name}' — {sides} vertices, "
              f"scale={args.scale} px, edge={edge_len:.0f}px")
    elif shape_name == "star":
        poly_vertices = star_vertices(scale=args.scale)
        waypoints = SHAPES[shape_name](scale=args.scale,
                                       num_points=SHAPE_NUM_POINTS)
        print(f"  Shape '{shape_name}' — {len(poly_vertices)} vertices, "
              f"scale={args.scale} px")
    elif shape_name in SHAPES:
        waypoints = SHAPES[shape_name](scale=args.scale,
                                       num_points=SHAPE_NUM_POINTS)
        print(f"  Shape '{shape_name}' — {len(waypoints)} waypoints, "
              f"scale={args.scale} px, period={args.period}s")
    else:
        print(f"  Unknown shape '{shape_name}', using circle.")
        shape_name = "circle"
        waypoints = SHAPES["circle"](scale=args.scale,
                                     num_points=SHAPE_NUM_POINTS)

    circle_radius = args.scale if shape_name == "circle" else None
    ctrl.run_shape(shape_name, poly_vertices=poly_vertices,
                   waypoints=waypoints, poly_vmax=args.vmax,
                   poly_ramp_fraction=args.ramp_fraction,
                   curve_period=args.period,
                   circle_radius=circle_radius,
                   curve_scale=args.scale)


if __name__ == "__main__":
    run(parse_args())
