# servo_calibrate.py
# Interactive servo calibration — use arrow keys to find min/max pulse widths.

import board
import busio
from adafruit_pca9685 import PCA9685
import sys
import tty
import termios

PWM_FREQ = 50
X_CHANNEL = 0
Y_CHANNEL = 1
STEP_SMALL = 10    # µs per arrow press
STEP_BIG = 50      # µs per shift+arrow (Page Up/Down)

def us_to_duty(pulse_us):
    period_us = 1_000_000 / PWM_FREQ
    return int(pulse_us / period_us * 0xFFFF)

def set_pulse(pca, channel, pulse_us):
    pca.channels[channel].duty_cycle = us_to_duty(pulse_us)

def get_key():
    """Read a single keypress, handling arrow keys and special keys."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            seq = sys.stdin.read(2)
            if seq == '[A': return 'up'
            if seq == '[B': return 'down'
            if seq == '[5': sys.stdin.read(1); return 'pgup'
            if seq == '[6': sys.stdin.read(1); return 'pgdn'
            return 'esc'
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def calibrate_channel(pca, channel, name):
    pulse = 1500
    set_pulse(pca, channel, pulse)

    print(f"\n{'='*50}")
    print(f"  Calibrating {name} axis (channel {channel})")
    print(f"{'='*50}")
    print(f"  Up/Down arrow : adjust by {STEP_SMALL} µs")
    print(f"  Page Up/Down  : adjust by {STEP_BIG} µs")
    print(f"  Press 1       : save as 0° (min)")
    print(f"  Press 2       : save as 180° (max)")
    print(f"  Press q       : skip this channel")
    print(f"{'='*50}")

    saved_min = None
    saved_max = None

    while True:
        status = f"  Pulse: {pulse:>5} µs"
        if saved_min is not None:
            status += f"  |  0° = {saved_min} µs"
        if saved_max is not None:
            status += f"  |  180° = {saved_max} µs"
        print(f"\r{status}          ", end='', flush=True)

        key = get_key()
        if key == 'up':
            pulse = min(2600, pulse + STEP_SMALL)
        elif key == 'down':
            pulse = max(400, pulse - STEP_SMALL)
        elif key == 'pgup':
            pulse = min(2600, pulse + STEP_BIG)
        elif key == 'pgdn':
            pulse = max(400, pulse - STEP_BIG)
        elif key == '1':
            saved_min = pulse
            print(f"\n  >> Saved 0° = {pulse} µs")
        elif key == '2':
            saved_max = pulse
            print(f"\n  >> Saved 180° = {pulse} µs")
        elif key == 'q' or (saved_min and saved_max):
            if saved_min and saved_max:
                if key == '1' or key == '2':
                    pass
                print(f"\n  >> Both saved! Moving on.")
            break

        set_pulse(pca, channel, pulse)

    set_pulse(pca, channel, 1500)
    return saved_min, saved_max

def main():
    i2c = busio.I2C(board.SCL, board.SDA)
    pca = PCA9685(i2c)
    pca.frequency = PWM_FREQ

    print("Servo Calibration Tool")
    print("Move each servo to its 0° and 180° positions.\n")

    x_min, x_max = calibrate_channel(pca, X_CHANNEL, "X")
    y_min, y_max = calibrate_channel(pca, Y_CHANNEL, "Y")

    print(f"\n{'='*50}")
    print("  Results:")
    if x_min and x_max:
        print(f"    X axis: min_pulse={x_min}, max_pulse={x_max}")
    if y_min and y_max:
        print(f"    Y axis: min_pulse={y_min}, max_pulse={y_max}")
    print(f"\n  Update servo.py with:")
    min_p = min(x_min or 500, y_min or 500)
    max_p = max(x_max or 2500, y_max or 2500)
    print(f"    Servo(min_pulse={min_p}, max_pulse={max_p})")
    print(f"{'='*50}")

    pca.deinit()

if __name__ == "__main__":
    main()
