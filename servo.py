from adafruit_servokit import ServoKit
import time


class Servo:
    """
    Abstraction layer for controlling X and Y servos via PCA9685.
    Maps PID outputs to safe servo angles with neutral offsets.
    """

    def __init__(self, x_channel=0, y_channel=1,
                 min_angle=0, max_angle=180,
                 neutral_x=90, neutral_y=90,
                 pwm_channels=16,
                 min_pulse=500, max_pulse=2500,
                 invert_x=False, invert_y=False,
                 debug=False):
        self.kit = ServoKit(channels=pwm_channels)
        self.x_channel = x_channel
        self.y_channel = y_channel
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.neutral_x = neutral_x
        self.neutral_y = neutral_y
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.debug = debug

        # Compute symmetric deflection limits from neutral position
        self.max_defl_x = min(self.neutral_x - self.min_angle,
                              self.max_angle - self.neutral_x)
        self.max_defl_y = min(self.neutral_y - self.min_angle,
                              self.max_angle - self.neutral_y)

        if self.max_defl_x < 20:
            print(f"  WARNING: X effective deflection only {self.max_defl_x:.1f}° "
                  f"(neutral={self.neutral_x:.1f}, limits=[{self.min_angle}, {self.max_angle}])")
        if self.max_defl_y < 20:
            print(f"  WARNING: Y effective deflection only {self.max_defl_y:.1f}° "
                  f"(neutral={self.neutral_y:.1f}, limits=[{self.min_angle}, {self.max_angle}])")

        self.kit.servo[self.x_channel].set_pulse_width_range(min_pulse, max_pulse)
        self.kit.servo[self.y_channel].set_pulse_width_range(min_pulse, max_pulse)

        self.set_angles(self.neutral_x, self.neutral_y)

    def set_angles(self, angle_x, angle_y):
        """Set servo angles, clamped to [min_angle, max_angle]."""
        angle_x = max(self.min_angle, min(self.max_angle, angle_x))
        angle_y = max(self.min_angle, min(self.max_angle, angle_y))
        self.kit.servo[self.x_channel].angle = angle_x
        self.kit.servo[self.y_channel].angle = angle_y

    def move_by_pid(self, control_x, control_y):
        """
        Apply PID corrections relative to neutral.

        control_x / control_y are signed degree offsets.
        Positive control_x tilts one way; invert_x flips the sign.
        """
        sign_x = -1 if self.invert_x else 1
        sign_y = -1 if self.invert_y else 1

        angle_x = self.neutral_x + sign_x * control_x
        angle_y = self.neutral_y + sign_y * control_y

        if self.debug:
            print(f"[Servo] ctrl=({control_x:+.1f}, {control_y:+.1f})  "
                  f"angle=({angle_x:.1f}, {angle_y:.1f})")

        self.set_angles(angle_x, angle_y)

    def center(self):
        """Return servos to neutral position."""
        self.set_angles(self.neutral_x, self.neutral_y)


def find_limits():
    """Interactively sweep each servo to find its physical angle limits.

    Starts at neutral (90°) and lets the user nudge the angle with
    arrow keys.  Stop when the servo buzzes/stalls or the platform
    hits a mechanical stop.  Records min and max for each axis.
    """
    import sys, tty, termios

    def get_key():
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            if ch == '\x1b':
                seq = sys.stdin.read(2)
                if seq == '[A': return 'up'
                if seq == '[B': return 'down'
                return 'esc'
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    print("Initializing servos (full 0-180 range, no software clamp)...")
    servo = Servo(min_angle=0, max_angle=180,
                  min_pulse=500, max_pulse=2500)
    time.sleep(1)

    results = {}
    for axis, ch in [("X", servo.x_channel), ("Y", servo.y_channel)]:
        angle = 90.0
        saved_min = None
        saved_max = None

        print(f"\n{'='*52}")
        print(f"  {axis} axis  (channel {ch})")
        print(f"{'='*52}")
        print(f"  Up/Down arrow : ±1°")
        print(f"  m             : mark current angle as MIN")
        print(f"  M             : mark current angle as MAX")
        print(f"  n             : jump back to 90° (neutral)")
        print(f"  q             : done with this axis")
        print(f"{'='*52}")
        print(f"  Listen for buzzing — that's the mechanical limit.")
        print(f"  Go slowly near the extremes.\n")

        while True:
            status = f"\r  angle = {angle:5.1f}°"
            if saved_min is not None:
                status += f"   MIN = {saved_min:.1f}°"
            if saved_max is not None:
                status += f"   MAX = {saved_max:.1f}°"
            print(status + "        ", end="", flush=True)

            if axis == "X":
                servo.kit.servo[ch].angle = angle
            else:
                servo.kit.servo[ch].angle = angle

            key = get_key()
            if key == 'up':
                angle = min(180.0, angle + 1.0)
            elif key == 'down':
                angle = max(0.0, angle - 1.0)
            elif key == 'm':
                saved_min = angle
                print(f"\n  >> MIN = {angle:.1f}°")
            elif key == 'M':
                saved_max = angle
                print(f"\n  >> MAX = {angle:.1f}°")
            elif key == 'n':
                angle = 90.0
            elif key in ('q', 'esc'):
                break

        servo.kit.servo[ch].angle = 90
        results[axis] = (saved_min, saved_max)

    print(f"\n{'='*52}")
    print("  Results:")
    for axis in ("X", "Y"):
        mn, mx = results.get(axis, (None, None))
        if mn is not None and mx is not None:
            print(f"    {axis}: min={mn:.1f}°  max={mx:.1f}°  "
                  f"(range={mx - mn:.1f}°)")
        else:
            print(f"    {axis}: incomplete (min={mn}, max={mx})")
    print(f"\n  To use these, update config.py:")
    x_mn, x_mx = results.get("X", (None, None))
    y_mn, y_mx = results.get("Y", (None, None))
    safe_min = max(x_mn or 30, y_mn or 30)
    safe_max = min(x_mx or 160, y_mx or 160)
    print(f"    SERVO_MIN = {safe_min:.0f}")
    print(f"    SERVO_MAX = {safe_max:.0f}")
    print(f"{'='*52}")

    servo.center()
    print("Done.")


def main():
    print("Initializing servos...")
    servo = Servo(min_pulse=470, max_pulse=2450)
    time.sleep(1)

    print("Both servos -> 0°")
    servo.set_angles(0, 0)
    input("Press Enter for 90°...")

    print("Both servos -> 90°")
    servo.set_angles(90, 90)
    input("Press Enter for 180°...")

    print("Both servos -> 180°")
    servo.set_angles(180, 180)
    input("Press Enter to finish...")

    print("Returning to 90°")
    servo.center()
    print("Done.")


if __name__ == "__main__":
    import sys
    if "--find-limits" in sys.argv:
        find_limits()
    else:
        main()
