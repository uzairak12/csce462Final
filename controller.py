"""
Core control logic for the ball-balancing platform.

Classes
-------
BallFilter       — EMA smoothing + jump rejection for raw ball positions.
PolygonTracer    — State machine that guides the ball along polygon edges.
CurveTracer      — Time-based waypoint tracker for smooth curves.
BalanceController — Main 30 Hz control loop (modes 1 & 2).
"""

import bisect
import math
import time

import cv2

from config import (
    CAMERA_ROI, LOOP_HZ,
    SMOOTHING_ALPHA, MAX_JUMP_PX, VEL_SMOOTHING_ALPHA,
    BALL_FILTER_EDGE_MARGIN_PX,
    BALL_LOST_CENTER_DELAY, BALL_OFF_PLATFORM_TIME,
    SHAPE_PERIOD, SHAPE_MAX_LEAD, SHAPE_NUM_POINTS,
    PARAMETRIC_NUM_SAMPLES, PARAMETRIC_MAX_ACCEL,
    POLY_VMAX, POLY_ERROR_CAP, POLY_VEL_FF, POLY_ACC_FF, POLY_RAMP_FRACTION,
    POLY_STALL_TIMEOUT,
    CIRCLE_VMAX, CIRCLE_LOOKAHEAD,
    APPROACH_DURATION,
    DITHER_AMP_DEG, DITHER_FREQ_HZ,
    DITHER_VEL_THRESH, DITHER_ERR_THRESH, DITHER_ONSET_DELAY,
    SERVO_OUTPUT_ALPHA, CONTOUR_W_TANG, CONTOUR_W_NORM,
    ILC_LEARNING_GAIN, ILC_FORGETTING, ILC_NUM_BINS,
    ILC_MAX_CORRECTION_DEG, ILC_SMOOTHING_PASSES,
    DISPLAY_EVERY_N,
)
from shapes import PARAMETRIC_SHAPES


def _pid_pause(*pids):
    """Pause PID without losing the integral.

    Full pid.reset() wipes the integral — which on an unlevel platform
    is the accumulated tilt that compensates for gravity.  Losing it
    forces the ball to roll away every time it's replaced, until the
    integral rebuilds.  This variant preserves the integral and only
    clears derivative/timing state that would otherwise spike on the
    next call.  Use for *brief* blinks (<1.5 s) where the platform
    hasn't physically changed — the integral is still gravity comp for
    the same tilt.
    """
    for p in pids:
        p.derivative = 0.0
        p.previous_error = 0.0
        p.previous_time = None


def _pid_full_reset(*pids):
    """Full reset — integral wiped too.

    Use when the ball has been off-platform long enough that any
    accumulated integral is suspect: the user probably moved the ball
    (or the platform) and whatever bias the integral was compensating
    for no longer applies.  Gravity comp rebuilds in a few seconds of
    control — worth it to avoid carrying a stale bias that makes the
    platform tilt aggressively toward one side with the ball already
    centered.
    """
    for p in pids:
        p.reset()


# ────────────────────────────────────────────────────────────────────
# Ball position filter
# ────────────────────────────────────────────────────────────────────

class BallFilter:
    """EMA position + velocity estimate, with velocity-aware jump reject.

    Velocity is estimated by differencing *raw* positions (unbiased) and
    smoothing with a second EMA.  It is **not** currently fed back into
    the PID — feeding `x + vx·τ` to the PID causes the D-term to also
    amplify acceleration (since `d(x+vx·τ)/dt = vx + τ·ax`), which at
    large tilt = large `ax` = error-dependent shudder.  Velocity is kept
    for logging and as a building block for future feedforward control.

    Jump rejection compares a new reading to the position predicted from
    the last state rather than raw Δx.  Stationary ball → identical to
    the old code; moving ball → legitimate motion no longer flagged as
    a glitch.
    """

    def __init__(self, roi=CAMERA_ROI, alpha=SMOOTHING_ALPHA,
                 max_jump=MAX_JUMP_PX,
                 vel_alpha=VEL_SMOOTHING_ALPHA,
                 edge_margin=BALL_FILTER_EDGE_MARGIN_PX):
        self.alpha = alpha
        self.max_jump = max_jump
        self.vel_alpha = vel_alpha
        # Camera already crops to ROI before detection, so readings are
        # bounded by the ROI half-dimensions.  A zero edge_margin means
        # "accept anything the detector produces" — the detector's own
        # circularity + area filters reject truncated/partial balls.
        self.roi_half_w = roi[2] // 2 - edge_margin
        self.roi_half_h = roi[3] // 2 - edge_margin

        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.initialized = False
        self.last_seen = time.time()
        self.previous_time = None
        self._prev_raw_x = 0.0
        self._prev_raw_y = 0.0

    def update(self, raw_pos, now=None):
        """Feed a raw (x, y) or None.  Returns filtered (x, y) or None."""
        if now is None:
            now = time.time()

        if raw_pos is None:
            return None

        rx, ry = raw_pos

        # Near ROI edge → about to fall off
        if abs(rx) > self.roi_half_w or abs(ry) > self.roi_half_h:
            return None

        # Velocity-aware jump rejection: compare raw reading to a
        # one-step-ahead prediction.  Stationary ball → same as raw-Δ
        # check; moving ball → legitimate motion is allowed through.
        if self.initialized and self.previous_time is not None:
            dt = now - self.previous_time
            if 0 < dt < 0.1:
                ex = self.x + self.vx * dt
                ey = self.y + self.vy * dt
                if math.hypot(rx - ex, ry - ey) > self.max_jump:
                    return None

        # Accept reading
        self.last_seen = now
        if not self.initialized:
            self.x, self.y = rx, ry
            self.vx = self.vy = 0.0
            self.initialized = True
        else:
            self.x += self.alpha * (rx - self.x)
            self.y += self.alpha * (ry - self.y)
            if self.previous_time is not None:
                dt = now - self.previous_time
                if 1e-4 < dt < 0.1:
                    # Differentiate *raw* positions — unbiased estimate
                    # of physical velocity.  EMA smooths the noise.
                    raw_vx = (rx - self._prev_raw_x) / dt
                    raw_vy = (ry - self._prev_raw_y) / dt
                    self.vx += self.vel_alpha * (raw_vx - self.vx)
                    self.vy += self.vel_alpha * (raw_vy - self.vy)
                elif dt >= 0.1:
                    # Gap too long — velocity estimate is stale
                    self.vx = self.vy = 0.0

        self._prev_raw_x = rx
        self._prev_raw_y = ry
        self.previous_time = now
        return (self.x, self.y)

    def reset(self):
        self.initialized = False
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.previous_time = None
        self._prev_raw_x = 0.0
        self._prev_raw_y = 0.0

    @property
    def lost_duration(self):
        return time.time() - self.last_seen


# ────────────────────────────────────────────────────────────────────
# Polygon tracer (state machine)
# ────────────────────────────────────────────────────────────────────

class PolygonTracer:
    """Time-parameterized polygon trajectory with trapezoidal profile.

    Within each edge of length L, the target velocity profile has three
    phases:
      - ramp-up   (cosine) over t ∈ [0, t_a],   v: 0 → v_max
      - cruise    (plateau) over t ∈ [t_a, t_a+t_c], v = v_max
      - ramp-down (cosine) over t ∈ [t_a+t_c, T], v: v_max → 0
    where t_a = f·T and t_c = (1−2f)·T for f = ramp_fraction.  Distance
    constraint: L = v_max·(t_a + t_c), so T = L / (v_max·(1−f)).

    The cosine ramps give zero velocity and zero acceleration at each
    vertex (no jerk at corners).  The plateau means the ball spends
    most of each edge actually moving at v_max, not just touching it
    for an instant — visibly faster straight lines without affecting
    corner behavior.

    At f=0.5 the plateau vanishes (pure cosine ramp-up-and-down, which
    is NOT the same as a single full raised cosine but is similar in
    character).  At f=0 the profile becomes a step input (unusable —
    clamped below).

    If the ball falls more than POLY_ERROR_CAP pixels behind the
    target, the trajectory clock pauses until the ball catches up.
    Accommodates an unlevel surface without letting error grow
    unbounded.
    """

    def __init__(self, vertices, v_max=POLY_VMAX,
                 error_cap=POLY_ERROR_CAP,
                 ramp_fraction=POLY_RAMP_FRACTION,
                 stall_timeout=POLY_STALL_TIMEOUT):
        self.vertices = vertices
        self.n = len(vertices)
        self.v_max = v_max
        self.error_cap = error_cap
        self.stall_timeout = stall_timeout
        # Clamp to avoid the degenerate cases: f→0 is a step input
        # (infinite acceleration) and f=0.5 removes the plateau
        # entirely (making the profile faster than expected for the
        # given duration).
        self.ramp_fraction = max(0.05, min(0.5, ramp_fraction))

        # Precompute per-edge durations from the trapezoidal constraint
        #   L = v_max · (t_a + t_c) = v_max · (1 − f) · T
        #   ⇒ T = L / (v_max · (1 − f))
        self.edge_times = []
        f = self.ramp_fraction
        for i in range(self.n):
            x0, y0 = vertices[i]
            x1, y1 = vertices[(i + 1) % self.n]
            L = math.hypot(x1 - x0, y1 - y0)
            self.edge_times.append(L / (v_max * (1.0 - f)))
        self.total_time = sum(self.edge_times)

        self.traj_time = 0.0
        self._last_wall = None
        self._prev_edge_idx = 0
        # Time at which the clock most recently began stalling (i.e.
        # err > error_cap was first observed).  None while the clock
        # is advancing normally.  Used to force a single-frame
        # advance once `stall_timeout` has elapsed, preventing the
        # trajectory from locking up on a sticky zone that neither
        # PID nor dither can escape.
        self._stall_since = None
        # Target velocity & acceleration — exposed for feedforward
        # in the controller.  Acceleration is analytic from the
        # raised-cosine profile (no finite-difference noise).
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0

    def reset(self):
        self.traj_time = 0.0
        self._last_wall = None
        self._prev_edge_idx = 0
        self._stall_since = None
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0

    def _locate(self, traj_t):
        """Map trajectory time → (edge_idx, local_t, edge_duration)."""
        t = traj_t % self.total_time
        accum = 0.0
        for i, T in enumerate(self.edge_times):
            if t < accum + T:
                return i, t - accum, T
            accum += T
        return self.n - 1, self.edge_times[-1], self.edge_times[-1]

    def _target_at(self, traj_t):
        """Position + velocity + acceleration at trajectory time.

        Returns (tx, ty, vx, vy, ax, ay, edge_idx).  Profile: cosine
        ramp-up over [0, t_a], constant v_max plateau over
        [t_a, t_a+t_c], cosine ramp-down over [t_a+t_c, T].  Ensures
        zero velocity at both endpoints of each edge (smooth corners)
        while sustaining v_max through the middle (fast, straight-
        looking edge).

        Acceleration is the analytic derivative of the velocity
        profile.  Used as inverse-dynamics feedforward in the
        controller — a rolling ball on a tilted plane obeys
        ẍ ≈ (5/7)·g·sin(θ), so the platform tilt required to produce
        a desired acceleration is linear in the acceleration (small-
        angle).  Precomputing this here lets the controller pre-tilt
        the platform for upcoming trajectory curvature instead of
        waiting for position error to accumulate.
        """
        edge_idx, local_t, T = self._locate(traj_t)
        f = self.ramp_fraction
        V = self.v_max
        t_a = f * T          # ramp duration (each side)
        t_c = T - 2.0 * t_a  # plateau duration

        if T > 0 and t_a > 0:
            if local_t < t_a:
                # Ramp up: v(t) = V · 0.5 · (1 − cos(π·t/t_a))
                #           a(t) = V · (π / 2·t_a) · sin(π·t/t_a)
                theta = math.pi * local_t / t_a
                v_inst = V * 0.5 * (1.0 - math.cos(theta))
                a_inst = V * math.pi / (2.0 * t_a) * math.sin(theta)
                # Integral of v from 0 to local_t
                dist = V * 0.5 * (local_t
                                  - (t_a / math.pi) * math.sin(theta))
            elif local_t < t_a + t_c:
                # Plateau: v = V, a = 0
                v_inst = V
                a_inst = 0.0
                dist = V * t_a * 0.5 + V * (local_t - t_a)
            else:
                # Ramp down: v(t) = V · 0.5 · (1 + cos(π·t_in/t_a))
                #            a(t) = −V · (π / 2·t_a) · sin(π·t_in/t_a)
                t_in = local_t - t_a - t_c
                theta = math.pi * t_in / t_a
                v_inst = V * 0.5 * (1.0 + math.cos(theta))
                a_inst = -V * math.pi / (2.0 * t_a) * math.sin(theta)
                dist = (V * t_a * 0.5 + V * t_c
                        + V * 0.5 * (t_in
                                     + (t_a / math.pi) * math.sin(theta)))
            # Edge geometric length = V · (t_a + t_c) by construction.
            edge_len = V * (t_a + t_c)
            s = dist / edge_len if edge_len > 0 else 0.0
            ds_dt = v_inst / edge_len if edge_len > 0 else 0.0
            dds_dtt = a_inst / edge_len if edge_len > 0 else 0.0
        else:
            s = 0.0
            ds_dt = 0.0
            dds_dtt = 0.0

        x0, y0 = self.vertices[edge_idx]
        x1, y1 = self.vertices[(edge_idx + 1) % self.n]
        dx = x1 - x0
        dy = y1 - y0
        return (x0 + s * dx, y0 + s * dy,
                ds_dt * dx, ds_dt * dy,
                dds_dtt * dx, dds_dtt * dy,
                edge_idx)

    def update(self, bx, by, pid_x, pid_y, now):
        """Return (target_x, target_y).  May mutate PID state at corners."""
        if self._last_wall is None:
            self._last_wall = now

        # Evaluate current target (before advancing the clock)
        tx, ty, _vx, _vy, _ax, _ay, edge_idx = self._target_at(self.traj_time)

        # Tracking error — advance clock only if ball can keep up.
        # If the clock has been paused continuously beyond
        # stall_timeout, advance anyway: the ball is stuck in a zone
        # that neither PID nor dither is escaping, and freezing the
        # trajectory forever produces worse behavior than moving on
        # and letting the ball catch up (or skip this lap).
        err = math.hypot(tx - bx, ty - by)
        dt = now - self._last_wall
        if err < self.error_cap:
            self.traj_time += dt
            self._stall_since = None
        else:
            if self._stall_since is None:
                self._stall_since = now
            elif now - self._stall_since > self.stall_timeout:
                # Force advance — clock has been paused too long.
                # Don't reset _stall_since; if the ball stays stuck
                # the next frame will re-enter this branch and
                # advance again, so the trajectory keeps moving
                # rather than racing forward in one jump.
                self.traj_time += dt
        self._last_wall = now

        # Re-evaluate after advancing so crosshair actually moves.
        # If the clock stalled this frame (not forced-advanced),
        # target velocity and acceleration should be ~0 — the
        # raised-cosine naturally gives that at a stationary point
        # along the edge.
        tx, ty, vx, vy, ax, ay, edge_idx = self._target_at(self.traj_time)
        self.last_vx = vx
        self.last_vy = vy
        self.last_ax = ax
        self.last_ay = ay
        self.current_phase = ((self.traj_time % self.total_time) / self.total_time
                              if self.total_time > 0 else 0.0)

        # Edge transition: nothing to do.
        #
        # Earlier versions rotated the PID integral onto the new edge
        # direction with a 0.5 decay, under the assumption that the
        # integral represented "accumulated along-edge tracking lag."
        # That's wrong on a non-level platform — most of the integral
        # is *gravity compensation*, a platform-fixed bias that should
        # persist regardless of which edge we're on.  A log showed the
        # rotation wiped gravity comp each transition, producing a
        # systematic 37-px perpendicular offset of ball from target.
        # With the rotation removed, the integral builds naturally to
        # a steady state that holds the platform bias *and* any per-
        # axis persistent tracking lag, identical to how mode 1 works.
        # The target remains position-continuous at vertices (raised
        # cosine → zero velocity at endpoints), so D-on-measurement
        # sees no setpoint discontinuity to react to.
        if edge_idx != self._prev_edge_idx:
            self._prev_edge_idx = edge_idx

        return (tx, ty)

    @property
    def phase_label(self):
        return f"edge_{self._prev_edge_idx}"


# ────────────────────────────────────────────────────────────────────
# Curve tracer (time-based with leash)
# ────────────────────────────────────────────────────────────────────

class CurveTracer:
    """Time-based waypoint tracker for smooth closed curves.

    Exposes `last_vx`, `last_vy` (smoothed finite-difference estimate
    of target velocity in px/s) so the controller can apply the same
    velocity feedforward as for polygons.  Without FF, curves lag
    visibly because the PID is the only mechanism pushing the ball
    toward a moving setpoint.
    """

    _VEL_ALPHA = 0.3   # EMA weight on target-velocity estimate
    # Target acceleration is the second derivative of position.
    # Finite-differencing an already-smoothed velocity gives a very
    # noisy signal, so we filter it much harder than the velocity
    # itself (smaller α = stronger smoothing).  At 60 Hz with α=0.12
    # the time constant is ~140 ms, which matches the natural rise-
    # time of curvature changes on a smooth closed curve and knocks
    # out the frame-to-frame jitter that would otherwise appear as
    # servo chatter via the acceleration feedforward channel.
    _ACC_ALPHA = 0.12

    def __init__(self, waypoints, period=SHAPE_PERIOD,
                 max_lead=SHAPE_MAX_LEAD):
        self.waypoints = waypoints
        self.n = len(waypoints)
        self.period = period
        self.max_lead = max_lead
        # Ball position tracked in two forms: `wp_current_mod` is the
        # modular index into the waypoint list (for proximity search)
        # and `wp_current_cum` is an unbounded cumulative waypoint
        # count that increases across laps.  Using cumulative
        # positions for the leash avoids the modular-wrap ambiguity
        # that makes "ball caught up by 1" indistinguishable from
        # "time lapped the ball by n-1" — the bug that produced the
        # 0.5-1 s servo spazz windows.
        self.wp_current_mod = 0
        self.wp_current_cum = 0.0
        self.t0 = 0.0
        # Target velocity & acceleration exposed for feedforward
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self._prev_tx = None
        self._prev_ty = None
        self._prev_vx = None
        self._prev_vy = None
        self._prev_now = None
        self.current_phase = 0.0

    # Back-compat alias: some external code (draw_debug waypoints
    # overlay, diagnostics) may read `wp_current` — keep it pointing at
    # the modular index.
    @property
    def wp_current(self):
        return self.wp_current_mod

    def reset(self):
        self.wp_current_mod = 0
        self.wp_current_cum = 0.0
        self.t0 = time.time()
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self._prev_tx = None
        self._prev_ty = None
        self._prev_vx = None
        self._prev_vy = None
        self._prev_now = None
        self.current_phase = 0.0

    def update(self, bx, by, now):
        """Compute the next target given the ball position."""
        if self.t0 == 0.0:
            self.t0 = now

        # Find closest waypoint to ball (search around current)
        best_dist = float("inf")
        best_idx = self.wp_current_mod
        search = self.n // 4
        for offset in range(-search, search + 1):
            idx = (self.wp_current_mod + offset) % self.n
            wx, wy = self.waypoints[idx]
            d = math.hypot(bx - wx, by - wy)
            if d < best_dist:
                best_dist = d
                best_idx = idx

        # fwd is the ball's forward progress in waypoints since last
        # frame, in [0, n).  If it's small (or zero), ball advanced
        # normally; if it's close to n, the search found a waypoint
        # "behind" ball (noise / detection glitch) — ignore those.
        fwd = (best_idx - self.wp_current_mod) % self.n
        if fwd <= self.n // 2:
            self.wp_current_cum += fwd
            self.wp_current_mod = best_idx

        # Cumulative time position (never wraps).  Directly comparable
        # to wp_current_cum.  Positive `ahead` means time is genuinely
        # forward of ball; negative means ball is ahead of time.  No
        # sign ambiguity regardless of how many laps have elapsed.
        elapsed = now - self.t0
        time_pos_cum = elapsed / self.period * self.n
        ahead = time_pos_cum - self.wp_current_cum

        if ahead > self.max_lead:
            # Time is too far ahead — clamp target to a fixed lead
            # past where the ball currently is.
            target_cum = self.wp_current_cum + self.max_lead
        elif ahead < 0:
            # Ball has caught up to or overtaken time.  Hold target at
            # ball's current cumulative position rather than letting
            # target land behind the ball (which would ask the PID to
            # brake the ball, causing oscillation on a periodic curve).
            target_cum = self.wp_current_cum
        else:
            target_cum = time_pos_cum

        target_pos = target_cum % self.n
        self.current_phase = target_pos / self.n if self.n else 0.0

        # Interpolate between waypoints
        idx_a = int(target_pos) % self.n
        idx_b = (idx_a + 1) % self.n
        frac = target_pos - int(target_pos)
        ax, ay = self.waypoints[idx_a]
        bx2, by2 = self.waypoints[idx_b]
        tx = ax + frac * (bx2 - ax)
        ty = ay + frac * (by2 - ay)

        # Estimate target velocity & acceleration by finite-differencing.
        # The leash's discontinuous clamping can produce spikes in the
        # raw position-difference, so both derivatives are heavily
        # EMA-smoothed before being exposed for feedforward.
        # Acceleration is differentiated from the already-smoothed
        # velocity (not raw position), with a slower EMA to compensate
        # for the second-differentiation noise amplification.
        if self._prev_tx is not None and self._prev_now is not None:
            dt = now - self._prev_now
            if 1e-4 < dt < 0.1:
                raw_vx = (tx - self._prev_tx) / dt
                raw_vy = (ty - self._prev_ty) / dt
                # Keep previous smoothed velocity for acceleration calc
                if self._prev_vx is not None:
                    raw_ax = (self.last_vx - self._prev_vx) / dt
                    raw_ay = (self.last_vy - self._prev_vy) / dt
                    self.last_ax += self._ACC_ALPHA * (raw_ax - self.last_ax)
                    self.last_ay += self._ACC_ALPHA * (raw_ay - self.last_ay)
                self._prev_vx = self.last_vx
                self._prev_vy = self.last_vy
                self.last_vx += self._VEL_ALPHA * (raw_vx - self.last_vx)
                self.last_vy += self._VEL_ALPHA * (raw_vy - self.last_vy)
        self._prev_tx = tx
        self._prev_ty = ty
        self._prev_now = now

        return (tx, ty)


# ────────────────────────────────────────────────────────────────────
# Parametric tracer (analytic geometry + curvature-aware speed plan)
# ────────────────────────────────────────────────────────────────────

class ParametricTracer:
    """Analytic tracer for smooth closed curves with exact kinematics."""

    def __init__(self, state_func, scale, period=SHAPE_PERIOD,
                 max_lead=SHAPE_MAX_LEAD,
                 num_samples=PARAMETRIC_NUM_SAMPLES,
                 max_accel=PARAMETRIC_MAX_ACCEL):
        self.state_func = state_func
        self.scale = scale
        self.period = max(period, 1e-3)
        self.num_samples = max(32, num_samples)
        self.max_accel = max(1e-3, max_accel)

        self.sample_us = [
            2.0 * math.pi * i / self.num_samples
            for i in range(self.num_samples + 1)
        ]
        self.sample_states = [
            self.state_func(u, scale=self.scale)
            for u in self.sample_us
        ]
        self.sample_points = [(x, y) for x, y, *_ in self.sample_states[:-1]]

        self.arc_lengths = [0.0]
        for i in range(self.num_samples):
            x0, y0, *_ = self.sample_states[i]
            x1, y1, *_ = self.sample_states[i + 1]
            self.arc_lengths.append(
                self.arc_lengths[-1] + math.hypot(x1 - x0, y1 - y0)
            )
        self.total_length = max(self.arc_lengths[-1], 1e-6)
        self.sample_pitch = self.total_length / self.num_samples
        self.max_lead_px = max_lead * self.total_length / max(SHAPE_NUM_POINTS, 1)

        self.speed_profile = self._build_speed_profile()
        self.start_point = self.sample_points[0]

        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0
        self.ball_idx_mod = 0
        self.ball_s_cum = 0.0
        self.traj_s_cum = 0.0
        self._last_now = None

    def _segment_ds(self, idx):
        return self.arc_lengths[idx + 1] - self.arc_lengths[idx]

    def _arc_distance_forward(self, idx0, idx1):
        if idx1 >= idx0:
            return self.arc_lengths[idx1] - self.arc_lengths[idx0]
        return (self.total_length - self.arc_lengths[idx0]) + self.arc_lengths[idx1]

    def _build_speed_profile(self):
        base_speed = self.total_length / self.period
        speed = []
        for x, y, dx_du, dy_du, ddx_du2, ddy_du2 in self.sample_states[:-1]:
            geom_speed = math.hypot(dx_du, dy_du)
            if geom_speed < 1e-6:
                curvature = 0.0
            else:
                curvature = abs(dx_du * ddy_du2 - dy_du * ddx_du2) / (geom_speed ** 3)
            curv_limited = math.sqrt(self.max_accel / max(curvature, 1e-6))
            speed.append(min(base_speed, curv_limited))

        for _ in range(3):
            for k in range(2 * self.num_samples - 1, -1, -1):
                i = k % self.num_samples
                j = (i + 1) % self.num_samples
                ds = self._segment_ds(i)
                speed[i] = min(speed[i], math.sqrt(speed[j] * speed[j] + 2.0 * self.max_accel * ds))
            for k in range(1, 2 * self.num_samples):
                i = k % self.num_samples
                j = (i - 1) % self.num_samples
                ds = self._segment_ds(j)
                speed[i] = min(speed[i], math.sqrt(speed[j] * speed[j] + 2.0 * self.max_accel * ds))
        return speed

    def reset(self):
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0
        self.ball_idx_mod = 0
        self.ball_s_cum = 0.0
        self.traj_s_cum = 0.0
        self._last_now = None

    def _state_at_s(self, s_mod):
        idx = bisect.bisect_right(self.arc_lengths, s_mod) - 1
        idx = max(0, min(self.num_samples - 1, idx))
        ds = self._segment_ds(idx)
        frac = 0.0 if ds <= 1e-9 else (s_mod - self.arc_lengths[idx]) / ds
        u = self.sample_us[idx] + frac * (self.sample_us[idx + 1] - self.sample_us[idx])
        speed0 = self.speed_profile[idx]
        speed1 = self.speed_profile[(idx + 1) % self.num_samples]
        v_target = speed0 + frac * (speed1 - speed0)
        dv_ds = 0.0 if ds <= 1e-9 else (speed1 - speed0) / ds
        return idx, frac, v_target, dv_ds, self.state_func(u, scale=self.scale)

    def update(self, bx, by, now):
        best_dist = float("inf")
        best_idx = self.ball_idx_mod
        search = max(8, self.num_samples // 6)
        for offset in range(-search, search + 1):
            idx = (self.ball_idx_mod + offset) % self.num_samples
            wx, wy = self.sample_points[idx]
            dist = math.hypot(bx - wx, by - wy)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        fwd = (best_idx - self.ball_idx_mod) % self.num_samples
        if fwd <= self.num_samples // 2:
            self.ball_s_cum += self._arc_distance_forward(self.ball_idx_mod, best_idx)
            self.ball_idx_mod = best_idx

        if self._last_now is None:
            self._last_now = now
            _, _, _, _, (tx, ty, *_rest) = self._state_at_s(0.0)
            return tx, ty

        dt = now - self._last_now
        self._last_now = now

        s_mod = self.traj_s_cum % self.total_length
        _, _, v_now, _, _ = self._state_at_s(s_mod)
        candidate_s_cum = self.traj_s_cum + v_now * max(dt, 0.0)
        ahead = candidate_s_cum - self.ball_s_cum
        if ahead > self.max_lead_px:
            candidate_s_cum = self.ball_s_cum + self.max_lead_px
        elif ahead < 0.0:
            candidate_s_cum = self.ball_s_cum
        self.traj_s_cum = candidate_s_cum

        s_mod = self.traj_s_cum % self.total_length
        self.current_phase = s_mod / self.total_length
        _, _, v_target, dv_ds, state = self._state_at_s(s_mod)
        tx, ty, dx_du, dy_du, ddx_du2, ddy_du2 = state

        geom_speed = math.hypot(dx_du, dy_du)
        if geom_speed < 1e-6:
            self.last_vx = 0.0
            self.last_vy = 0.0
            self.last_ax = 0.0
            self.last_ay = 0.0
            return tx, ty

        u_dot = v_target / geom_speed
        tangential_accel = dv_ds * v_target
        geom_speed_du = (dx_du * ddx_du2 + dy_du * ddy_du2) / geom_speed
        u_ddot = (tangential_accel - geom_speed_du * u_dot * u_dot) / geom_speed

        self.last_vx = dx_du * u_dot
        self.last_vy = dy_du * u_dot
        self.last_ax = ddx_du2 * u_dot * u_dot + dx_du * u_ddot
        self.last_ay = ddy_du2 * u_dot * u_dot + dy_du * u_ddot
        return tx, ty


# ────────────────────────────────────────────────────────────────────
# Circle tracer (pure-pursuit, analytic geometry)
# ────────────────────────────────────────────────────────────────────

class CircleTracer:
    """Pure-pursuit tracer for a circle of known radius.

    For a shape whose geometry is analytic (a circle of radius r),
    we don't need to discretize into waypoints and then track them
    approximately — we can compute the *exact* target position,
    tangent velocity, and centripetal acceleration at every frame.

    The angular position θ advances at rate ω = v_target / r, clamped
    to stay at most `lookahead / r` radians ahead of the ball's own
    angular position (so the target pulls the ball forward without
    ever running completely away from it).  Given θ:

        target_x = r · cos(θ)       target_y = r · sin(θ)
        vx      = −r · ω · sin(θ)   vy       = +r · ω · cos(θ)        (tangent)
        ax      = −r · ω² · cos(θ)  ay       = −r · ω² · sin(θ)       (centripetal, inward)

    The acceleration feeds the existing inverse-dynamics feedforward
    unchanged: `cx += POLY_ACC_FF · ax`, `cy += POLY_ACC_FF · ay`.
    Since `ax`, `ay` are now exact centripetal components (no
    finite-difference noise, no lag), the feedforward produces the
    correct cos/sin pattern of servo commands that a perfect circle
    requires:

        cx_ff(t) ∝ −cos(θ(t))
        cy_ff(t) ∝ −sin(θ(t))

    — which is what the user correctly identified as the physical
    requirement: the platform's low point rotates around the origin
    at the same angular rate as the ball, always pointing from the
    ball's position inward.  The PID then only corrects residuals
    (platform tilt, friction, radial drift), not the bulk dynamics.
    """

    def __init__(self, radius, v_target, lookahead):
        self.r = radius
        self.v_target = v_target
        # Maximum angular offset between target and ball (leash, but
        # in radians rather than waypoint count).
        self.lookahead_theta = lookahead / max(radius, 1.0)
        self.theta = 0.0
        self._last_now = None
        self._last_omega = 0.0
        # Target velocity + acceleration exposed for feedforward.
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0

    def reset(self):
        self.theta = 0.0
        self._last_now = None
        self._last_omega = 0.0
        self.last_vx = 0.0
        self.last_vy = 0.0
        self.last_ax = 0.0
        self.last_ay = 0.0
        self.current_phase = 0.0

    def update(self, bx, by, now):
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        tx = self.r * cos_t
        ty = self.r * sin_t

        if self._last_now is None:
            self._last_now = now
            # No dt yet — emit zero kinematics, target stays at θ=0.
            self.last_vx = 0.0
            self.last_vy = 0.0
            self.last_ax = 0.0
            self.last_ay = 0.0
            return (tx, ty)

        dt = now - self._last_now
        self._last_now = now

        # Unwrap ball's atan2 angle to be continuous with self.theta.
        # atan2 jumps ±2π at the wrap point; we want an angle that's
        # within π of self.theta so "ahead" vs "behind" is unambiguous
        # across arbitrarily many laps.
        ball_theta = math.atan2(by, bx)
        while ball_theta - self.theta > math.pi:
            ball_theta -= 2.0 * math.pi
        while self.theta - ball_theta > math.pi:
            ball_theta += 2.0 * math.pi

        # Advance θ at the commanded rate, but no further ahead than
        # (ball_theta + lookahead).  Going backward is also disallowed
        # — if the ball has somehow passed the target we hold the
        # target in place and let the PID brake the ball.
        omega_cmd = self.v_target / self.r
        new_theta = self.theta + omega_cmd * dt
        ceiling = ball_theta + self.lookahead_theta
        if new_theta > ceiling:
            new_theta = ceiling
        if new_theta < self.theta:
            new_theta = self.theta

        # Actual ω this frame (may be below commanded if leash clamped)
        actual_omega = (new_theta - self.theta) / dt if dt > 0 else 0.0
        # Smooth ω across leash-clamp transitions so the FF vector
        # doesn't jerk when the clamp kicks in/out.  EMA weight 0.4
        # ≈ 40 ms TC at 60 Hz — follows real trajectory changes,
        # absorbs single-frame discontinuities.
        self._last_omega += 0.4 * (actual_omega - self._last_omega)
        omega = self._last_omega
        self.theta = new_theta
        self.current_phase = (self.theta % (2.0 * math.pi)) / (2.0 * math.pi)

        # Recompute trig at the new θ
        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        tx = self.r * cos_t
        ty = self.r * sin_t

        # Analytic tangent velocity and centripetal acceleration
        self.last_vx = -self.r * omega * sin_t
        self.last_vy = +self.r * omega * cos_t
        self.last_ax = -self.r * omega * omega * cos_t
        self.last_ay = -self.r * omega * omega * sin_t

        return (tx, ty)


# ────────────────────────────────────────────────────────────────────
# Debug display
# ────────────────────────────────────────────────────────────────────

def draw_debug(tracker, ball_pos, target, mode_label, waypoints=None):
    """Draw an annotated frame in an OpenCV window.  Non-blocking."""
    frame = tracker.get_frame()
    if frame is None:
        return

    display = frame.copy()
    cx = tracker._roi_center_x
    cy = tracker._roi_center_y

    if tracker._roi is not None:
        rx, ry, rw, rh = tracker._roi
        cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 1)

    if waypoints:
        pts = [(int(cx + x), int(cy + y)) for x, y in waypoints]
        for i in range(len(pts)):
            cv2.line(display, pts[i], pts[(i + 1) % len(pts)], (80, 80, 80), 1)

    if target is not None:
        tx = int(cx + target[0])
        ty = int(cy + target[1])
        cv2.drawMarker(display, (tx, ty), (0, 255, 0),
                       cv2.MARKER_CROSS, 16, 2)

    if ball_pos is not None:
        bx = int(cx + ball_pos[0])
        by = int(cy + ball_pos[1])
        cv2.circle(display, (bx, by), 8, (0, 0, 255), 2)

    cv2.putText(display, mode_label, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Debug", display)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        raise KeyboardInterrupt


def _draw_and_read_key(tracker, ball_pos, target, mode_label, waypoints=None):
    """Like draw_debug but returns the keypress instead of raising.

    Used inside _wait_for_ball where we need to react to SPACE (arm)
    and q/ESC (quit) ourselves rather than letting draw_debug raise
    KeyboardInterrupt on quit keys.
    """
    frame = tracker.get_frame()
    if frame is None:
        return 255

    display = frame.copy()
    cx = tracker._roi_center_x
    cy = tracker._roi_center_y

    if tracker._roi is not None:
        rx, ry, rw, rh = tracker._roi
        cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 1)

    if waypoints:
        pts = [(int(cx + x), int(cy + y)) for x, y in waypoints]
        for i in range(len(pts)):
            cv2.line(display, pts[i], pts[(i + 1) % len(pts)], (80, 80, 80), 1)

    if target is not None:
        tx = int(cx + target[0])
        ty = int(cy + target[1])
        cv2.drawMarker(display, (tx, ty), (0, 255, 0),
                       cv2.MARKER_CROSS, 16, 2)

    if ball_pos is not None:
        bx = int(cx + ball_pos[0])
        by = int(cy + ball_pos[1])
        cv2.circle(display, (bx, by), 8, (0, 0, 255), 2)

    cv2.putText(display, mode_label, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Debug", display)
    return cv2.waitKey(1) & 0xFF


# ────────────────────────────────────────────────────────────────────
# Main control loop
# ────────────────────────────────────────────────────────────────────

class BalanceController:
    """Runs the 60 Hz control loop for balance (mode 1) and shape (mode 2)."""

    def __init__(self, tracker, servo, pid_x, pid_y, swap_axes=False,
                 debug=False, display=False):
        self.tracker = tracker
        self.servo = servo
        self.pid_x = pid_x
        self.pid_y = pid_y
        self.swap_axes = swap_axes
        self.debug = debug
        self.display = display

        self.ball = BallFilter()
        self.loop_period = 1.0 / LOOP_HZ
        self._frame_count = 0

        # Persistent state for the low-pass filter applied to the
        # final servo command (smooths high-frequency jitter in
        # the PID + feedforward + dither sum without eating
        # control bandwidth).  Initialised to 0 so the first
        # frame smoothly ramps from neutral.
        self._servo_cx_smooth = 0.0
        self._servo_cy_smooth = 0.0

        # Time at which the stuck-condition (slow ball + big error)
        # first went true in a continuous streak.  Dither only
        # activates after DITHER_ONSET_DELAY seconds of continuous
        # stuck-indicator, so brief velocity dips don't trigger it.
        self._stuck_since = None

        self._reset_ilc()

    def _reset_ilc(self):
        self._ilc_correction_x = [0.0] * ILC_NUM_BINS
        self._ilc_correction_y = [0.0] * ILC_NUM_BINS
        self._ilc_record_x = [0.0] * ILC_NUM_BINS
        self._ilc_record_y = [0.0] * ILC_NUM_BINS
        self._ilc_record_count = [0] * ILC_NUM_BINS
        self._ilc_prev_phase = None

    def _smooth_cyclic(self, values):
        out = values[:]
        if len(out) < 3:
            return out
        for _ in range(ILC_SMOOTHING_PASSES):
            prev = out[:]
            for i in range(len(prev)):
                out[i] = (0.25 * prev[i - 1]
                          + 0.5 * prev[i]
                          + 0.25 * prev[(i + 1) % len(prev)])
        return out

    def _commit_ilc_lap(self):
        learned_x = [0.0] * ILC_NUM_BINS
        learned_y = [0.0] * ILC_NUM_BINS
        for i in range(ILC_NUM_BINS):
            if self._ilc_record_count[i]:
                inv = 1.0 / self._ilc_record_count[i]
                learned_x[i] = self._ilc_record_x[i] * inv
                learned_y[i] = self._ilc_record_y[i] * inv

        learned_x = self._smooth_cyclic(learned_x)
        learned_y = self._smooth_cyclic(learned_y)
        for i in range(ILC_NUM_BINS):
            self._ilc_correction_x[i] = max(
                -ILC_MAX_CORRECTION_DEG,
                min(ILC_MAX_CORRECTION_DEG,
                    ILC_FORGETTING * self._ilc_correction_x[i]
                    + ILC_LEARNING_GAIN * learned_x[i])
            )
            self._ilc_correction_y[i] = max(
                -ILC_MAX_CORRECTION_DEG,
                min(ILC_MAX_CORRECTION_DEG,
                    ILC_FORGETTING * self._ilc_correction_y[i]
                    + ILC_LEARNING_GAIN * learned_y[i])
            )

        self._ilc_record_x = [0.0] * ILC_NUM_BINS
        self._ilc_record_y = [0.0] * ILC_NUM_BINS
        self._ilc_record_count = [0] * ILC_NUM_BINS

    def _ilc_bin(self, phase):
        phase = phase % 1.0
        return min(int(phase * ILC_NUM_BINS), ILC_NUM_BINS - 1)

    def run_balance(self):
        """Mode 1 — hold ball at center."""
        self._run_loop(mode=1, mode_label="Balance")

    def run_shape(self, shape_name, poly_vertices=None, waypoints=None,
                  poly_vmax=POLY_VMAX,
                  poly_ramp_fraction=POLY_RAMP_FRACTION,
                  curve_period=SHAPE_PERIOD,
                  circle_radius=None,
                  curve_scale=None):
        """Mode 2 — trace a shape."""
        label = f"Shape: {shape_name}"

        tracer = None
        if poly_vertices is not None:
            tracer = PolygonTracer(poly_vertices, v_max=poly_vmax,
                                   ramp_fraction=poly_ramp_fraction)
        elif shape_name == "circle" and circle_radius is not None:
            # Special-case: a circle has an analytic geometry, so we
            # use CircleTracer instead of the waypoint-based
            # CurveTracer.  This gives the FF channel an exact
            # centripetal (−r·ω²·cos θ, −r·ω²·sin θ) signal instead
            # of a noisy finite-differenced approximation, and the
            # target is guaranteed to lie on the circle — so any
            # tracking residual is pulled radially inward/outward
            # toward the circle, not across it.
            tracer = CircleTracer(radius=circle_radius,
                                  v_target=CIRCLE_VMAX,
                                  lookahead=CIRCLE_LOOKAHEAD)
        elif shape_name in PARAMETRIC_SHAPES and curve_scale is not None:
            tracer = ParametricTracer(PARAMETRIC_SHAPES[shape_name],
                                      scale=curve_scale,
                                      period=curve_period)
        elif waypoints is not None:
            tracer = CurveTracer(waypoints, period=curve_period)

        self._run_loop(mode=2, mode_label=label, tracer=tracer,
                       waypoints=waypoints or poly_vertices)

    def _run_loop(self, mode, mode_label, tracer=None, waypoints=None):
        centering = (mode == 2)
        if mode == 2:
            self._reset_ilc()
        # Approach: a one-shot smooth target sweep from (0,0) to the
        # first vertex (PolygonTracer only — CurveTracer shapes generally
        # include the origin or pass near it).  Avoids the step input
        # that otherwise slams the PID when shape-tracing starts.
        approaching = False
        approach_start_t = 0.0
        approach_to_x = 0.0
        approach_to_y = 0.0
        CENTER_THRESH = 25
        target_x, target_y = 0.0, 0.0

        log_file = open("/tmp/ball_log.csv", "w")
        log_file.write("time,ball_x,ball_y,vx,vy,target_x,target_y,"
                       "ctrl_x,ctrl_y,phase\n")
        log_t0 = time.time()

        if self.display:
            cv2.namedWindow("Debug", cv2.WINDOW_NORMAL)

        print(f"Running at {LOOP_HZ} Hz — press Ctrl+C to stop\n")

        try:
            # Initial ball acquisition — same machinery used for mid-run
            # replacement.  Without this, the BallFilter's uninitialized
            # (0, 0) state would pass the mode-2 centering check trivially
            # and the shape tracer would begin advancing the target before
            # the camera had even seen the ball.  The ball_log.csv from a
            # run without this fix showed 285 ms of 21° servo commands on
            # stale zeros, followed by a forced ~3 s recovery when the
            # ball-off-platform timer finally fired.
            self._wait_for_ball(mode_label, waypoints,
                                mode, centering, tracer)
            # Restart the log clock so timestamps begin with actual
            # control activity, not with however long the user took to
            # place the ball.
            log_t0 = time.time()

            while True:
                t_start = time.time()
                now = t_start

                # ── Read & filter ball position ──────────────────────
                raw = self.tracker.get_ball_position()
                filtered = self.ball.update(raw, now)

                # ── Handle ball lost ─────────────────────────────────
                if filtered is None:
                    lost = self.ball.lost_duration
                    if lost > BALL_OFF_PLATFORM_TIME:
                        self._wait_for_ball(mode_label, waypoints,
                                            mode, centering, tracer)
                        centering = (mode == 2)
                        continue
                    elif lost > BALL_LOST_CENTER_DELAY:
                        # Medium loss — level platform and wait, but
                        # preserve the PID integral so gravity
                        # compensation carries over when the ball
                        # reappears.
                        self.servo.center()
                        _pid_pause(self.pid_x, self.pid_y)
                        if self.display:
                            draw_debug(self.tracker, None,
                                       (target_x, target_y),
                                       mode_label + " [searching]",
                                       waypoints)
                        self._sleep(t_start)
                        continue
                    else:
                        # Very brief blink (<0.3 s).  Hold the last
                        # servo command rather than running PID against
                        # stale bx/by — otherwise the integrator
                        # accumulates error against data the tracker
                        # has already decided it doesn't trust,
                        # producing a persistent bias when the ball
                        # reappears.  The servo keeps its last
                        # commanded angle automatically (no new call
                        # needed), so the platform stays in whatever
                        # attitude was already correcting the last
                        # real observation.
                        self._sleep(t_start)
                        continue

                bx, by = self.ball.x, self.ball.y

                # ── Compute target ───────────────────────────────────
                if mode == 1:
                    target_x, target_y = 0.0, 0.0

                elif mode == 2:
                    if centering:
                        target_x, target_y = 0.0, 0.0
                        if math.hypot(bx, by) < CENTER_THRESH:
                            centering = False
                            # Both polygon and curve tracers begin at
                            # their first vertex/waypoint, which can be
                            # far from (0,0).  Take the ball there via
                            # a smooth raised-cosine ramp rather than
                            # letting the target step-jump — otherwise
                            # the PID slams and overshoots on the first
                            # edge, as the log before this fix showed.
                            first = None
                            if isinstance(tracer, PolygonTracer):
                                first = tracer.vertices[0]
                            elif isinstance(tracer, CircleTracer):
                                # CircleTracer starts at θ=0, i.e. (r, 0)
                                first = (tracer.r, 0.0)
                            elif isinstance(tracer, ParametricTracer):
                                first = tracer.start_point
                            elif isinstance(tracer, CurveTracer):
                                first = tracer.waypoints[0]
                            if first is not None:
                                approaching = True
                                approach_start_t = now
                                approach_to_x = first[0]
                                approach_to_y = first[1]
                                print("\r  Centered — approaching start"
                                      + " " * 20, flush=True)
                            else:
                                print("\r  Centered — starting shape trace"
                                      + " " * 20, flush=True)

                    elif approaching:
                        # Raised-cosine interpolation (0,0) → vertex[0].
                        # s(t) = 0.5 · (1 − cos(π · t / T)) matches the
                        # profile each edge uses, so velocity is zero at
                        # both endpoints — ball arrives at vertex 0 with
                        # near-zero velocity and then enters the tracer.
                        elapsed = now - approach_start_t
                        if elapsed >= APPROACH_DURATION:
                            target_x = approach_to_x
                            target_y = approach_to_y
                            approaching = False
                            if tracer is not None:
                                tracer.reset()
                            print("\r  Approached — starting shape trace"
                                  + " " * 18, flush=True)
                        else:
                            s = 0.5 * (1.0 - math.cos(
                                math.pi * elapsed / APPROACH_DURATION))
                            target_x = s * approach_to_x
                            target_y = s * approach_to_y

                    elif tracer is not None:
                        if isinstance(tracer, PolygonTracer):
                            target_x, target_y = tracer.update(
                                bx, by, self.pid_x, self.pid_y, now)
                        else:
                            target_x, target_y = tracer.update(bx, by, now)

                # ── PID + feedforward + actuate ──────────────────────
                pid_target_x = target_x
                pid_target_y = target_y
                if (mode == 2 and tracer is not None
                        and hasattr(tracer, "last_vx")):
                    tangential_speed = math.hypot(tracer.last_vx, tracer.last_vy)
                    if tangential_speed > 1e-3:
                        ex = target_x - bx
                        ey = target_y - by
                        ux = tracer.last_vx / tangential_speed
                        uy = tracer.last_vy / tangential_speed
                        nx = -uy
                        ny = ux
                        e_tang = ex * ux + ey * uy
                        e_norm = ex * nx + ey * ny
                        weighted_ex = (CONTOUR_W_TANG * e_tang * ux
                                       + CONTOUR_W_NORM * e_norm * nx)
                        weighted_ey = (CONTOUR_W_TANG * e_tang * uy
                                       + CONTOUR_W_NORM * e_norm * ny)
                        pid_target_x = bx + weighted_ex
                        pid_target_y = by + weighted_ey

                # D-on-measurement: feed the tracker's velocity estimate
                # as the D signal instead of having the PID differentiate
                # the already-filtered position.  Single filtering stage,
                # preserves damping authority at 60 Hz.
                pid_cx = self.pid_x.compute(pid_target_x, bx,
                                        measurement_derivative=self.ball.vx)
                pid_cy = self.pid_y.compute(pid_target_y, by,
                                        measurement_derivative=self.ball.vy)
                cx = pid_cx
                cy = pid_cy

                # Velocity + acceleration feedforward.  Velocity FF
                # compensates for rolling friction (proportional to
                # speed); acceleration FF is inverse-dynamics —
                # ẍ ≈ (5/7)·g·sin(θ) ⇒ θ ≈ (7/5)·ẍ/g — pre-tilting the
                # platform for upcoming trajectory curvature so PID
                # only corrects residuals instead of chasing the bulk
                # physics.  Both PolygonTracer and CurveTracer expose
                # `last_vx/vy` and `last_ax/ay`; the `hasattr` check
                # handles the mode-2-pre-tracer-start frames where
                # `tracer` may be None (approach / centering).
                if tracer is not None and hasattr(tracer, 'last_vx'):
                    cx += POLY_VEL_FF * tracer.last_vx
                    cy += POLY_VEL_FF * tracer.last_vy
                if tracer is not None and hasattr(tracer, 'last_ax'):
                    cx += POLY_ACC_FF * tracer.last_ax
                    cy += POLY_ACC_FF * tracer.last_ay

                active_phase = (mode == 2 and not centering and not approaching
                                and tracer is not None
                                and hasattr(tracer, "current_phase"))
                if active_phase:
                    phase_now = tracer.current_phase % 1.0
                    if (self._ilc_prev_phase is not None
                            and phase_now + 0.2 < self._ilc_prev_phase):
                        self._commit_ilc_lap()
                    self._ilc_prev_phase = phase_now
                    ilc_idx = self._ilc_bin(phase_now)
                    self._ilc_record_x[ilc_idx] += pid_cx
                    self._ilc_record_y[ilc_idx] += pid_cy
                    self._ilc_record_count[ilc_idx] += 1
                    cx += self._ilc_correction_x[ilc_idx]
                    cy += self._ilc_correction_y[ilc_idx]

                # Conditional dither — anti-stiction.  Activates only
                # after the stuck-indicator (slow ball + large error)
                # has been continuously true for DITHER_ONSET_DELAY.
                # The delay rejects brief velocity dips (vertex
                # approaches, curve leash clamps, direction changes)
                # so dither contributes no jitter during smooth
                # tracking — only during genuine, persistent stiction.
                # Quadrature on X/Y makes the tilt vector circle,
                # which breaks 2D divots more reliably than a linear
                # wobble.
                ex = target_x - bx
                ey = target_y - by
                err_mag = math.hypot(ex, ey)
                vel_mag = math.hypot(self.ball.vx, self.ball.vy)
                stuck_indicator = (vel_mag < DITHER_VEL_THRESH
                                   and err_mag > DITHER_ERR_THRESH)
                if stuck_indicator:
                    if self._stuck_since is None:
                        self._stuck_since = now
                    stuck_duration = now - self._stuck_since
                else:
                    self._stuck_since = None
                    stuck_duration = 0.0

                dither_active = stuck_duration >= DITHER_ONSET_DELAY
                if dither_active:
                    phase_rad = 2.0 * math.pi * DITHER_FREQ_HZ * now
                    cx += DITHER_AMP_DEG * math.sin(phase_rad)
                    cy += DITHER_AMP_DEG * math.cos(phase_rad)

                # Servo-output low-pass filter.  Smooths high-frequency
                # jitter in the final commanded angle (noisy PID +
                # noisy FF + gain-schedule edges + dither onset/offset)
                # before it reaches the servo.  First-order IIR with
                # α = SERVO_OUTPUT_ALPHA; time constant dt/α ≈ 37 ms
                # at 60 Hz — well below control bandwidth, well above
                # the mechanical bandwidth of the servo itself.
                self._servo_cx_smooth += SERVO_OUTPUT_ALPHA * (
                    cx - self._servo_cx_smooth)
                self._servo_cy_smooth += SERVO_OUTPUT_ALPHA * (
                    cy - self._servo_cy_smooth)
                cx = self._servo_cx_smooth
                cy = self._servo_cy_smooth

                if self.swap_axes:
                    cx, cy = cy, cx
                self.servo.move_by_pid(cx, cy)

                # ── Log ──────────────────────────────────────────────
                phase = "balance"
                if mode == 2:
                    if centering:
                        phase = "centering"
                    elif approaching:
                        phase = "approach"
                    elif isinstance(tracer, PolygonTracer):
                        phase = tracer.phase_label
                    elif isinstance(tracer, CircleTracer):
                        phase = "circle"
                    else:
                        phase = "curve"
                if dither_active:
                    phase = phase + "+dither"
                log_file.write(
                    f"{now - log_t0:.3f},{bx:.1f},{by:.1f},"
                    f"{self.ball.vx:.1f},{self.ball.vy:.1f},"
                    f"{target_x:.1f},{target_y:.1f},"
                    f"{cx:.1f},{cy:.1f},{phase}\n")

                # ── Status line ──────────────────────────────────────
                if not self.debug and int(now * 2) != int((now - 0.02) * 2):
                    err = math.hypot(bx - target_x, by - target_y)
                    print(f"\r  err={err:5.1f}px  "
                          f"ball=({bx:+6.1f},{by:+6.1f})  "
                          f"ctrl=({cx:+5.1f},{cy:+5.1f})", end="")

                # ── Debug display (throttled) ────────────────────────
                # OpenCV imshow+waitKey costs 5–15 ms per frame; running
                # it every iteration halves the effective control rate.
                # Refresh every Nth frame instead — user still sees a
                # smooth ~10 Hz overlay.
                self._frame_count += 1
                if self.display and self._frame_count % DISPLAY_EVERY_N == 0:
                    ball_for_display = (bx, by) if filtered else None
                    draw_debug(self.tracker, ball_for_display,
                               (target_x, target_y), mode_label, waypoints)

                self._sleep(t_start)

        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.servo.center()
            self.tracker.stop()
            log_file.close()
            if self.display:
                cv2.destroyAllWindows()
            print("Logged to /tmp/ball_log.csv")
            print("Done.")

    def _wait_for_ball(self, mode_label, waypoints, mode, centering, tracer):
        """Level platform and wait for the ball to be placed + detected.

        Arming policy:
          - Headless (`self.display == False`): arm as soon as the ball
            is detected.
          - With `--display`: arm after `AUTO_ARM_DELAY_S` seconds of
            continuous ball detection, OR immediately when the user
            presses SPACE in the Debug window.  The delay exists only
            to filter ball-detection flickers before committing to a
            seed position — NOT to give the user time to step back.
            Longer delays let an unlevel platform roll the ball off
            before control engages.  0.3 s ≈ 18 frames at 60 Hz is
            plenty to reject a one-frame false positive while still
            catching the ball before it rolls.

        Press 'q' or ESC (with the Debug window focused) to quit.
        """
        POLL_INTERVAL = 0.02
        AUTO_ARM_DELAY_S = 0.3

        self.servo.center()
        if mode == 2:
            self._reset_ilc()
        # Ball has been off the platform long enough (>1.5 s) that any
        # accumulated integral is from a previous physical state.  A
        # log of mode 1 showed the integrator drifting to ~-246 over a
        # single run and then biasing control ~-15° toward one side
        # for every subsequent ball placement.  Full reset here lets
        # gravity comp rebuild from scratch on each new placement.
        _pid_full_reset(self.pid_x, self.pid_y)
        self.ball.reset()
        print("\rPlace the ball — control will auto-arm when detected"
              + " " * 10, end="", flush=True)

        wait_start = time.time()
        first_detect_t = None
        while True:
            if time.time() - wait_start > 120.0:
                print("\nTimeout waiting for ball. Exiting.")
                raise KeyboardInterrupt
            time.sleep(POLL_INTERVAL)
            pos = self.tracker.get_ball_position()

            # Track how long the ball has been continuously visible.
            # Reset on any loss so a flicker doesn't prematurely arm.
            if pos is not None:
                if first_detect_t is None:
                    first_detect_t = time.time()
            else:
                first_detect_t = None
            continuous_s = (time.time() - first_detect_t) if first_detect_t else 0.0

            armed = False
            if self.display:
                if pos is None:
                    status = "[place ball]"
                else:
                    remaining = max(0.0, AUTO_ARM_DELAY_S - continuous_s)
                    if remaining > 0:
                        status = f"[arming in {remaining:.1f}s — SPACE to skip]"
                    else:
                        status = "[ARMING]"
                key = _draw_and_read_key(
                    self.tracker, pos, (0, 0),
                    f"{mode_label} {status}", waypoints)
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt
                if pos is not None and (key == ord(" ")
                                        or continuous_s >= AUTO_ARM_DELAY_S):
                    armed = True
            else:
                # Headless: arm on first detection (unchanged).
                if pos is not None:
                    armed = True

            if armed:
                self.ball.x, self.ball.y = pos
                self.ball.initialized = True
                self.ball.last_seen = time.time()
                _pid_pause(self.pid_x, self.pid_y)
                if mode == 2 and tracer is not None:
                    tracer.reset()
                print("\rArmed — engaging control" + " " * 30, flush=True)
                return

    def _sleep(self, t_start):
        elapsed = time.time() - t_start
        if elapsed < self.loop_period:
            time.sleep(self.loop_period - elapsed)
