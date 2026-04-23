import time


class PID:
    """
    PID controller with:
      - Proportional, Integral, Derivative terms
      - Output limiting
      - **Back-calculation anti-windup** (Åström & Hägglund, "PID
        Controllers", 2nd ed., §3.5).  When the raw output u_raw
        exceeds the saturation limit u_sat, the integrator is driven
        toward a value consistent with u_sat via the tracking time
        constant Tt:

            dI/dt = Ki·e + (u_sat − u_raw) / Tt          (continuous)
            I   +=   Ki·e·dt + (u_sat − u_raw)·dt / Tt   (discrete)

        Equivalent to conditional integration when far from saturation
        but strictly better when saturated for prolonged periods: the
        integrator can't grow unboundedly and the controller resumes
        linear operation the moment the error drops, without the long
        "unwind" phase that plagues plain clamping.  Tt is typically
        chosen as √(Ti·Td) (Åström & Hägglund) or Ti/2 (classical).
      - **Gain scheduling on |error|**.  For systems with reduced
        effective authority at large errors (e.g. ball-on-plate where
        the servo-to-platform lever ratio compresses commanded tilt),
        KP and KD are scaled up piecewise-linearly as |error| grows
        past `gain_boost_threshold`, plateauing at `gain_boost_max`×
        their base values once |error| exceeds
        `threshold + gain_boost_ramp`.  This is the standard "two-
        region" scheduling pattern — precise near setpoint, assertive
        when far from it.  KI is intentionally NOT scheduled: boosting
        the integrator at large error accelerates windup without
        improving steady-state accuracy.
      - **D-on-measurement support**: `compute()` accepts an external
        `measurement_derivative`.  When provided, the D-term uses that
        signal directly (canonical for ball-balance rigs — the ball
        tracker already estimates velocity from raw pixel differences
        and filters it; differentiating the *filtered* position again
        inside PID would double-filter and destroy damping authority).
        Falls back to internal error-derivative with LPF when no
        external derivative is supplied (used by calibrate.py).
      - Error deadband — small errors produce zero P/I contribution,
        killing the final-mile hunting that shows up as servo
        micro-shudder around a settled ball.
      - **Velocity deadband (rest-damping override)** — when
        `measurement_derivative` is supplied and its magnitude is
        below `velocity_deadband`, the D-term is forced to zero.
        At 60 Hz, 1 px of position sensor noise produces ~60 px/s
        of raw velocity noise; an EMA-filtered estimate still
        contains roughly √(α/(2−α))·60 ≈ 20 px/s RMS.  Multiplied
        by KD that lands ~4° of servo chatter on a ball that is
        physically at rest — the classical D-term noise-amplification
        symptom (Åström & Hägglund §6.1, Franklin-Powell-Emami-Naeini
        §10.5).  Industrial servo drives expose this setting as
        "rest damping override" or "velocity threshold."  True ball
        motion below the threshold is physically implausible on
        this rig, so the information lost is pure noise.
    """

    def __init__(self, kp, ki, kd, output_limits=(None, None),
                 derivative_filter=0.15, integral_clamp=200.0,
                 deadband=0.0,
                 tracking_time_const=1.0,
                 gain_boost_threshold=float("inf"),
                 gain_boost_max=1.0,
                 gain_boost_ramp=60.0,
                 velocity_deadband=0.0,
                 debug=False):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.debug = debug

        self.min_output, self.max_output = output_limits
        self.integral_clamp = integral_clamp
        self.deadband = deadband
        self.tracking_time_const = tracking_time_const

        self.gain_boost_threshold = gain_boost_threshold
        self.gain_boost_max = gain_boost_max
        self.gain_boost_ramp = max(1e-6, gain_boost_ramp)
        self.velocity_deadband = max(0.0, velocity_deadband)

        # Internal state
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None
        self.derivative = 0.0

        # Derivative low-pass filter coefficient (0 < alpha <= 1)
        # Smaller alpha = more smoothing, slower response
        self.alpha = derivative_filter

    def reset(self):
        """Reset integral, derivative, and timing history."""
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None
        self.derivative = 0.0

    def _gain_scale(self, abs_err):
        """Piecewise-linear scheduling factor for KP/KD on |error|.

        Returns 1.0 below threshold; ramps linearly to gain_boost_max
        over gain_boost_ramp; saturates at gain_boost_max beyond.
        """
        if abs_err <= self.gain_boost_threshold:
            return 1.0
        excess = abs_err - self.gain_boost_threshold
        if excess >= self.gain_boost_ramp:
            return self.gain_boost_max
        frac = excess / self.gain_boost_ramp
        return 1.0 + (self.gain_boost_max - 1.0) * frac

    def compute(self, setpoint, measurement, measurement_derivative=None):
        """
        Compute PID output given a setpoint and current measurement.

        If `measurement_derivative` is supplied (typical use: pass the
        ball tracker's velocity estimate), the D-term uses it directly
        as `D = -Kd · measurement_derivative` — i.e. D-on-measurement.
        For a fixed setpoint this is mathematically identical to
        D-on-error but with the cleaner, already-filtered velocity
        signal and without setpoint-change kick.  If omitted, the PID
        falls back to differentiating error internally with an LPF.

        Returns the control signal (float), clamped to output_limits.
        """
        now = time.time()

        # First call — record time and return zero (no dt yet)
        if self.previous_time is None:
            self.previous_time = now
            self.previous_error = setpoint - measurement
            return 0.0

        dt = now - self.previous_time
        if dt <= 0:
            return 0.0

        error = setpoint - measurement

        # Deadband: below the threshold, the P and I channels see zero.
        # D still sees true motion (so we damp a ball coasting through
        # deadband), but accumulated terms stop growing, which is what
        # lets the ball actually settle instead of hunting.
        eff_error = 0.0 if abs(error) < self.deadband else error

        # --- Gain scheduling on |error| ---
        scale = self._gain_scale(abs(error))
        kp_eff = self.kp * scale
        kd_eff = self.kd * scale

        # --- Proportional ---
        P = kp_eff * eff_error

        # --- Derivative ---
        if measurement_derivative is not None:
            # D-on-measurement: no internal filter, the caller's signal
            # is already filtered by the tracker's EMA.  Double-filtering
            # produces catastrophic phase lag at 30 Hz.
            #
            # Velocity deadband (rest-damping override): below the noise
            # floor of the velocity estimate, the "derivative" signal is
            # pure noise — suppress it entirely so the servo is quiet
            # when the ball is at rest.  Legitimate ball motion on this
            # rig is always well above this threshold.
            if abs(measurement_derivative) < self.velocity_deadband:
                D = 0.0
                self.derivative = 0.0
            else:
                D = -kd_eff * measurement_derivative
                # Keep self.derivative in sync so debug output matches and
                # so a later call without the kwarg doesn't see a stale
                # LPF state.
                self.derivative = -measurement_derivative
        else:
            raw_derivative = (error - self.previous_error) / dt
            self.derivative = ((1 - self.alpha) * self.derivative
                               + self.alpha * raw_derivative)
            D = kd_eff * self.derivative

        # --- Integral with back-calculation anti-windup ---
        # Tentatively integrate, then compute the raw (unclamped) output.
        # If that output exceeds the saturation limit, drive the
        # integrator back toward a value consistent with the saturated
        # output at rate 1/Tt.  This is the textbook form — equivalent
        # to conditional integration when unsaturated, and superior when
        # saturated because the integrator self-corrects continuously
        # instead of freezing.
        I_new = self.integral + eff_error * dt

        u_raw = P + self.ki * I_new + D
        u_sat = u_raw
        if self.max_output is not None:
            u_sat = min(u_sat, self.max_output)
        if self.min_output is not None:
            u_sat = max(u_sat, self.min_output)

        # Tracking correction: (u_sat − u_raw)·dt / Tt.  Negative when
        # positively saturated (pulls I down), positive when negatively
        # saturated (pulls I up).  Zero when not saturated.
        if self.tracking_time_const > 0:
            I_new += (u_sat - u_raw) * dt / self.tracking_time_const

        # Hard clamp is still kept as a backstop against pathological
        # scenarios (e.g. Tt ≫ dt with sustained saturation).  In
        # normal operation the back-calc term keeps I well inside this.
        if I_new > self.integral_clamp:
            I_new = self.integral_clamp
        elif I_new < -self.integral_clamp:
            I_new = -self.integral_clamp

        self.integral = I_new
        I = self.ki * self.integral

        # --- Sum and clamp ---
        output = P + I + D
        if self.min_output is not None:
            output = max(self.min_output, output)
        if self.max_output is not None:
            output = min(self.max_output, output)

        if self.debug:
            gs = f" gs={scale:.2f}" if scale != 1.0 else ""
            print(f"[PID] err={error:+.1f}{gs}  P={P:+.2f} I={I:+.2f} "
                  f"D={D:+.2f}  out={output:+.2f}")

        # Save state
        self.previous_error = error
        self.previous_time = now

        return output
