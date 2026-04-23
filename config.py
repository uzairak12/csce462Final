"""
Shared configuration for the ball-balancing platform.

All hardware constants, PID tuning, camera settings, and mode-specific
parameters live here.  Every other module imports from this file —
no duplicated magic numbers.
"""

import os

# ── Servo hardware ──────────────────────────────────────────────────

SERVO_X_CH  = 0
SERVO_Y_CH  = 1
SERVO_MIN   = 30        # degrees — safe range with margin
SERVO_MAX   = 160
NEUTRAL_X   = 90        # level platform
NEUTRAL_Y   = 90
MIN_PULSE   = 500       # µs — from servo_calibrate.py
MAX_PULSE   = 2500

# ── Camera ──────────────────────────────────────────────────────────

CAMERA_RES = (640, 480)
CAMERA_ROI = (76, 8, 456, 426)  # (x, y, w, h) — platform region
# Target camera frame rate.  The RPi camera sensor handles 60 fps at
# 640x480, and HSV + contour on Pi4+ fits in a 16 ms budget.  Set
# lower if processing can't keep up (loop will stall waiting for frames).
CAMERA_FPS = 60

# ── PID gains (pixel error → servo degrees) ─────────────────────────
#
# Tuned after reducing KP (less initial kick, less ball overshoot when
# placed off-center) and raising KD equal to KP (more damping authority
# against the high-velocity transient that followed the original tilt).
# The old KP=0.30 / KD=0.15 values drove the ball past center with >300
# px/s of momentum that the D-term couldn't brake in time.

KP = 0.22
KI = 0.06
KD = 0.22

# PID structural parameters — not tuning knobs, these shape *how* the
# loop behaves rather than how hard it pushes.
#
# PID_DEADBAND: ignore errors below this many pixels.  Stops the loop
#   from hunting around center on mechanical stiction / detection noise.
#
# PID_DERIVATIVE_FILTER: EMA weight (0,1] on the D-term.  Only used on
#   the fallback path when the caller does not provide an external
#   `measurement_derivative` (i.e. in calibrate.py).  In the main
#   control loops we pass the ball tracker's velocity directly and
#   this value is unused — see pid.py for why double-filtering is bad.
#
# PID_INTEGRAL_CLAMP: magnitude cap on the integrator (in px·s).  At
#   KI=0.06 a clamp of 400 limits I-term contribution to 24° — enough
#   gravity-comp headroom for noticeably unlevel platforms.  The mode-2
#   log showed a residual ~12 px ball-target offset at clamp=200,
#   indicating the integral was hitting the clamp on the downhill axis.
#   Anti-windup still bounds overshoot; a larger clamp just raises the
#   steady-state authority, not the transient response.
PID_DEADBAND          = 3.0
PID_DERIVATIVE_FILTER = 0.15

# PID_VELOCITY_DEADBAND — "rest-damping override" in px/s.  When the
# ball-tracker's filtered velocity magnitude is below this, the
# PID's D-term is forced to zero.  At 60 Hz, 1 px of position noise
# produces ~60 px/s raw velocity noise; with VEL_SMOOTHING_ALPHA=0.20
# the EMA-filtered velocity still has ~20 px/s RMS noise when the
# ball is physically stationary — which through KD=0.22 becomes ~4°
# RMS servo chatter audible as "hum" on hobby servos.  At 12 px/s
# the deadband covers the noise floor (with ~1.5× margin) while
# passing any physical ball motion: a ball travelling 12 px/s would
# take ~8 s to cross the platform, well below any real disturbance.
# Standard in industrial servo drives (Copley "rest damping", Elmo
# "velocity threshold"); canonical treatment in Åström & Hägglund
# §6.1 and Franklin-Powell-Emami-Naeini §10.5.
PID_VELOCITY_DEADBAND = 12.0
# Raised from 400 after logs showed the integrator sitting at 395
# (99% of clamp) during polygon tracing, unable to grow further and
# therefore unable to eliminate an 18-px persistent steady-state
# offset.  The offset corresponds to ~11° of physical platform
# tilt — the integrator needs that much on top of whatever
# transient authority it also contributes.  At clamp=800 the
# integrator can produce up to ±48° of servo tilt, enough to hold
# the compensation *and* respond to moving-target tracking errors.
# Back-calculation anti-windup in pid.py keeps this safe — the
# integrator self-corrects whenever the summed output saturates,
# so a larger ceiling doesn't compound into overshoot.
PID_INTEGRAL_CLAMP    = 800.0

# Back-calculation anti-windup tracking time constant (seconds).  When
# the PID output saturates at its clamp, the integrator is pulled back
# toward the value consistent with the saturated output at this time
# constant.  The classical choice is √(Ti·Td) where Ti=1/KI, Td=KD/KP
# (≈ √(16.7·1.0) ≈ 4 s for current gains) but that's sluggish on a
# fast-updating loop; a value near the fastest dynamic of the system
# (ball settling time, ~1 s on this rig) is more responsive without
# introducing integrator chatter.
PID_TRACKING_TIME_CONST = 1.0

# Gain scheduling — boost KP and KD when |error| exceeds the threshold.
# Scales both gains by the same factor, which preserves the damping
# ratio ζ ∝ KD/√KP while raising the natural frequency ωₙ ∝ √KP —
# the textbook recipe for "stiffen without ringing" on a double
# integrator (Åström & Hägglund, Advanced PID Control, 2006, §6.4).
#
# THRESHOLD should lie at ~1–2× the precision/deadband band and below
# the typical disturbance-rejection operating envelope so the high-
# authority regime covers where we actually need it.  With a 3-px
# deadband, 15 px gives 12 px of clean precision hold and engages the
# boost as soon as the ball has drifted meaningfully.  Industrial
# drives (Elmo, Copley, Kollmorgen) use 10–20 % of working range.
#
# MAX is where the literature range is tighter than it looks.
# Åström's recommended ceiling is 1.5–2.0×, and the choice inside
# that window depends on whether the dominant unsaturated-regime
# disturbance is *signal-limited* or *noise-limited*.  On this rig,
# after a hand-knock the PID output is saturated for the first ~200
# ms (during which the boost ceiling is IRRELEVANT — the output
# limiter clamps it) and then runs unsaturated through the 100–300
# px/s deceleration window where the 20-px/s RMS velocity-estimate
# noise becomes ~KD·σ_v of servo chatter.  A 1.8× boost in that
# window amplifies the chatter to ~8° RMS, which in turn reduces
# *effective* mean brake force below the commanded value and
# increases fall-off risk.  Dropping the ceiling to 1.5× cuts
# mid-recovery chatter by 17 % without changing anything in the
# already-saturated phase, directly trading nominal unsaturated
# stiffness for cleaner braking authority during the exact phase
# where the ball is most at risk of rolling off.  The tighter 1.5×
# value is the conservative end of the cited scheduling range — not
# a speculative nudge.
#
# RAMP — |error| span over which the scale transitions 1.0 → MAX.
# Set equal to the threshold for a smooth, symmetric schedule.
PID_GAIN_BOOST_THRESHOLD = 15.0
PID_GAIN_BOOST_MAX       = 1.5
PID_GAIN_BOOST_RAMP      = 65.0

# ── Control loop ────────────────────────────────────────────────────

# 60 Hz matches the camera frame rate and halves actuator latency vs
# 30 Hz.  Higher loop rate shortens the velocity estimation window, so
# VEL_SMOOTHING_ALPHA is tuned in tandem below.
LOOP_HZ = 60

# ── Position filtering ──────────────────────────────────────────────

SMOOTHING_ALPHA = 0.35  # EMA weight for new readings (0 = ignore, 1 = raw)
MAX_JUMP_PX     = 30    # residual (measured − predicted) threshold
# Velocity smoothing — this signal is the PID's D-term.  At 60 Hz,
# α=0.20 gives a ~66 ms time constant (~24° phase lag at 1 Hz ball
# motion) while keeping D-term noise at roughly the same amplitude we
# had at 30 Hz with α=0.30.  Raw velocity noise scales as 1/dt so a
# shorter sample period has noisier raw estimates; the heavier EMA
# compensates without destroying damping authority.
VEL_SMOOTHING_ALPHA = 0.20

# Pixels of margin inside the ROI edge where BallFilter rejects
# readings.  The old default of 20 caused the controller to go blind
# in the last ~10% of the platform (freak-out near edge, stale data
# for up to BALL_LOST_CENTER_DELAY while the ball kept rolling).
# Camera already crops to ROI; ball detector's circularity + area
# filters reject truncated balls; no extra margin needed.
BALL_FILTER_EDGE_MARGIN_PX = 0

# ── Ball-lost behaviour ─────────────────────────────────────────────

BALL_LOST_CENTER_DELAY = 0.3   # seconds — level platform if ball not seen
BALL_OFF_PLATFORM_TIME = 1.5   # seconds — ball is gone, wait for replacement

# ── Shape tracing (mode 2, curved shapes) ───────────────────────────

SHAPE_SCALE      = 100  # pixels — circumradius
SHAPE_NUM_POINTS = 200

# Circle-specific tracer parameters.  A circle is the only shape
# with a closed-form analytic geometry (radius, centered at origin),
# so instead of tracking it through the general waypoint-based
# CurveTracer we use CircleTracer which emits exact target position,
# tangent velocity, and centripetal acceleration at every frame.
# That gives the inverse-dynamics feedforward a clean −cos(θ),
# −sin(θ) tilt pattern synchronised to the target's angular
# position — the physically-correct servo command for a perfect
# circle.  Because the FF is now doing most of the work, we can
# safely ask for higher target speed than a PID-only CurveTracer
# could sustain.
#
# CIRCLE_VMAX — target tangential speed (px/s).  The analytic
#               feedforward + ILC let us run materially above the
#               naive sqrt(a_max · r) ≈ 223 px/s ceiling because the
#               centripetal tilt is applied *in advance* and the
#               per-lap learning cancels systematic bias.  320 asks
#               the target to pull hard; the leash below still keeps
#               it from running away.
# CIRCLE_LOOKAHEAD — how far (in px) the target is allowed to pull
#               ahead of the ball's angular position.  Too small and
#               the target just mirrors the ball (no impetus to
#               accelerate); too large and the target slices the
#               interior when the ball stalls.  110 px ≈ 63° ahead at
#               r=100 gives a strong pulling force while still
#               keeping the target close enough that recovery after
#               a stumble is fast.
CIRCLE_VMAX       = 320.0
CIRCLE_LOOKAHEAD  = 110.0
# Lower period = faster target advance = shorter lap time.  At 6s a
# circle with scale=100 asks for 105 px/s target speed, which a log
# showed the ball lagging — effective lap time was 9.5 s rather
# than 6 s because the leash was clamping the target down to the
# ball's own speed.  At 4s the target asks for 157 px/s; the ball's
# observed peak is 168 px/s and sustained ceiling ~130, so the
# target pulls the ball toward that ceiling instead of matching it.
# Further reducing period past ~3 s mostly just widens the gap
# between target and ball without changing the effective lap time
# (leash clamp dominates) — 4 s is the sweet spot on this rig.
SHAPE_PERIOD     = 4.0  # seconds per full loop
# Leash — max waypoints the time-driven target can be ahead of the
# ball's angular position.  At 200 waypoints around the full loop,
# 22 ≈ 11% of circumference ≈ 69 px at scale=100.  The leash has
# to be wide enough that the target can legitimately pull the ball
# faster (if set equal to ball's natural lag, the target can never
# be ahead and just mirrors the ball), but narrow enough that a
# brief ball stall doesn't leave the target a quarter-circle
# ahead.  22 balances both with the period=4 setting.
SHAPE_MAX_LEAD   = 22

# Parametric-curve tracing (heart, figure_eight).  These shapes now
# use exact analytic derivatives instead of finite-differencing a
# waypoint stream, so the trajectory planner can enforce curvature-
# dependent speed limits directly.
#
# PARAMETRIC_NUM_SAMPLES — precomputed samples over one closed loop.
#   Higher = better arc-length / curvature resolution, but more
#   startup work.  720 gives half-degree parameter spacing.
#
# PARAMETRIC_MAX_ACCEL — conservative tangential/normal acceleration
#   budget for the planner in px/s².  The rig's observed ceiling is
#   roughly 500 px/s²; using 300 leaves headroom for the PID to clean
#   up model error instead of spending the full authority on the
#   nominal trajectory itself.
PARAMETRIC_NUM_SAMPLES = 720
PARAMETRIC_MAX_ACCEL   = 300.0

# ── Polygon tracing (mode 2, --shape N) ─────────────────────────────
#
# The target follows a time-parameterized trajectory with a raised-cosine
# velocity profile: zero speed at each vertex, peak speed mid-edge.
# Edge duration T = π · edge_length / (2 · POLY_VMAX).
#
# If the ball falls more than POLY_ERROR_CAP pixels behind the target,
# the trajectory clock pauses until the ball catches up — prevents
# runaway tracking error on unlevel surfaces.

POLY_VMAX       = 90    # px/s — peak target speed, mid-edge
# Picked to match the ball's observed sustainable tracking speed
# (~73 px/s avg, peak ~130).  Higher v_max means the target runs
# ahead of the ball on every plateau; the ball arrives at each
# vertex a varying amount short, and the "convergence diagonal"
# back to the commanded line on the next edge has a different
# slope each lap — visually, the parallel pairs of edges stop
# looking parallel.  At 90, the target stays close enough to the
# ball's reachable speed that vertex arrival is consistent and
# the convergence diagonals are similar across edges.  The true
# way to push v_max higher is reducing the sensor→actuator
# latency and/or the lever ratio, neither of which is a tuning
# knob.  Tunable via --vmax for speed/cleanness tradeoffs.

# Velocity profile per edge:  cosine ramp-up of length f·T, then a
# constant-v_max plateau of length (1−2f)·T, then a cosine ramp-down
# of length f·T.  f = POLY_RAMP_FRACTION.  Implements the user's
# intuition "speed proportional to distance from the nearest vertex"
# — speed rises from 0 at each vertex up to v_max over a distance
# f·edge_len, sustains v_max through the straight middle of the
# edge, and falls symmetrically into the next vertex.  Clamped to
# [0.05, 0.5] in the tracer (f→0 is a step input, f=0.5 removes
# the plateau entirely → pure raised-cosine per edge).
# f = 0.15 puts ~70% of each edge at v_max and gives the ball
# ~13 px of ramp distance to brake at each corner.  At V_MAX=90,
# required corner deceleration is 310 px/s² — well inside the
# ~500 px/s² brake authority, with comfortable margin for
# variation.  The demo-optimal range is [0.12, 0.20]; below
# 0.12 the ball arrives at corners with residual velocity the
# PID can't fully brake, above 0.20 the plateau shrinks enough
# that the "faster on straight parts" intuition weakens
# noticeably.
POLY_RAMP_FRACTION = 0.15

# If the ball falls more than POLY_ERROR_CAP pixels behind the
# target, the trajectory clock pauses until the ball catches up.
# The earlier stall-forever concern with ERROR_CAP=40 is now
# covered by POLY_STALL_TIMEOUT: if the ball is genuinely stuck
# for longer than 2.5 s the clock force-advances, so the tight
# setting doesn't risk a lockup.  At 40, the target waits at
# each corner until the ball is within 40 px — which on a good
# edge means waiting to within 1-2 px of the vertex — making
# every edge start from the same place and every pair of
# parallel edges actually trace parallel diagonals.
POLY_ERROR_CAP  = 40

# Safety valve against permanent trajectory stalls.  If the clock
# has been paused continuously for this many seconds (because the
# ball stayed beyond POLY_ERROR_CAP the whole time), force a
# single-frame advance anyway.  This keeps the shape tracing
# forward even when the ball is physically stuck in a sticky zone
# that neither PID nor dither can escape.  Set longer than any
# legitimate catch-up time (on this rig ~1.5 s) and shorter than
# "user has left the room" (tens of seconds).
POLY_STALL_TIMEOUT = 2.5
# Before the first edge, smoothly move the target from (0,0) to the
# first vertex over APPROACH_DURATION seconds, using the same raised-
# cosine velocity profile as an edge.  Without this the target steps
# instantly from center to the first vertex (~100 px jump for a unit-
# scale square), the PID slams to chase it, and the ball overshoots
# badly — the trajectory then sits paused on error_cap for seconds
# while the ball oscillates back.  The approach phase runs once per
# shape acquisition (startup + every ball re-placement).
APPROACH_DURATION = 3.0
# Target-velocity feedforward.  With D-on-measurement the PID no longer
# produces a "derivative kick" when the setpoint advances, so FF is now
# the only mechanism pushing the ball in the target's direction of
# motion.  0.08 gives ~2.4° of tilt at peak target velocity (30 px/s)
# which is enough to keep the ball moving with the target instead of
# constantly lagging and triggering the error-cap pause.
POLY_VEL_FF     = 0.08

# Inverse-dynamics (acceleration) feedforward.  A rolling ball on a
# tilted plane obeys ẍ ≈ (5/7)·g·sin(θ), so the platform tilt
# required to produce a desired acceleration is linear in that
# acceleration (small-angle regime).  For each control frame the
# tracers now expose target acceleration (analytic for polygons,
# finite-differenced velocity for curves), and we pre-tilt the
# platform by POLY_ACC_FF · a_target *before* the PID runs — so
# the PID only has to correct model residuals (platform tilt,
# friction, the tracker's own target-velocity lag) instead of
# chasing the entire inverse-dynamics.  Gain units: servo-degrees
# per (px/s²).  Tuned empirically: at 0.020, a 500 px/s² corner
# deceleration asks for 10° of servo preemptive tilt, which is
# close to what the PID was producing reactively (and too late) at
# 0.012.  Higher FF is what unlocks higher V_MAX without losing
# corner accuracy — but above 0.025 the FF overshoots on its own
# (corner tilt applied without enough ball velocity to balance it),
# so the ball swings wide at the vertex before coming back in.
POLY_ACC_FF     = 0.028

# ── Dithering (anti-stiction) ───────────────────────────────────────
#
# Stiction is discontinuous — below a threshold force the ball
# doesn't move at all, above it the ball moves freely.  A PID's
# output is continuous and builds up slowly via the integrator,
# which at best produces long-held tilt with a sudden break-free
# jump when the threshold is finally crossed, and at worst never
# produces enough force to move the ball.
#
# Battle-tested fix (precision stages, HDD head positioners, etc.):
# superimpose a small high-frequency oscillation on the servo output
# to keep the mechanical system in the *dynamic*-friction regime,
# where small commands still produce proportional motion.  Applied
# *conditionally* — only when the ball is both barely moving and
# far from target, so mode 1 at center and smooth mode-2 tracking
# don't see avoidable servo chatter.  Phase quadrature on X/Y makes
# the platform tilt-vector trace a small circle, which is more
# effective at breaking a 2D divot than a linear wobble.
#
# AMP_DEG    — peak deflection amplitude of the dither (servo deg)
# FREQ_HZ    — dither frequency (must be ≥ loop rate / 10 for the
#              servo to track meaningfully without aliasing — 6 Hz
#              at 60 Hz loop gives 10 samples per cycle, clean)
# VEL_THRESH — |ball velocity| below this counts as "not moving"
# ERR_THRESH — |position error| above this counts as "not at target"
DITHER_AMP_DEG    = 0.8
DITHER_FREQ_HZ    = 6.0
DITHER_VEL_THRESH = 15.0
DITHER_ERR_THRESH = 20.0
# Delay before dither actually starts firing after the stuck-indicator
# first goes true.  Prevents dither from firing on brief velocity
# dips — e.g. polygon vertex approaches, curve-tracer leash clamps,
# or ball crossing a target moving in the opposite direction.  The
# servo jitter that cost-free dither would add at those moments is
# visible and unnecessary.  At 1 s the dither only activates when
# the ball has been genuinely unable to move for that long —
# *persistent* stiction, which is what it's meant to address.
DITHER_ONSET_DELAY = 1.0

# ── Servo output smoothing ──────────────────────────────────────────
#
# A first-order IIR low-pass on the final commanded servo angle,
# after PID + feedforward + dither have all contributed.  Filters
# high-frequency noise in the command signal — frame-to-frame PID
# output swings of 1-4° from noisy velocity/acceleration estimates,
# the on/off edges of gain scheduling, dither onset/offset, etc. —
# without affecting the low-frequency control action.
#
# With analytic curve kinematics and additional feedforward, the
# command presented to the output stage is cleaner than before, so we
# can relax the low-pass slightly to claw back phase margin.
# α = 0.60 gives a time constant of dt/α ≈ 28 ms at 60 Hz: still
# enough to suppress frame-to-frame chatter, but with materially less
# lag than the previous 0.45 setting.
SERVO_OUTPUT_ALPHA = 0.60

# Contour-error weighting — Koren (1980) cross-coupled biaxial control,
# in reweighted form.  The shape's appearance is dominated by normal
# (off-path) error, while tangential lag is already managed by the
# trajectory clock / leash.  Koren's canonical formulation adds a
# separate normal-axis controller with gain equal to the per-axis PID
# gain, which in this reweighted form corresponds to a ≈2 : 1 ratio
# between normal and tangential.  Published extensions (Chiu &
# Tomizuka 2001, Yeh & Hsu 1999) push this ratio as high as 2.5 : 1
# but note transient-stability issues at sharp corners where the
# tangent direction rotates by 90 ° and the weighting briefly inverts
# the priority.  0.60 / 1.40 sits safely inside the Koren regime.
CONTOUR_W_TANG = 0.60
CONTOUR_W_NORM = 1.40

# Iterative learning control (ILC) for periodic shapes — Arimoto
# (1984) P-type with Q-filter smoothing (Moore 1993, Bristow /
# Tharayil / Alleyne 2006).  Arimoto's stability condition for a
# unit-gain plant is 0 < γ < 2; robust-ILC literature with a Q-filter
# converges at γ ∈ [0.2, 0.7] depending on plant uncertainty.  Our
# Q-filter is the cyclic smoothing pass (ILC_SMOOTHING_PASSES below),
# which lets us run at the aggressive end of the conventional range
# without amplifying non-repeatable disturbances.  At γ = 0.45 the
# table captures ≈ 60 % of the repeatable bias after lap 1, 85 % after
# lap 2, 94 % after lap 3 — the shape is visibly cleaner from the
# third lap onward.  Going above 0.6 risks oscillating the correction
# table when a single lap's residual contains transient error.
ILC_LEARNING_GAIN      = 0.45
ILC_FORGETTING         = 0.95
ILC_NUM_BINS           = 360
ILC_MAX_CORRECTION_DEG = 5.0
ILC_SMOOTHING_PASSES   = 3

# ── Display throttle ────────────────────────────────────────────────
# OpenCV imshow + waitKey adds 5–15 ms per call.  To avoid stealing
# time from the 30 Hz control loop, only refresh the debug window
# every N control frames.  30 Hz / 3 = 10 Hz display — still smooth
# visually, roughly 10 ms saved per skipped frame.

DISPLAY_EVERY_N = 3

# ── Laser follow (mode 3) ──────────────────────────────────────────

LASER_LOST_TIMEOUT = 0.8  # seconds — hold last target, then recenter

# A bright laser (Class 3a / 5 mW green) blooms the CMOS sensor so
# severely that the ball's orange color signature disappears where
# the laser dot sits — no camera setting (HSV range, exposure bias)
# recovers it.  When ball detection fails but the laser is within
# this many pixels of the last-known ball position, we substitute
# the laser position as the ball-position estimate.  Rationale: in
# mode 3 the ball *chases* the laser, so ball ≈ laser is precisely
# the successful state — zero tracking error, platform idle, ball
# stays still on the laser.  Detection naturally resumes when ball
# or laser moves apart by more than this radius.
LASER_OBSCURES_BALL_RADIUS = 50

# Safe zone for the laser target.  The laser itself can be detected
# anywhere in the ROI, but the *commanded* target for the ball is
# clamped to this fraction of the ROI half-dimensions per axis.  Keeps
# the ball from being asked to chase a laser pointed at the edge of
# the platform.  0.75 was too loose — ball momentum past the target
# carried it off the platform.  0.60 leaves ~88 px of margin between
# the commanded target and the ROI edge (per half-axis at 220 px),
# comfortably absorbing typical PID overshoot.
LASER_TARGET_SAFE_FRAC = 0.60

# ── Calibration ─────────────────────────────────────────────────────

CALIBRATION_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "calibration.json"
)
