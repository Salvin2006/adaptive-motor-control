"""
control_lib.py  --  shared building blocks for Steps 2, 7, 9 (and reused later)   [RE 35 VERSION]

Contains:
  PID           discrete PID with anti-windup, filtered derivative and drive current limit
  FixedPID      controller wrapper with constant gains (the baseline)
  Scenario      one disturbance test (Step 9)
  SCENARIOS     the tests used for BOTH the baseline and the adaptive controller
  simulate()    runs a controller on a scenario, returns signals
  metrics()     computes the Step 2 metrics from the signals

Controller interface (so the adaptive controller can drop in later):
    controller.reset()
    V = controller.update(ref, w_meas, i_meas, t)

Drive current limit: a real drive never lets the current reach the 25 A stall value.
We limit the commanded voltage to  Ke*w +/- R*I_LIM  (nominal Ke, R), i.e. a peak current
of about I_LIM. The PID's anti-windup uses these same limits, so the integrator behaves
correctly while the current limit is active.
"""
from dataclasses import dataclass, replace
from typing import Callable
import math
import numpy as np
from motor_model import Motor, Params, NOMINAL, TS

REF_SPEED = 300.0     # rad/s  (~2865 RPM, about 40% of the motor's no-load speed)
REF_LOW = 30.0        # rad/s  low-speed reference used by the friction scenario
T_STEP = 0.2          # s, when the speed reference steps from 0 to REF_SPEED
T_WIN_END = 2.0       # s, end of the "step response window" used for overshoot/settling
T_EVENT_ON, T_EVENT_OFF = 2.0, 4.0   # s, load-event window used in some scenarios
T_END = 6.0           # s, length of every scenario
I_LIM = 8.0           # A, drive peak current limit (about 3x the 2.72 A continuous rating)
V_SAG = 22.0          # V, supply during a sag event (30 V nominal)


# ----------------------------------------------------------------------
# PID controller (Step 7)
# ----------------------------------------------------------------------
class PID:
    """Discrete PID, output in volts, error in rad/s.

    - The integrator stores VOLTS (not error-seconds), so changing Ki at runtime does not
      make the output jump (needed by the adaptive controller later).
    - Anti-windup by clamping: the integrator stops growing when the output is saturated
      and the error would push it further into saturation.
    - Derivative acts on the measurement (no kick on reference steps) and is low-pass
      filtered (time constant Tf).
    - Output limits can be passed per call (v_lo, v_hi) so the drive current limit is respected.
    """

    def __init__(self, Kp, Ki, Kd, Ts=TS, v_max=NOMINAL.V_MAX, Tf=0.01):
        self.Ts, self.v_max, self.Tf = Ts, v_max, Tf
        self.set_gains(Kp, Ki, Kd)
        self.reset()

    def set_gains(self, Kp, Ki, Kd):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd

    def reset(self):
        self.I = 0.0
        self.d_filt = 0.0
        self.w_prev = 0.0

    def update(self, ref, w_meas, v_lo=None, v_hi=None):
        v_lo = -self.v_max if v_lo is None else v_lo
        v_hi = self.v_max if v_hi is None else v_hi
        e = ref - w_meas
        raw_d = (w_meas - self.w_prev) / self.Ts
        a = self.Ts / (self.Tf + self.Ts)
        self.d_filt += a * (raw_d - self.d_filt)
        self.w_prev = w_meas

        u_unsat = self.Kp * e + self.I - self.Kd * self.d_filt
        u = max(v_lo, min(v_hi, u_unsat))
        if u == u_unsat or (u_unsat > v_hi and e < 0) or (u_unsat < v_lo and e > 0):
            self.I += self.Ki * e * self.Ts
        return u


def drive_limits(w_meas, p=NOMINAL, i_lim=I_LIM):
    """Voltage limits that keep the current near +/- i_lim (nominal Ke, R)."""
    hi = min(p.V_MAX, p.Ke * w_meas + p.R * i_lim)
    lo = max(-p.V_MAX, p.Ke * w_meas - p.R * i_lim)
    return lo, hi


class FixedPID:
    """Baseline controller: a PID whose gains never change."""

    def __init__(self, Kp, Ki, Kd):
        self.pid = PID(Kp, Ki, Kd)
        self.gains = (Kp, Ki, Kd)

    def reset(self):
        self.pid.reset()

    def update(self, ref, w_meas, i_meas, t):
        lo, hi = drive_limits(w_meas)
        return self.pid.update(ref, w_meas, lo, hi)

    def current_gains(self):
        return self.gains


# ----------------------------------------------------------------------
# Scenarios (Step 9)
# ----------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    description: str
    load: Callable[[float], float]                 # load torque [N.m] vs time
    params: Callable[[float], Params]              # motor parameters vs time
    ref: Callable[[float], float] = lambda t: REF_SPEED if t >= T_STEP else 0.0
    w_noise: float = 0.0                           # speed-sensor noise std [rad/s]
    has_load_event: bool = False
    duration: float = T_END


def _ev(t):  # 1 during the event window, else 0
    return 1.0 if T_EVENT_ON <= t < T_EVENT_OFF else 0.0


SCENARIOS = {
    "nominal": Scenario(
        "nominal", "Reference condition: light constant load, nothing changes",
        load=lambda t: 0.03, params=lambda t: NOMINAL),
    "load_step": Scenario(
        "load_step", "Load torque 0.01 -> 0.09 N.m at 2 s, back to 0.01 at 4 s",
        load=lambda t: 0.01 + 0.08 * _ev(t), params=lambda t: NOMINAL, has_load_event=True),
    "inertia_x3": Scenario(
        "inertia_x3", "Total inertia is 3x nominal (heavier attached mass), light load",
        load=lambda t: 0.01, params=lambda t: replace(NOMINAL, J=3 * NOMINAL.J)),
    "resistance_drift": Scenario(
        "resistance_drift", "Winding resistance rises 1.0x -> 1.5x over the run (heating), load 0.05",
        load=lambda t: 0.05,
        params=lambda t: replace(NOMINAL, R=NOMINAL.R * (1.0 + 0.5 * min(t / T_END, 1.0)))),
    "friction_lowspeed": Scenario(
        "friction_lowspeed", "Dry friction 4 mN.m with a LOW speed reference of 30 rad/s",
        load=lambda t: 0.01, params=lambda t: replace(NOMINAL, Tc=0.004),
        ref=lambda t: REF_LOW if t >= T_STEP else 0.0),
    "noise_and_sag": Scenario(
        "noise_and_sag", "Speed-sensor noise (3 rad/s) + supply sag 30 -> 22 V during 2-4 s, load 0.05",
        load=lambda t: 0.05,
        params=lambda t: replace(NOMINAL, V_MAX=V_SAG if _ev(t) else NOMINAL.V_MAX), w_noise=3.0),
    "combined": Scenario(
        "combined", "Load step + inertia 2x + resistance +30% + dry friction + noise + sag",
        load=lambda t: 0.015 + 0.06 * _ev(t),
        params=lambda t: replace(NOMINAL, J=2 * NOMINAL.J, R=1.3 * NOMINAL.R, Tc=0.002,
                                 V_MAX=V_SAG if _ev(t) else NOMINAL.V_MAX),
        w_noise=1.5, has_load_event=True),
}
TEST_SCENARIOS = [k for k in SCENARIOS if k != "nominal"]


# ----------------------------------------------------------------------
# Simulator
# ----------------------------------------------------------------------
PARAM_UPDATE_EVERY = 20   # samples (20 ms): how often the motor parameters are refreshed


def simulate(controller, sc: Scenario, seed: int = 0):
    """Run `controller` on scenario `sc`. Returns a dict of signals."""
    n = int(round(sc.duration / TS))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sc.w_noise, n) if sc.w_noise > 0 else np.zeros(n)

    motor = Motor(sc.params(0.0))
    controller.reset()
    cur_p = sc.params(0.0)

    t = np.arange(n) * TS
    ref = np.zeros(n); w = np.zeros(n); wm = np.zeros(n)
    i = np.zeros(n); v = np.zeros(n); TL = np.zeros(n)
    gains = np.zeros((n, 3))
    i_k, w_k = 0.0, 0.0
    has_gains = hasattr(controller, "current_gains")

    for k in range(n):
        tk = k * TS
        if k % PARAM_UPDATE_EVERY == 0:
            p = sc.params(tk)
            if p != cur_p:
                motor.set_params(p)
                cur_p = p
        r = sc.ref(tk)
        w_meas = w_k + noise[k]
        V = controller.update(r, w_meas, i_k, tk)
        T_load = sc.load(tk)
        i_k, w_k = motor.step(V, T_load)
        ref[k], w[k], wm[k], i[k], v[k], TL[k] = r, w_k, w_meas, i_k, V, T_load
        if has_gains:
            gains[k] = controller.current_gains()
    return dict(t=t, ref=ref, w=w, w_meas=wm, i=i, v=v, T_load=TL, gains=gains, scenario=sc)


# ----------------------------------------------------------------------
# Metrics (Step 2)
# ----------------------------------------------------------------------
def _settle_time(t, w, ref_val, t0, t1, band=0.02):
    """Time after t0 until w stays within +/-band*ref for the rest of [t0, t1]."""
    m = (t >= t0) & (t < t1)
    err = np.abs(w[m] - ref_val) > band * abs(ref_val)
    if not err.any():
        return 0.0
    last_bad = np.where(err)[0][-1]
    if last_bad >= len(err) - 1:
        return float("nan")
    return float(t[m][last_bad + 1] - t0)


def metrics(res):
    """All metrics use the TRUE speed (not the noisy measurement)."""
    t, w, ref, i = res["t"], res["w"], res["ref"], res["i"]
    sc = res["scenario"]
    ref_val = sc.ref(T_WIN_END - 0.01)
    m = {}

    win = (t >= T_STEP) & (t < T_WIN_END)
    m["overshoot_pct"] = max(0.0, (w[win].max() - ref_val) / ref_val * 100.0)
    m["settling_s"] = _settle_time(t, w, ref_val, T_STEP, T_WIN_END)

    last = t >= (sc.duration - 0.5)
    m["sse"] = float(np.mean(np.abs(ref[last] - w[last])))
    run = t >= T_STEP
    m["iae"] = float(np.sum(np.abs(ref[run] - w[run])) * TS)
    m["rms_i"] = float(np.sqrt(np.mean(i ** 2)))

    after = t >= T_WIN_END
    m["max_err_after_2s"] = float(np.max(np.abs(ref[after] - w[after])))

    if sc.has_load_event:
        ev = (t >= T_EVENT_ON) & (t < T_EVENT_OFF)
        m["dip"] = float(np.max(ref[ev] - w[ev]))
        m["recovery_s"] = _settle_time(t, w, ref_val, T_EVENT_ON, T_EVENT_OFF)
    else:
        m["dip"] = float("nan"); m["recovery_s"] = float("nan")
    return m
