"""
motor_model.py  --  Steps 3-6 of the roadmap  (REAL MOTOR VERSION)

Motor: maxon RE 35, 90 W, graphite brushes, nominal voltage 30 V, part number 273753.
All motor constants below come from the published maxon datasheet.

    Datasheet value                      ->  model parameter
    Terminal resistance 1.2 ohm          ->  R
    Terminal inductance 0.34 mH          ->  L
    Torque constant 38.9 mNm/A           ->  Kt
    Speed constant 246 rpm/V             ->  Ke = 1/(246 rpm/V in rad/s/V)  (equals Kt in SI units)
    Rotor inertia 67.9 gcm^2             ->  part of J
    No-load current 94.1 mA, no-load speed 7280 rpm  ->  viscous friction B = Kt*I0/w0
    Nominal voltage 30 V                 ->  V_MAX
    Max continuous torque 102 mNm        ->  upper limit for the load we apply

NOT in the datasheet (our test-rig choices, stated in the report):
    * the load inertia J_LOAD: a 60 mm diameter x 11 mm steel disc on the shaft (about 0.25 kg)
    * the load torque profiles and the dry-friction level used in some scenarios

Equations (state x = [i, w]):
    L di/dt = V - R i - Ke w
    J dw/dt = Kt i - B w - T_load

The motor is linear between samples, so we use an exact zero-order-hold
discretization (matrix exponential) once per parameter set; each control step is
then a few multiplications. This keeps simulations fast (thousands are needed later).

Other files import this:   from motor_model import Motor, Params, NOMINAL
Run this file directly to do Step 6 (validation against physics AND the datasheet).
"""
from dataclasses import dataclass, replace
import math
import numpy as np
from scipy.linalg import expm

# ---------------- datasheet values (maxon RE 35, 273753) ----------------
DS_R = 1.2                     # ohm
DS_L = 0.34e-3                 # H
DS_KT = 38.9e-3                # N.m/A
DS_KE = 1.0 / (246.0 * 2.0 * math.pi / 60.0)   # V/(rad/s) from 246 rpm/V
DS_J_ROTOR = 67.9e-7           # kg.m^2   (67.9 gcm^2)
DS_I0 = 94.1e-3                # A   no-load current
DS_W0 = 7280.0 * 2.0 * math.pi / 60.0          # rad/s  no-load speed
DS_V_NOM = 30.0                # V
DS_T_CONT = 102e-3             # N.m max continuous torque
DS_TAU_M = 5.37e-3             # s   mechanical time constant (rotor only)
DS_I_STALL = 25.1              # A
DS_T_STALL = 976e-3            # N.m

# ---------------- derived / rig choices ----------------
DS_B = DS_KT * DS_I0 / DS_W0   # viscous friction from the no-load point
J_LOAD = 1.13e-4               # kg.m^2: 60 mm x 11 mm steel disc (0.5*m*r^2 with m ~ 0.25 kg, r = 30 mm)


@dataclass(frozen=True)
class Params:
    R: float = DS_R
    L: float = DS_L
    Ke: float = DS_KE
    Kt: float = DS_KT
    J: float = DS_J_ROTOR + J_LOAD   # total inertia = rotor + load disc  [kg.m^2]
    B: float = DS_B
    Tc: float = 0.0        # Coulomb (dry) friction torque [N.m]; 0 = off
    V_MAX: float = DS_V_NOM


NOMINAL = Params()
TS = 0.001  # controller sample time [s] = 1 kHz


class Motor:
    """Simulates the motor with a fixed sample time Ts. Call step(V, T_load) once per sample."""

    def __init__(self, params: Params = NOMINAL, Ts: float = TS):
        self.Ts = Ts
        self.i = 0.0
        self.w = 0.0
        self.set_params(params)

    def set_params(self, params: Params):
        self.p = params
        p = self.p
        A = np.array([[-p.R / p.L, -p.Ke / p.L],
                      [p.Kt / p.J, -p.B / p.J]])
        Bm = np.array([[1.0 / p.L, 0.0],
                       [0.0, -1.0 / p.J]])   # columns: V, T_load
        M = np.zeros((4, 4))
        M[:2, :2] = A
        M[:2, 2:] = Bm
        E = expm(M * self.Ts)
        Ad, Bd = E[:2, :2], E[:2, 2:]
        self._a11, self._a12 = float(Ad[0, 0]), float(Ad[0, 1])
        self._a21, self._a22 = float(Ad[1, 0]), float(Ad[1, 1])
        self._bv1, self._bt1 = float(Bd[0, 0]), float(Bd[0, 1])
        self._bv2, self._bt2 = float(Bd[1, 0]), float(Bd[1, 1])

    def reset(self, i=0.0, w=0.0):
        self.i, self.w = i, w

    def step(self, V: float, T_load: float = 0.0):
        """Advance one sample. Returns (current, speed). V is clipped to +/- V_MAX."""
        p = self.p
        V = max(-p.V_MAX, min(p.V_MAX, V))
        T = T_load + p.Tc * math.tanh(self.w / 0.5)   # smooth dry friction, opposes motion
        i, w = self.i, self.w
        self.i = self._a11 * i + self._a12 * w + self._bv1 * V + self._bt1 * T
        self.w = self._a21 * i + self._a22 * w + self._bv2 * V + self._bt2 * T
        return self.i, self.w


# ----------------------------------------------------------------------
# Training ranges for Step 13 (documented here so the model and the data agree)
# ----------------------------------------------------------------------
CONDITION_RANGES = {
    "J_mult": (0.5, 4.0),        # total inertia as a multiple of nominal (lighter or heavier attached mass)
    "T_load": (0.0, 0.09),       # N.m, up to ~88% of the 102 mNm continuous rating
    "R_mult": (1.0, 1.5),        # winding resistance multiple (cold -> hot)
}


# ----------------------------------------------------------------------
# Step 6: validation
# ----------------------------------------------------------------------
def _open_loop(params, V=12.0, T_load=0.0, t_end=4.0):
    m = Motor(params)
    n = int(t_end / TS)
    t = np.arange(n) * TS
    w = np.zeros(n); i = np.zeros(n)
    for k in range(n):
        i[k], w[k] = m.step(V, T_load)
    return t, i, w


def _time_to_63(t, w):
    return float(t[np.argmax(w >= 0.632 * w[-1])])


def validate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = NOMINAL
    V = 12.0
    cases = {
        "nominal (no load)":          (p, 0.0),
        "load 0.05 N.m":              (p, 0.05),
        "inertia x3 (no load)":       (replace(p, J=3 * p.J), 0.0),
        "resistance +30% (no load)":  (replace(p, R=1.3 * p.R), 0.0),
    }
    results = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (pp, T) in cases.items():
        t, i, w = _open_loop(pp, V, T)
        results[name] = (t, i, w)
        ax[0].plot(t, w, label=name)
        ax[1].plot(t, i, label=name)
    ax[0].set(title="Speed, open loop, V = 12 V", xlabel="time [s]", ylabel="speed [rad/s]")
    ax[1].set(title="Current", xlabel="time [s]", ylabel="current [A]")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("model_validation.png", dpi=130)

    def w_ss(pp, T):   # closed-form steady state: set both derivatives to zero
        return (pp.Kt * V - pp.R * T) / (pp.R * pp.B + pp.Ke * pp.Kt)

    print("\nStep 6a: model vs closed-form physics\n" + "-" * 66)
    ok = True
    for name, (pp, T) in cases.items():
        sim, theory = results[name][2][-1], w_ss(pp, T)
        good = abs(sim - theory) / theory < 0.01
        ok &= good
        print(f"{name:28s} final speed sim={sim:7.2f}  theory={theory:7.2f}  {'PASS' if good else 'FAIL'}")

    t63_nom = _time_to_63(*results["nominal (no load)"][::2])
    t63_j3 = _time_to_63(*results["inertia x3 (no load)"][::2])
    c1 = t63_j3 > 1.5 * t63_nom
    c2 = results["load 0.05 N.m"][2][-1] < results["nominal (no load)"][2][-1]
    c3 = results["resistance +30% (no load)"][2][-1] < results["nominal (no load)"][2][-1]
    print(f"\nrise time (63%): nominal {t63_nom*1000:.0f} ms, inertia x3 {t63_j3*1000:.0f} ms  {'PASS' if c1 else 'FAIL'}")
    print(f"heavier load -> lower speed: {'PASS' if c2 else 'FAIL'}")
    print(f"higher resistance -> lower speed: {'PASS' if c3 else 'FAIL'}")

    print("\nStep 6b: model vs the maxon datasheet's own derived numbers\n" + "-" * 66)
    tau_m = DS_J_ROTOR * p.R / (p.Kt * p.Ke)
    i_stall = DS_V_NOM / p.R
    t_stall = p.Kt * i_stall
    w0 = DS_V_NOM * p.Kt / (p.R * p.B + p.Ke * p.Kt)
    rows = [
        ("mech. time constant, rotor only [ms]", tau_m * 1e3, DS_TAU_M * 1e3, 0.03),
        ("stall current [A]",                    i_stall,     DS_I_STALL,     0.03),
        ("stall torque [mNm]",                   t_stall*1e3, DS_T_STALL*1e3, 0.03),
        ("no-load speed [rpm]",                  w0*60/(2*math.pi), 7280.0,   0.03),
    ]
    c4 = True
    for name, model, ds, tol in rows:
        good = abs(model - ds) / ds < tol
        c4 &= good
        print(f"{name:40s} model={model:9.2f}  datasheet={ds:9.2f}  {'PASS' if good else 'FAIL'}")
    print(f"(total inertia with the load disc = {p.J*1e7:.0f} gcm^2 = {p.J:.3e} kg.m^2; "
          f"mechanical time constant of the whole rig = {p.J*p.R/(p.Kt*p.Ke)*1e3:.0f} ms)")
    print("\nOVERALL:", "ALL CHECKS PASSED" if (ok and c1 and c2 and c3 and c4) else "SOMETHING IS WRONG")
    print("Saved plot: model_validation.png")


if __name__ == "__main__":
    validate()
