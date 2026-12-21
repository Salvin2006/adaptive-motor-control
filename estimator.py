"""
estimator.py  --  Steps 11 and 12

Online estimator of
    T_L  effective load torque [N.m]   (external load + dry friction: anything the model does not explain)
    J    total inertia [kg.m^2]
using only signals a real drive has: the measured speed (noisy) and the measured current.

Idea
----
Motor mechanics:   J dw/dt = Kt*i - B*w - T_L
Differentiating a noisy speed directly is hopeless, so both sides are passed through the
same first-order low-pass filter F (time constant TAU). With F(dw/dt) = (w - F w)/TAU:

        F(Kt*i - B*w)  =  J * a_f  +  T_L        where  a_f = (w - F w)/TAU  (filtered acceleration)

This is linear in the unknowns [J, T_L], so a 2-parameter recursive least squares (RLS)
solves it sample by sample.

Two practical fixes that make it work:
  * Inertia can only be learned while the motor is accelerating. When |a_f| is small,
    only T_L is updated and J is frozen (otherwise noise would make J drift).
  * Forgetting factors: T_L is allowed to change quickly (shorter memory),
    J is a slow quantity (long memory).

Use:   est = LoadInertiaEstimator();  est.reset()
       T_hat, J_hat = est.update(w_meas, i_meas)      # once per 1 ms sample
Run this file to do Step 12 (accuracy check). Needs baseline_gains.json from baseline_run.py.
"""
import json, os
import numpy as np
from motor_model import NOMINAL, TS

HERE = os.path.dirname(os.path.abspath(__file__))


class LoadInertiaEstimator:
    def __init__(self, params=NOMINAL, Ts=TS, tau=0.03,
                 lam_T=0.99, lam_J=0.9985, a_thr=150.0,
                 J_range=(0.3, 6.0), T_max=0.3):
        self.Kt, self.B, self.Ts, self.tau = params.Kt, params.B, Ts, tau
        self.J_nom = params.J
        self.alpha = Ts / (tau + Ts)           # low-pass coefficient
        self.lam_T, self.lam_J, self.a_thr = lam_T, lam_J, a_thr
        self.J_lo, self.J_hi = J_range[0] * params.J, J_range[1] * params.J
        self.T_max = T_max
        self.reset()

    def reset(self):
        self.theta = np.array([self.J_nom, 0.0])               # [J, T_L]
        self.P = np.diag([(3.0 * self.J_nom) ** 2, 0.1 ** 2])  # initial uncertainty
        self.w_f = 0.0        # F(w)
        self.u_f = 0.0        # F(Kt*i - B*w)
        self.initialized = False

    def update(self, w_meas, i_meas):
        if not self.initialized:
            self.w_f = w_meas
            self.u_f = self.Kt * i_meas - self.B * w_meas
            self.initialized = True
        a = self.alpha
        self.w_f += a * (w_meas - self.w_f)
        self.u_f += a * ((self.Kt * i_meas - self.B * w_meas) - self.u_f)
        a_f = (w_meas - self.w_f) / self.tau               # filtered acceleration [rad/s^2]
        y = self.u_f

        if abs(a_f) > self.a_thr:
            # excited: full 2-parameter RLS with directional forgetting
            phi = np.array([a_f, 1.0])
            Pphi = self.P @ phi
            K = Pphi / (1.0 + phi @ Pphi)
            self.theta = self.theta + K * (y - phi @ self.theta)
            self.P = self.P - np.outer(K, Pphi)
            s = np.array([1.0 / np.sqrt(self.lam_J), 1.0 / np.sqrt(self.lam_T)])
            self.P = self.P * np.outer(s, s)
        else:
            # not accelerating: update T_L only (scalar RLS), J and cross-terms frozen
            ptt = self.P[1, 1]
            k = ptt / (1.0 + ptt)
            e = y - a_f * self.theta[0] - self.theta[1]
            self.theta[1] += k * e
            self.P[1, 1] = (1.0 - k) * ptt / self.lam_T

        self.theta[0] = min(max(self.theta[0], self.J_lo), self.J_hi)
        self.theta[1] = min(max(self.theta[1], -self.T_max), self.T_max)
        return float(self.theta[1]), float(self.theta[0])


# ----------------------------------------------------------------------
# Step 12: accuracy check on every scenario
# ----------------------------------------------------------------------
def run_estimator(res, est=None):
    est = est or LoadInertiaEstimator()
    est.reset()
    n = len(res["t"])
    T_hat = np.zeros(n); J_hat = np.zeros(n)
    for k in range(n):
        T_hat[k], J_hat[k] = est.update(res["w_meas"][k], res["i"][k])
    return T_hat, J_hat


def truth(res):
    """True effective load torque and true inertia over time for a result dict."""
    sc, t, w = res["scenario"], res["t"], res["w"]
    J_true = np.array([sc.params(tk).J for tk in t])
    Tc = np.array([sc.params(tk).Tc for tk in t])
    T_true = res["T_load"] + Tc * np.tanh(w / 0.5)    # same friction law as motor_model.py
    return T_true, J_true


def check():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from control_lib import FixedPID, SCENARIOS, TEST_SCENARIOS, simulate

    with open(os.path.join(HERE, "baseline_gains.json")) as f:
        g = json.load(f)
    ctrl = FixedPID(g["Kp"], g["Ki"], g["Kd"])

    print("Step 12: estimator accuracy (evaluated after t = 1.5 s, once the startup transient is over)\n")
    print(f"{'scenario':18s}{'J true [1e-4 kg.m2]':>20s}{'J est (end)':>12s}{'J err %':>9s}"
          f"{'T RMS err [N.m]':>17s}{'T max err':>11s}{'T std range':>12s}")
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    figJ, axsJ = plt.subplots(2, 3, figsize=(14, 7))
    for n_, ax, axj in zip(TEST_SCENARIOS, axs.ravel(), axsJ.ravel()):
        res = simulate(ctrl, SCENARIOS[n_])
        T_hat, J_hat = run_estimator(res)
        T_true, J_true = truth(res)
        m = res["t"] >= 1.5
        J_end = float(np.median(J_hat[m][-500:]))
        J_err = 100.0 * (J_end - J_true[-1]) / J_true[-1]
        eT = T_hat[m] - T_true[m]
        print(f"{n_:18s}{J_true[-1]*1e4:20.2f}{J_end*1e4:12.2f}{J_err:9.1f}"
              f"{np.sqrt(np.mean(eT**2)):17.4f}{np.max(np.abs(eT)):11.4f}{np.ptp(T_true[m]):12.3f}")
        ax.plot(res["t"], T_true, "k--", lw=1, label="true")
        ax.plot(res["t"], T_hat, lw=1, label="estimated")
        ax.set_title(n_, fontsize=10); ax.set_xlabel("time [s]"); ax.set_ylabel("load torque [N.m]"); ax.grid(alpha=0.3)
        axj.plot(res["t"], J_true * 1e4, "k--", lw=1, label="true")
        axj.plot(res["t"], J_hat * 1e4, lw=1, label="estimated")
        axj.set_title(n_, fontsize=10); axj.set_xlabel("time [s]"); axj.set_ylabel("inertia [1e-4 kg.m2]"); axj.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8); axsJ[0, 0].legend(fontsize=8)
    fig.suptitle("Load-torque estimate vs truth (fixed PID driving the motor)")
    figJ.suptitle("Inertia estimate vs truth")
    fig.tight_layout(); figJ.tight_layout()
    fig.savefig(os.path.join(HERE, "estimator_load.png"), dpi=120)
    figJ.savefig(os.path.join(HERE, "estimator_inertia.png"), dpi=120)
    print("\nSaved: estimator_load.png, estimator_inertia.png")


if __name__ == "__main__":
    check()
