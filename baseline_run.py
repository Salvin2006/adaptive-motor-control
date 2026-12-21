"""
baseline_run.py  --  Steps 8 and 10

Step 8 : tune ONE fixed PID at the nominal condition.
Step 10: run that fixed PID on every disturbance scenario -> the "before" table.

Outputs (written next to this file):
    baseline_gains.json      the tuned (Kp, Ki, Kd)   -> reused by later steps
    baseline_results.csv     the "before" table
    baseline_speed.png       speed vs reference, all scenarios
    baseline_current.png     motor current, all scenarios

Run:  python baseline_run.py
"""
import csv, json, os
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from control_lib import (FixedPID, SCENARIOS, TEST_SCENARIOS, simulate, metrics, replace)

HERE = os.path.dirname(os.path.abspath(__file__))
KD_MAX = 0.005   # derivative gain is capped: a big Kd just amplifies sensor noise


# ----------------------------------------------------------------------
# Step 8: tune at the nominal condition
# ----------------------------------------------------------------------
# Tuning uses the nominal scenario WITH sensor noise (1.5 rad/s = 0.5% of the target). Without noise,
# the optimizer pushes the gains to huge values (Kp > 10) that no real drive
# could use -- that would be an unrealistically strong baseline.
TUNE_SC = replace(SCENARIOS["nominal"], duration=3.0, w_noise=1.5)
LAMBDA_CHATTER = 0.1   # weight on voltage chatter (penalises noisy, aggressive gains)


def tuning_cost(logk):
    Kp, Ki, Kd = np.exp(logk[0]), np.exp(logk[1]), min(np.exp(logk[2]), KD_MAX)
    if Kp > 3 or Ki > 200:
        return 1e6
    r = simulate(FixedPID(Kp, Ki, Kd), TUNE_SC)
    m = metrics(r)
    st = 1.8 if np.isnan(m["settling_s"]) else m["settling_s"]
    chatter = np.std(np.diff(r["v"]))
    # tracking error + overshoot above 5% + settling time + noise-induced chatter
    return m["iae"] + 0.5 * max(0.0, m["overshoot_pct"] - 5.0) + 0.5 * st + LAMBDA_CHATTER * chatter * 100


def tune_baseline():
    best = None
    for x0 in ([np.log(0.3), np.log(3.0), np.log(1e-3)],
               [np.log(0.1), np.log(1.0), np.log(1e-4)],
               [np.log(0.03), np.log(0.3), np.log(1e-4)]):
        r = minimize(tuning_cost, x0, method="Nelder-Mead",
                     options=dict(xatol=1e-3, fatol=1e-5, maxiter=300))
        if best is None or r.fun < best.fun:
            best = r
    Kp, Ki, Kd = np.exp(best.x[0]), np.exp(best.x[1]), min(np.exp(best.x[2]), KD_MAX)
    return float(Kp), float(Ki), float(Kd)


# ----------------------------------------------------------------------
# Step 10: run everything
# ----------------------------------------------------------------------
def fmt(x, nd=2, nan_text="-"):
    return nan_text if (x != x) else f"{x:.{nd}f}"


def main():
    print("Step 8: tuning the fixed PID at nominal conditions ...")
    Kp, Ki, Kd = tune_baseline()
    print(f"  tuned gains:  Kp = {Kp:.4f}   Ki = {Ki:.4f}   Kd = {Kd:.6f}")
    with open(os.path.join(HERE, "baseline_gains.json"), "w") as f:
        json.dump(dict(Kp=Kp, Ki=Ki, Kd=Kd), f, indent=2)

    ctrl = FixedPID(Kp, Ki, Kd)
    names = ["nominal"] + TEST_SCENARIOS
    results = {n: simulate(ctrl, SCENARIOS[n]) for n in names}
    table = {n: metrics(results[n]) for n in names}

    print("\nStep 10: the 'before' table (fixed PID)")
    hdr = f"{'scenario':18s}{'overshoot%':>11s}{'settle[s]':>10s}{'sse':>7s}{'IAE':>8s}{'Irms[A]':>9s}{'maxErr>2s':>10s}{'dip':>7s}{'recov[s]':>9s}"
    print(hdr); print("-" * len(hdr))
    for n in names:
        m = table[n]
        print(f"{n:18s}{m['overshoot_pct']:11.2f}{fmt(m['settling_s'],3,'never'):>10s}"
              f"{m['sse']:7.3f}{m['iae']:8.2f}{m['rms_i']:9.2f}{m['max_err_after_2s']:10.2f}"
              f"{fmt(m['dip']):>7s}{fmt(m['recovery_s'],3):>9s}")
    print("\nColumns: overshoot of the first speed step; settling = time to stay within 2%; sse = mean |error|"
          " over the last 0.5 s [rad/s]; IAE = integral of |error| [rad];\nmaxErr>2s = worst |error| after t=2 s"
          " [rad/s]; dip/recov = worst speed drop and recovery time after the load/sag event (scenarios that have one).")

    with open(os.path.join(HERE, "baseline_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = ["overshoot_pct", "settling_s", "sse", "iae", "rms_i", "max_err_after_2s", "dip", "recovery_s"]
        w.writerow(["scenario"] + keys)
        for n in names:
            w.writerow([n] + [("" if table[n][k] != table[n][k] else round(table[n][k], 4)) for k in keys])

    # plots
    for sig, label, fname in (("w", "speed [rad/s]", "baseline_speed.png"),
                              ("i", "current [A]", "baseline_current.png")):
        fig, axs = plt.subplots(2, 3, figsize=(14, 7))
        for ax, n in zip(axs.ravel(), TEST_SCENARIOS):
            r = results[n]
            if sig == "w":
                ax.plot(r["t"], r["ref"], "k--", lw=1, label="reference")
            ax.plot(r["t"], r[sig], lw=1.2, label="fixed PID")
            ax.set_title(n, fontsize=10); ax.set_xlabel("time [s]"); ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"Fixed PID (Kp={Kp:.3f}, Ki={Ki:.3f}, Kd={Kd:.5f}): {label}", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(HERE, fname), dpi=120)
        plt.close(fig)
    print("\nSaved: baseline_gains.json, baseline_results.csv, baseline_speed.png, baseline_current.png")


if __name__ == "__main__":
    main()
