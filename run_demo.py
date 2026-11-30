"""End-to-end demo: hidden damaged bridge -> noisy sensors -> monitor -> verdict."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from solver import warren_truss, load_factor
from measurement import Sensor, make_true_state, measure
from monitor import Monitor

import sys
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
truss = warren_truss()
n_dof, n_mem = truss.n_dof, truss.n_members

# ---- Load cases: a 50 kN test load placed at three different nodes ----------
P = -50e3
loads = np.zeros((3, n_dof))
loads[0, 2 * 1 + 1] = P   # node 1 (bottom), y
loads[1, 2 * 2 + 1] = P   # node 2 (bottom), y
loads[2, 2 * 5 + 1] = P   # node 5 (top centre), y

# ---- Sensors: 2 strain gauges + 3 displacement sensors ----------------------
sensors = [
    Sensor("strain", 3, 2e-6),        # top chord m3, 2 microstrain noise
    Sensor("strain", 7, 2e-6),        # diagonal m7
    Sensor("disp", 2 * 1 + 1, 5e-5),  # node 1 vertical, 0.05 mm noise
    Sensor("disp", 2 * 2 + 1, 5e-5),  # node 2 vertical
    Sensor("disp", 2 * 3 + 0, 5e-5),  # node 3 horizontal (roller slides)
]

# ---- Measurement generator: hidden truth + noisy readings -------------------
truth = make_true_state(n_mem, rng, n_damaged=1)
meas = measure(truss, truth, loads, sensors, rng)
print(f"Hidden truth: damaged member(s) {np.where(truth.damaged)[0]}, "
      f"theta = {np.round(truth.theta, 3)}")
print(f"Using {meas.n_measurements} measurements "
      f"({len(sensors)} sensors x {len(loads)} load cases)\n")

# ---- Monitor: infer theta from the measurements only -----------------------
mon = Monitor(truss)
mon.fit(meas)
s = mon.summary()
print(f"MCMC acceptance rate: {mon.acceptance:.2f}")
print(" member  true    median  90% interval     P(damaged)")
for i in range(n_mem):
    mark = "  <-- truly damaged" if truth.damaged[i] else ""
    print(f"  m{i:<4} {truth.theta[i]:.3f}   {s['median'][i]:.3f}   "
          f"[{s['lo90'][i]:.3f}, {s['hi90'][i]:.3f}]   {s['p_damaged'][i]:6.1%}{mark}")
print(f"\nFlagged at >95%: {list(mon.flagged())}")

# ---- Load limit: crowd load = 10 kN at every deck (bottom) node -------------
crowd = np.zeros((1, n_dof))
crowd[0, [3, 5]] = -10e3
lf = mon.load_limit(crowd)
lf_nominal = load_factor(truss, crowd)
lf_true = load_factor(truss, crowd, truth.theta)
print(f"\nCrowd-load failure factor: nominal {lf_nominal:.1f}, true {lf_true:.1f}, "
      f"posterior median {np.median(lf):.1f}, cautious (5th pct) {np.percentile(lf, 5):.1f}")

# ---- Plot -------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
cols = ["tab:red" if d else "tab:blue" for d in truth.damaged]
ax[0].bar(range(n_mem), s["p_damaged"], color=cols)
ax[0].axhline(0.95, ls="--", c="k", lw=1)
ax[0].set(xlabel="member", ylabel="P(damaged)", title="Damage probability (red = truly damaged)",
          xticks=range(n_mem), ylim=(0, 1.05))
ax[1].errorbar(range(n_mem), s["median"], yerr=[s["median"] - s["lo90"], s["hi90"] - s["median"]],
               fmt="o", capsize=3, label="posterior median, 90% interval")
ax[1].plot(range(n_mem), truth.theta, "rx", ms=9, label="true value")
ax[1].set(xlabel="member", ylabel="area factor θ", title="Inferred member condition",
          xticks=range(n_mem))
ax[1].legend(fontsize=8)
ax[2].hist(lf, bins=40, color="tab:blue", alpha=0.7)
ax[2].axvline(lf_true, c="r", label="true")
ax[2].axvline(np.percentile(lf, 5), c="k", ls="--", label="5th percentile")
ax[2].set(xlabel="failure load factor", ylabel="count", title="Revised load limit")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("demo_result.png", dpi=120)
print("\nSaved demo_result.png")
