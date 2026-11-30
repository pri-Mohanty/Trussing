"""Measurement generator: builds a hidden 'real' bridge and fakes sensor data.

The monitor must never see the TrueState; it only receives the Measurements.
"""
from dataclasses import dataclass
import numpy as np

from solver import solve


@dataclass
class Sensor:
    kind: str      # "strain" (index = member) or "disp" (index = DOF)
    index: int
    sigma: float   # noise standard deviation, in the sensor's units

    def read(self, result):
        """Pick this sensor's noise-free value from a solver result (all cases)."""
        if self.kind == "strain":
            return result["strain"][:, self.index]
        if self.kind == "disp":
            return result["u"][:, self.index]
        raise ValueError(f"Unknown sensor kind {self.kind!r}")


@dataclass
class TrueState:
    theta: np.ndarray         # actual area factor of every member
    damaged: np.ndarray       # boolean mask: which members were damaged


@dataclass
class Measurements:
    loads: np.ndarray         # (n_cases, n_dof) the load cases applied
    sensors: list             # list of Sensor
    values: np.ndarray        # (n_cases, n_sensors) noisy readings

    @property
    def n_measurements(self):
        """Brief's definition: one sensor reading in one load case."""
        return self.values.size


def make_true_state(n_members, rng, tol_sd=0.02, n_damaged=1, dmg_range=(0.1, 0.3)):
    """Sample a 'real' bridge: tolerances on every member, damage on some."""
    theta = 1.0 + tol_sd * rng.standard_normal(n_members)        # manufacturing tolerance
    damaged = np.zeros(n_members, bool)
    hit = rng.choice(n_members, size=n_damaged, replace=False)
    damaged[hit] = True
    theta[hit] *= 1.0 - rng.uniform(*dmg_range, size=n_damaged)  # 10-30% area loss
    return TrueState(theta, damaged)


def measure(truss, true_state, loads, sensors, rng):
    """Run the solver on the real bridge, read the sensors, add noise."""
    result = solve(truss, loads, true_state.theta)
    clean = np.stack([s.read(result) for s in sensors], axis=1)  # (cases, sensors)
    sigma = np.array([s.sigma for s in sensors])
    noisy = clean + sigma * rng.standard_normal(clean.shape)
    return Measurements(np.atleast_2d(loads), sensors, noisy)
