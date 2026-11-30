"""Validation tests for the solver (run with: pytest test_solver.py)."""
import numpy as np

from solver import warren_truss, solve


def _vertical_load(truss, node, P=-50e3):
    f = np.zeros((1, truss.n_dof))
    f[0, 2 * node + 1] = P
    return f


def test_zero_load_gives_zero_response():
    t = warren_truss()
    r = solve(t, np.zeros((1, t.n_dof)))
    assert np.allclose(r["u"], 0) and np.allclose(r["force"], 0)


def test_equilibrium_at_every_free_node():
    t = warren_truss()
    f = _vertical_load(t, 5)
    N = solve(t, f)["force"][0]
    internal = np.zeros(t.n_dof)
    for m in range(t.n_members):          # member force acting on its end nodes
        internal[t.dofs[m]] += N[m] * t.B[m]
    # Internal forces balance applied loads at every unrestrained DOF
    assert np.allclose(internal[t.free], f[0, t.free], atol=1e-6)


def test_symmetric_load_symmetric_forces():
    t = warren_truss()
    f = _vertical_load(t, 5)               # top centre node
    N = solve(t, f)["force"][0]
    mirror = [2, 1, 0, 4, 3, 10, 9, 8, 7, 6, 5]
    assert np.allclose(N, N[mirror])


def test_determinate_forces_independent_of_stiffness():
    t = warren_truss()
    f = _vertical_load(t, 1)
    N1 = solve(t, f)["force"]
    N2 = solve(t, f, theta=np.linspace(0.7, 1.1, t.n_members))["force"]
    assert np.allclose(N1, N2)


def test_weaker_member_strains_more():
    t = warren_truss()
    f = _vertical_load(t, 1)
    theta = np.ones(t.n_members)
    theta[0] = 0.8
    e0 = solve(t, f)["strain"][0, 0]
    e1 = solve(t, f, theta)["strain"][0, 0]
    assert np.isclose(e1, e0 / 0.8)
