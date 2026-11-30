"""Solver: direct-stiffness analysis of a 2D pin-jointed truss.

Forward model only. Given geometry, member properties and loads, it returns
displacements, member strains/forces, and load-limit information.
"""
import numpy as np


class Truss:
    """Geometry + nominal member properties of a 2D pin-jointed truss.

    nodes    : (n_nodes, 2) array of x, y positions [m]
    members  : (n_members, 2) int array of node index pairs
    fixed    : list of fixed DOF indices (DOF 2*i = x of node i, 2*i+1 = y)
    E, A, I  : (n_members,) Young's modulus [Pa], area [m^2], 2nd moment [m^4]
    fy       : yield stress [Pa]
    """

    def __init__(self, nodes, members, fixed, E, A, I, fy):
        self.nodes = np.asarray(nodes, float)
        self.members = np.asarray(members, int)
        self.fixed = list(fixed)
        self.E, self.A, self.I = (np.asarray(v, float) for v in (E, A, I))
        self.fy = fy
        self.n_dof = 2 * len(self.nodes)
        self.free = np.setdiff1d(np.arange(self.n_dof), self.fixed)

        # Geometry per member, computed once (it never changes)
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        self.L = np.linalg.norm(d, axis=1)
        self.c, self.s = d[:, 0] / self.L, d[:, 1] / self.L
        # DOF indices of each member's two end nodes: [xA, yA, xB, yB]
        i, j = self.members[:, 0], self.members[:, 1]
        self.dofs = np.stack([2 * i, 2 * i + 1, 2 * j, 2 * j + 1], axis=1)
        # B row maps end displacements to axial strain: eps = B . u_e / L
        self.B = np.stack([-self.c, -self.s, self.c, self.s], axis=1)

    @property
    def n_members(self):
        return len(self.members)


def solve(truss, loads, theta=None):
    """Static solve for one or more load cases.

    loads : (n_cases, n_dof) array of nodal forces [N]
    theta : (n_members,) area factors (1 = nominal). Damage/tolerance enter here.

    Returns dict with displacements u (n_cases, n_dof), strain and force
    (n_cases, n_members).
    """
    theta = np.ones(truss.n_members) if theta is None else np.asarray(theta)
    EA = truss.E * truss.A * theta
    loads = np.atleast_2d(loads)

    # Assemble global stiffness: K_e = (EA/L) * B^T B for each member
    K = np.zeros((truss.n_dof, truss.n_dof))
    for m in range(truss.n_members):
        ke = (EA[m] / truss.L[m]) * np.outer(truss.B[m], truss.B[m])
        idx = truss.dofs[m]
        K[np.ix_(idx, idx)] += ke

    # Remove fixed DOFs and solve all load cases at once
    f = truss.free
    Kff = K[np.ix_(f, f)]
    if np.linalg.cond(Kff) > 1e12:
        raise ValueError("Stiffness matrix is singular: truss is unstable/mechanism.")
    u = np.zeros_like(loads)
    u[:, f] = np.linalg.solve(Kff, loads[:, f].T).T

    # Member strain and axial force (tension positive)
    ue = u[:, truss.dofs]                      # (cases, members, 4)
    strain = np.einsum("cmk,mk->cm", ue, truss.B) / truss.L
    force = strain * EA
    return {"u": u, "strain": strain, "force": force}


def load_factor(truss, loads, theta=None):
    """Multiplier on `loads` at which the first member fails (yield or buckling).

    Corrosion assumption: a thin-walled tube losing wall thickness loses area
    and second moment of area in roughly the same proportion, so both scale
    with theta. Member forces are independent of stiffness (determinate truss),
    so we can solve once with nominal stiffness.
    """
    theta = np.ones(truss.n_members) if theta is None else np.asarray(theta)
    N = solve(truss, loads)["force"]                         # (cases, members)
    A, I = truss.A * theta, truss.I * theta
    cap_t = A * truss.fy
    cap_c = np.minimum(A * truss.fy, np.pi**2 * truss.E * I / truss.L**2)
    cap = np.where(N >= 0, cap_t, cap_c)
    with np.errstate(divide="ignore"):
        ratio = np.where(np.abs(N) > 1e-9, cap / np.abs(N), np.inf)
    return ratio.min()


def warren_truss(panel=4.0, E=210e9, A=2.04e-3, I=3.0e-6, fy=355e6):
    """Baseline 11-member Warren truss (3 bottom panels, equilateral triangles).

    Defaults: S355 steel, 114.3 x 6 mm circular hollow section (approx.).
    Node 0 pinned (x, y fixed), node 3 roller (y fixed).
    """
    h = panel * np.sqrt(3) / 2
    nodes = [(0, 0), (panel, 0), (2 * panel, 0), (3 * panel, 0),
             (panel / 2, h), (1.5 * panel, h), (2.5 * panel, h)]
    members = [(0, 1), (1, 2), (2, 3),            # m0-m2 bottom chord
               (4, 5), (5, 6),                    # m3-m4 top chord
               (0, 4), (4, 1), (1, 5), (5, 2), (2, 6), (6, 3)]  # m5-m10 diagonals
    fixed = [0, 1, 7]
    n = len(members)
    return Truss(nodes, members, fixed, [E] * n, [A] * n, [I] * n, fy)
