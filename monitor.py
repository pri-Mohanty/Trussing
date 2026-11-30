"""Monitor: Bayesian inference of member area factors from measurements.

Knows: truss geometry + nominal properties, the load cases, the sensors and
their noise levels, and the noisy readings. Does NOT know the true theta.

Model, per member i:
  prior      theta_i ~ (1 - w) * Normal(1, tol_sd)       "healthy"
                     +      w  * Uniform(lo, hi)          "damaged"
  likelihood reading = solver_prediction(theta) + Normal(0, sigma)
Inference: adaptive random-walk Metropolis (MCMC) over all members at once.
"""
import numpy as np

from solver import solve, load_factor


class Monitor:
    def __init__(self, truss, tol_sd=0.02, w_damaged=0.1, dmg_bounds=(0.65, 0.93)):
        self.truss = truss
        self.tol_sd = tol_sd
        self.w = w_damaged
        self.lo, self.hi = dmg_bounds

    # ---- model pieces -------------------------------------------------
    def _component_densities(self, theta):
        """Healthy and damaged prior densities for each member (each weighted)."""
        p_h = (1 - self.w) * np.exp(-0.5 * ((theta - 1) / self.tol_sd) ** 2) / (
            self.tol_sd * np.sqrt(2 * np.pi))
        inside = (theta > self.lo) & (theta < self.hi)
        p_d = self.w * inside / (self.hi - self.lo)
        return p_h, p_d

    def log_prior(self, theta):
        p_h, p_d = self._component_densities(theta)
        total = p_h + p_d
        return -np.inf if np.any(total <= 0) else np.sum(np.log(total))

    def predict(self, theta, meas):
        result = solve(self.truss, meas.loads, theta)
        return np.stack([s.read(result) for s in meas.sensors], axis=1)

    def log_likelihood(self, theta, meas):
        sigma = np.array([s.sigma for s in meas.sensors])
        r = (meas.values - self.predict(theta, meas)) / sigma
        return -0.5 * np.sum(r**2)

    def log_post(self, theta, meas):
        lp = self.log_prior(theta)
        return lp if not np.isfinite(lp) else lp + self.log_likelihood(theta, meas)

    # ---- inference ----------------------------------------------------
    def fit(self, meas, n_steps=40000, burn=15000, seed=0):
        """Run MCMC; returns posterior samples of theta, shape (n_kept, n_members)."""
        rng = np.random.default_rng(seed)
        d = self.truss.n_members
        theta = np.ones(d)
        lp = self.log_post(theta, meas)
        cov = (0.02**2) * np.eye(d)
        samples, accepted = [], 0

        for step in range(n_steps):
            # Adapt the proposal shape once, half way through burn-in,
            # using the spread of samples so far (adaptive Metropolis).
            if step == burn // 2:
                cov = np.cov(np.array(samples).T) * 2.38**2 / d + 1e-8 * np.eye(d)
            prop = rng.multivariate_normal(theta, cov)
            lp_prop = self.log_post(prop, meas)
            if np.log(rng.random()) < lp_prop - lp:
                theta, lp = prop, lp_prop
                if step >= burn:
                    accepted += 1
            samples.append(theta.copy())

        self.acceptance = accepted / (n_steps - burn)
        self.samples = np.array(samples[burn:])
        return self.samples

    # ---- summaries ----------------------------------------------------
    def p_damaged(self):
        """Posterior probability each member is in the 'damaged' component.

        Averages, over samples, the probability that the sample came from the
        damaged component (smoother than just counting samples below a cut-off).
        """
        p_h, p_d = self._component_densities(self.samples)
        return np.mean(p_d / (p_h + p_d), axis=0)

    def flagged(self, threshold=0.95):
        return np.where(self.p_damaged() > threshold)[0]

    def summary(self):
        q = np.percentile(self.samples, [5, 50, 95], axis=0)
        return {"median": q[1], "lo90": q[0], "hi90": q[2], "p_damaged": self.p_damaged()}

    def load_limit(self, pattern, n_draws=2000, seed=0):
        """Distribution of the failure load factor for a load `pattern`."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.samples), size=n_draws)
        return np.array([load_factor(self.truss, pattern, self.samples[k]) for k in idx])
