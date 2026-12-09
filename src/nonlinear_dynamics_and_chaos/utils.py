import numpy as np
import sympy as sp
import numdifftools as nd
import contourpy

from typing import Callable, Optional
from dataclasses import dataclass

DT = 0.01
T_MAX = 10

@dataclass
class System:
    f: Callable
    g: Callable
    jac: Optional[Callable] = None
    label: str = ""
    sym: Optional[tuple] = None  # (F, G, x, y) sympy objects, if available

    @classmethod
    def from_strings(cls, f_str, g_str, params=None):
        """Build from expressions such as "y", "-sin(x) - 0.2*y".
        Gives an exact symbolic Jacobian (better than finite differences)."""

        x, y = sp.symbols("x y")
        loc = {"x": x, "y": y, **(params or {})}
        F = sp.sympify(f_str, locals=loc)
        G = sp.sympify(g_str, locals=loc)
        J = sp.Matrix([F, G]).jacobian([x, y])

        def vec(fn, expr):
            return lambda X, Y: fn(X, Y) + 0 * np.asarray(X, dtype=float)

        f = vec(sp.lambdify((x, y), F, "numpy"), F)
        g = vec(sp.lambdify((x, y), G, "numpy"), G)
        jfun = sp.lambdify((x, y), J, "numpy")

        return cls(
            f,
            g,
            lambda X, Y: np.array(jfun(X, Y), dtype=float),
            label=f"x' = {F},   y' = {G}", sym=(F, G, x, y)
        )

    def __call__(self, t, s):
        return [self.f(s[0], s[1]), self.g(s[0], s[1])]

    def jacobian(self, x, y):
        if self.jac is not None:
            return np.asarray(self.jac(x, y), dtype=float)
        
        return nd.Jacobian(lambda p: np.array([self.f(*p), self.g(*p)]))([x, y])


def _grid_eval(fun, xlim, ylim, n):
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    with np.errstate(all="ignore"):
        Z = np.asarray(fun(X, Y), dtype=float) * np.ones_like(X)
    
    # Mask poles/infinities
    finite = np.isfinite(Z)
    if finite.any():
        big = 1e3 * np.nanmedian(np.abs(Z[finite])) + 1e-12
        Z = np.where(finite & (np.abs(Z) < big), Z, np.nan)

    return X, Y, Z

def nullcline_paths(fun, xlim, ylim, n=600):
    """Return list of (k,2) vertex arrays tracing fun(x,y)=0."""
    
    X, Y, Z = _grid_eval(fun, xlim, ylim, n)
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(Z), line_type="Separate")
    
    return [p for p in gen.lines(0.0) if len(p) > 1]

def find_fixed_points(sys, xlim, ylim, n_seeds=15, tol=1e-9, merge_tol=1e-5):
    F = lambda p: np.array([sys.f(*p), sys.g(*p)], dtype=float)
    J = lambda p: sys.jacobian(*p)

    seeds = []
    # (1) Your bisection idea, done properly in 2D: walk along each f-nullcline
    #     and look for sign changes of g. Each one brackets a fixed point.
    for path in nullcline_paths(sys.f, xlim, ylim):
        with np.errstate(all="ignore"):
            gv = sys.g(path[:, 0], path[:, 1])
        idx = np.where(np.sign(gv[:-1]) * np.sign(gv[1:]) <= 0)[0]
        seeds.extend(path[i] for i in idx)
    # (2) A grid of Newton starts. Catches fixed points where g touches zero
    #     without changing sign (the 2D cousin of a "half-stable" point).
    gx = np.linspace(*xlim, n_seeds)
    gy = np.linspace(*ylim, n_seeds)
    seeds.extend(np.array([a, b]) for a in gx for b in gy)

    found = []
    for s in seeds:
        try:
            with np.errstate(all="ignore"):
                sol = root(F, s, jac=J, method="hybr", tol=1e-12)
        except Exception:
            continue
        p = sol.x
        if not np.all(np.isfinite(p)) or np.linalg.norm(F(p)) > tol:
            continue
        if not (xlim[0] <= p[0] <= xlim[1] and ylim[0] <= p[1] <= ylim[1]):
            continue
        if all(np.linalg.norm(p - q) > merge_tol for q in found):
            found.append(p)
    
    return found

def classify(J, tol=1e-6):
    """Classify a fixed point from its Jacobian. Returns (name, stable, hyperbolic)."""

    tr, det = np.trace(J), np.linalg.det(J)
    ev = np.linalg.eigvals(J)
    disc = tr**2 - 4 * det
    scale = max(1.0, np.abs(J).max())

    if abs(det) < tol * scale**2:
        return "degenerate (det J = 0)", None, False
    if det < 0:
        return "saddle", False, True
    if abs(tr) < tol * scale:
        return "center (linear); nonlinear test needed", None, False
    stable = bool(tr < 0)
    word = "stable" if stable else "unstable"
    if abs(disc) < tol * scale**2:
        return f"{word} degenerate/star node", stable, True
    if disc < 0:
        return f"{word} spiral", stable, True
    
    return f"{word} node", stable, True

def _sample_near(p, xlim, ylim, n=60, frac=0.1, seed=0):
    """Random points in a box around p (size = frac of the window)."""
    rng = np.random.default_rng(seed)
    rx = frac * (xlim[1] - xlim[0])
    ry = frac * (ylim[1] - ylim[0])

    return (p[0] + rng.uniform(-rx, rx, n), p[1] + rng.uniform(-ry, ry, n))

def is_conservative(sys, p, xlim, ylim):
    """Divergence test. Returns (passed, hamiltonian_or_None).

    String input: exact symbolic check, plus H with x' = H_y, y' = -H_x.
    Callable input: numerical divergence at random points near p."""
    if sys.sym is not None:
        import sympy as sp
        F, G, x, y = sys.sym
        if sp.simplify(sp.diff(F, x) + sp.diff(G, y)) != 0:
            return False, None
        try:  # H = int F dy + phi(x), with phi chosen so that -H_x = G
            H = sp.integrate(F, y)
            rest = sp.simplify(-G - sp.diff(H, x))
            if rest.has(y):
                return True, None
            H = sp.simplify(H + sp.integrate(rest, x))
        except Exception:
            H = None
        return True, H

    X, Y = _sample_near(p, xlim, ylim, n=25)
    div = [np.trace(sys.jacobian(a, b)) for a, b in zip(X, Y)]
    scale = max(1.0, max(np.abs(sys.jacobian(a, b)).max() for a, b in zip(X, Y)))
    
    return bool(np.max(np.abs(div)) < 1e-6 * scale), None


def reversibility(sys, p, xlim, ylim, tol=1e-8):
    """Check reversing symmetries through the fixed point p = (x0, y0).

    Horizontal line y = y0, with (y - y0) -> -(y - y0) and t -> -t:
        f(x, 2y0 - y) = -f(x, y)   and   g(x, 2y0 - y) =  g(x, y)
    Vertical line x = x0, with (x - x0) -> -(x - x0) and t -> -t:
        f(2x0 - x, y) =  f(x, y)   and   g(2x0 - x, y) = -g(x, y)

    Tested by evaluating at random points near p. The functions are evaluated
    exactly (up to round-off), so agreement at many random points is strong
    evidence the identity holds."""
    x0, y0 = p
    X, Y = _sample_near(p, xlim, ylim)
    refl = lambda c, v: f"-{v}" if abs(c) < 1e-9 else f"{c:.4g} - {v}"
    with np.errstate(all="ignore"):
        f, g = sys.f(X, Y), sys.g(X, Y)
        scale = 1.0 + max(np.abs(f).max(), np.abs(g).max())
        close = lambda a, b: np.all(np.abs(a - b) < tol * scale)
        found = []
        if close(sys.f(X, 2*y0 - Y), -f) and close(sys.g(X, 2*y0 - Y), g):
            found.append(f"y -> {refl(2*y0, 'y')}, t -> -t")
        if close(sys.f(2*x0 - X, Y), f) and close(sys.g(2*x0 - X, Y), -g):
            found.append(f"x -> {refl(2*x0, 'x')}, t -> -t")
    return found


def center_test(sys, p, xlim, ylim):
    """Returns (is_confirmed_center, list_of_reasons)."""
    reasons = []
    cons, H = is_conservative(sys, p, xlim, ylim)
    if cons:
        reasons.append("conservative (div = 0)"
                       + (f", H = {H}" if H is not None else ""))
    for sym in reversibility(sys, p, xlim, ylim):
        reasons.append(f"reversible under {sym}")
    return bool(reasons), reasons

def integrate(f, g, x0, y0, t_max=T_MAX, dt=DT, x_range=(-2, 2), y_range=(-2, 2)):
    """Fixed-step RK4 integration of x' = f(x, y), y' = g(x, y).

    Stops early if the trajectory leaves the plot window or becomes non-finite.
    """

    xs, ys = [x0], [y0]
    x, y = x0, y0
    for _ in range(int(t_max / dt)):
        k1x, k1y = f(x, y), g(x, y)
        k2x, k2y = f(x + dt / 2 * k1x, y + dt / 2 * k1y), g(x + dt / 2 * k1x, y + dt / 2 * k1y)
        k3x, k3y = f(x + dt / 2 * k2x, y + dt / 2 * k2y), g(x + dt / 2 * k2x, y + dt / 2 * k2y)
        k4x, k4y = f(x + dt * k3x, y + dt * k3y), g(x + dt * k3x, y + dt * k3y)
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        if not (np.isfinite(x) and np.isfinite(y)):
            break
        if not (x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]):
            break
        xs.append(x)
        ys.append(y)
    
    return np.array(xs), np.array(ys)

STYLE = {
    "stable":   dict(color="#1f77b4", marker="o", fill=True),
    "unstable": dict(color="#d62728", marker="o", fill=False),
    "saddle":   dict(color="#7f3fbf", marker="X", fill=True),
    "center":   dict(color="#1a9e77", marker="o", fill=False),
    "other":    dict(color="#555555", marker="D", fill=False),
}


def phase_portrait(sys, xlim=(-3, 3), ylim=(-3, 3), n_traj=6, T=30.0,
                   ax=None, title=None, verbose=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))

    # 1. direction field (normalized arrows)
    X, Y = np.meshgrid(np.linspace(*xlim, 25), np.linspace(*ylim, 25))
    with np.errstate(all="ignore"):
        U = sys.f(X, Y) * np.ones_like(X)
        V = sys.g(X, Y) * np.ones_like(X)
        N = np.hypot(U, V)
        N[N == 0] = 1
    ax.quiver(X, Y, U / N, V / N, color="0.75", angles="xy",
              scale=35, width=0.0025, zorder=1)

    # 2. nullclines
    for fun, col, lab in [(sys.f, "#2ca02c", "x-nullcline (x' = 0)"),
                          (sys.g, "#ff7f0e", "y-nullcline (y' = 0)")]:
        Xg, Yg, Z = _grid_eval(fun, xlim, ylim, 600)
        ax.contour(Xg, Yg, Z, levels=[0], colors=col, linewidths=2, zorder=3)
        ax.plot([], [], color=col, lw=2, label=lab)

    # 3. sample trajectories, forward and backward from a grid of starts
    for a in np.linspace(*xlim, n_traj + 2)[1:-1]:
        for b in np.linspace(*ylim, n_traj + 2)[1:-1]:
            for back in (False, True):
                path = integrate(sys, [a, b], xlim, ylim, T, back)
                ax.plot(path[0], path[1], color="0.35", lw=0.8, zorder=2)
            # arrowhead showing direction of motion
            fwd = integrate(sys, [a, b], xlim, ylim, T=0.3)
            if fwd.shape[1] > 1:
                ax.annotate("", xy=fwd[:, -1], xytext=fwd[:, 0], zorder=2,
                            arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8))

    # 4. fixed points, classification, separatrices
    fps = find_fixed_points(sys, xlim, ylim)
    seen = set()
    for p in fps:
        J = sys.jacobian(*p)
        name, stable, hyper = classify(J)
        reasons = []
        if name.startswith("center"):
            confirmed, reasons = center_test(sys, p, xlim, ylim)
            name = "center (nonlinear, confirmed)" if confirmed \
                else "center or weak spiral (undecided)"
        if verbose:
            ev = np.linalg.eigvals(J)
            print(f"({p[0]: .4f}, {p[1]: .4f})  {name:<36} eigenvalues {np.round(ev, 4)}")
            for r in reasons:
                print(f"{'':20}  - {r}")

        if name.startswith("center (nonlinear"):
            key = "center"
        elif name == "saddle":
            key = "saddle"
            # separatrices: start just off the saddle along each eigenvector
            w, vecs = np.linalg.eig(J)
            span = 1e-4 * max(xlim[1] - xlim[0], ylim[1] - ylim[0])
            for lam, v in zip(w.real, vecs.T.real):
                for s in (+1, -1):
                    path = integrate(sys, p + s * span * v, xlim, ylim, T,
                                     backward=(lam < 0))
                    ax.plot(path[0], path[1], color=STYLE["saddle"]["color"],
                            lw=1.8, ls="-" if lam > 0 else "--", zorder=4)
        elif stable is True:
            key = "stable"
        elif stable is False:
            key = "unstable"
        else:
            key = "other"

        st = STYLE[key]
        ax.plot(*p, st["marker"], ms=11, mec=st["color"], mew=2,
                mfc=st["color"] if st["fill"] else "white", zorder=6,
                label=None if name in seen else name)
        seen.add(name)

    ax.plot([], [], color=STYLE["saddle"]["color"], lw=1.8,
            label="unstable manifold") if "saddle" in seen else None
    ax.plot([], [], color=STYLE["saddle"]["color"], lw=1.8, ls="--",
            label="stable manifold") if "saddle" in seen else None

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(title or sys.label, fontsize=10)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    ax.set_aspect("auto")

    return ax, fps
