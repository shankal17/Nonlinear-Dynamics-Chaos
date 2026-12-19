import numpy as np
import sympy as sp
import numdifftools as nd
import contourpy
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.spatial import cKDTree
from typing import Callable, Optional
from dataclasses import dataclass

@dataclass
class System:
    """A 2D autonomous system x' = f(x, y), y' = g(x, y).

    Attributes
    ----------
    f : callable
        Right-hand side for x', called as f(X, Y)
    g : callable
        Right-hand side for y', called as f(X, Y)
    jac : callable, optional
        Jacobian, called as jac(x, y) and returning a (2, 2) array.
        If None, it is estimated numerically.
    label : str
        Description used as the default plot title.
    sym : tuple, optional
        (F, G, x, y) sympy objects, set by `from_strings`.
    """

    f: Callable
    g: Callable
    jac: Optional[Callable] = None
    label: str = ""
    sym: Optional[tuple] = None  # (F, G, x, y) sympy objects, if available

    def __post_init__(self):
        # Broadcast so f and g always return an array shaped like their input
        def broadcast(fn):
            return lambda X, Y: fn(X, Y) + 0 * np.asarray(X, dtype=float)

        self.f = broadcast(self.f)
        self.g = broadcast(self.g)

    @classmethod
    def from_strings(cls, f_str, g_str, params=None):
        """Build a System from string expressions in x and y.

        Parameters
        ----------
        f_str : str
            Expression for x'
        g_str : str
            Expression for y'
        params : dict, optional
            Extra names allowed in the expressions, mapped to numbers or
            sympy objects, e.g. {"mu": 0.5}.

        Returns
        -------
        System
        """

        x, y = sp.symbols("x y")
        loc = {"x": x, "y": y, **(params or {})}
        F = sp.sympify(f_str, locals=loc)
        G = sp.sympify(g_str, locals=loc)
        J = sp.Matrix([F, G]).jacobian([x, y])

        f = sp.lambdify((x, y), F, "numpy")
        g = sp.lambdify((x, y), G, "numpy")
        jfun = sp.lambdify((x, y), J, "numpy")

        return cls(
            f,
            g,
            lambda X, Y: np.array(jfun(X, Y), dtype=float),
            label=f"x' = {F},   y' = {G}", sym=(F, G, x, y)
        )

    def __call__(self, t, s):
        """Vector field in the signature expected by `solve_ivp`.

        Parameters
        ----------
        t : float
            Time (unused; the system is autonomous).
        s : array_like, shape (2,)
            State (x, y).

        Returns
        -------
        list of float
            [f(x, y), g(x, y)]
        """

        return [self.f(s[0], s[1]), self.g(s[0], s[1])]

    def jacobian(self, x, y):
        """Jacobian of the vector field at (x, y)

        Parameters
        ----------
        x : float
            x-coordinate of the point at which to evaluate.
        y : float
            y-coordinate of the point at which to evaluate.

        Returns
        -------
        ndarray, shape (2, 2)
        """

        if self.jac is not None:
            return np.asarray(self.jac(x, y), dtype=float)
        
        return nd.Jacobian(lambda p: np.array([self.f(*p), self.g(*p)]))([x, y])


def grid_eval(fun, xlim, ylim, n):
    """Evaluate fun on an n-by-n grid, masking poles and infinities

    Parameters
    ----------
    fun : callable
        Called as fun(X, Y) on 2D arrays.
    xlim : tuple of float
        (min, max) of the x range.
    ylim : tuple of float
        (min, max) of the y range.
    n : int
        Number of grid points per axis.

    Returns
    -------
    X : ndarray, shape (n, n)
        Meshgrid x-coordinates.
    Y : ndarray, shape (n, n)
        Meshgrid y-coordinates.
    Z : ndarray, shape (n, n)
        Masked values of fun.
    """

    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    with np.errstate(all="ignore"):
        Z = np.asarray(fun(X, Y), dtype=float)
    
    # Mask poles/infinities
    finite = np.isfinite(Z)
    if finite.any():
        big = 1e3 * np.nanmedian(np.abs(Z[finite])) + 1e-12
        Z = np.where(finite & (np.abs(Z) < big), Z, np.nan)

    return X, Y, Z

def nullcline_paths(fun, xlim, ylim, n=600):
    """Trace the zero level set of fun(x, y) as polylines.

    Parameters
    ----------
    fun : callable
        Called as fun(X, Y) on 2D arrays.
    xlim : tuple of float
        (min, max) of the x range.
    ylim : tuple of float
        (min, max) of the y range.
    n : int, optional
        Grid points per axis used to find the contour.

    Returns
    -------
    list of ndarray, each of shape (k, 2)
        Vertices of each curve where fun(x, y) = 0.
    """

    X, Y, Z = grid_eval(fun, xlim, ylim, n)
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(Z), line_type="Separate")
    
    return [p for p in gen.lines(0.0) if len(p) > 1]

def find_fixed_points(sys, xlim, ylim, n_seeds=15, tol=1e-9, merge_tol=1e-5):
    """Find the fixed points of a system inside a window

    Parameters
    ----------
    sys : System
        The system to analyze.
    xlim : tuple of float
        (min, max) of the search x range.
    ylim : tuple of float
        (min, max) of the search y range.
    n_seeds : int, optional
        Grid seeds per axis.
    tol : float, optional
        Largest allowed residual norm |(f, g)| for an accepted root.
    merge_tol : float, optional
        Roots closer than this are treated as the same point.

    Returns
    -------
    list of ndarray, each of shape (2,)
        Fixed points (x, y).
    """

    F = lambda p: np.asarray(sys(0, p), dtype=float)
    J = lambda p: sys.jacobian(*p)

    seeds = []
    # Place seeds along f-nullcline where g changes signs, cause there are fixed points there
    for path in nullcline_paths(sys.f, xlim, ylim):
        with np.errstate(all="ignore"):
            gv = sys.g(path[:, 0], path[:, 1])
        idx = np.where(np.sign(gv[:-1]) * np.sign(gv[1:]) <= 0)[0]
        seeds.extend(path[i] for i in idx)

    # Place seemds on a grid as Newton starting points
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
    """Classify a fixed point of a 2D system from its Jacobian

    Parameters
    ----------
    J : array_like, shape (2, 2)
        Jacobian matrix of the system evaluated at the fixed point.
    tol : float, optional
        Relative tolerance for treating det, tr and disc as zero

    Returns
    -------
    kind : str
        Fixed point classification: "stable", "unstable", "saddle", "center" or "other".
    label : str
        Human-readable description
    """

    tr = np.trace(J)
    det = np.linalg.det(J)
    print('Jacobian:\n', J)
    print('trace:', tr)
    print('determinate', det)
    disc = tr**2 - 4 * det
    scale = max(1.0, np.abs(J).max())

    if abs(det) < tol * scale**2:
        return "other", "degenerate (det J = 0)"
    if det < 0:
        return "saddle", "saddle"
    if abs(tr) < tol * scale:
        return "center", "center (linear); nonlinear test needed"
    kind = "stable" if tr < 0 else "unstable"
    if abs(disc) < tol * scale**2:
        return kind, f"{kind} degenerate/star node"
    if disc < 0:
        return kind, f"{kind} spiral"

    return kind, f"{kind} node"

def _sample_near(p, xlim, ylim, n=60, frac=0.1, seed=0):
    """Sample random points in a box around p.

    Parameters
    ----------
    p : array_like, shape (2,)
        Center of the box.
    xlim : tuple of float
        Plot x range; the box half-width are `frac` times its size.
    ylim : tuple of float
        Plot y range; the box half-width are `frac` times its size.
    n : int, optional
        Number of points.
    frac : float, optional
        Box half-width as a fraction of the window size.
    seed : int, optional
        Seed for the random generator, so results are reproducible.

    Returns
    -------
    X : ndarray, shape (n,)
        x-coordinates of the sampled points.
    Y : ndarray, shape (n,)
        y-coordinates of the sampled points.
    """

    rng = np.random.default_rng(seed)
    rx = frac * (xlim[1] - xlim[0])
    ry = frac * (ylim[1] - ylim[0])

    return (p[0] + rng.uniform(-rx, rx, n), p[1] + rng.uniform(-ry, ry, n))

def is_conservative(sys, p, xlim, ylim):
    """Test whether the system is conservative (zero divergence) near p

    Parameters
    ----------
    sys : System
        The system to test.
    p : array_like, shape (2,)
        Point around which to sample (numerical check only).
    xlim : tuple of float
        Plot x range, used to size the sampling box.
    ylim : tuple of float
        Plot y range, used to size the sampling box.

    Returns
    -------
    passed : bool
        True if the divergence vanishes.
    H : sympy expression or None
        Hamiltonian, if the system is symbolic and one was found.
    """

    if sys.sym is not None:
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
    jacs = [sys.jacobian(a, b) for a, b in zip(X, Y)]
    div = [np.trace(J) for J in jacs]
    scale = max(1.0, max(np.abs(J).max() for J in jacs))

    return bool(np.max(np.abs(div)) < 1e-6 * scale), None


def reversibility(sys, p, xlim, ylim, tol=1e-8):
    """Check reversing symmetries through the fixed point p = (x0, y0).

    Parameters
    ----------
    sys : System
        The system to test.
    p : array_like, shape (2,)
        Fixed point (x0, y0) through which the symmetry lines pass.
    xlim : tuple of float
        Plot x range, used to size the sampling box.
    ylim : tuple of float
        Plot y range, used to size the sampling box.
    tol : float, optional
        Relative tolerance for the identities to count as satisfied.

    Returns
    -------
    list of str
        Description of each symmetry found, e.g. "y -> -y, t -> -t".
        Empty if there are none.
    """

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
    """Decide whether a linear center is a true nonlinear center by 
    cconfirming if the system is conservative or has a reversing symmetry through p.

    Parameters
    ----------
    sys : System
        The system to test.
    p : array_like, shape (2,)
        Fixed point whose linearization is a center.
    xlim : tuple of float
        Plot x range, used to size the sampling box.
    ylim : tuple of float
        Plot y range, used to size the sampling box.

    Returns
    -------
    confirmed : bool
        True if at least one test succeeded.
    reasons : list of str
        Which tests succeeded.
    """

    reasons = []
    cons, H = is_conservative(sys, p, xlim, ylim)
    if cons:
        reasons.append("conservative (div = 0)" + (f", H = {H}" if H is not None else ""))
    for sym in reversibility(sys, p, xlim, ylim):
        reasons.append(f"reversible under {sym}")

    return bool(reasons), reasons

def trace(sys, start, t_max, xlim, ylim, backward=False):
    """Integrate the flow from a starting point

    Parameters
    ----------
    sys : System
        The system to integrate.
    start : array_like, shape (2,)
        Initial point (x, y).
    t_max : float
        Duration of integration.
    xlim : tuple of float
        Plot x range; integration ends on leaving it.
    ylim : tuple of float
        Plot y range; integration ends on leaving it.
    backward : bool, optional
        If True, integrate backward in time.

    Returns
    -------
    ndarray, shape (2, k)
        The x and y coordinates at each of the k solver steps.
    """

    def leaves(t, s):
        return min(s[0] - xlim[0], xlim[1] - s[0], s[1] - ylim[0], ylim[1] - s[1])
    leaves.terminal = True

    sol = solve_ivp(sys, (0, -t_max if backward else t_max),
                    np.asarray(start, dtype=float), events=leaves,
                    max_step=0.05, rtol=1e-8, atol=1e-10)
    return sol.y

def _arrowhead(ax, path, color="0.35"):
    """Draw a direction arrowhead on a curve, at its midpoint by arc length.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    path : ndarray, shape (2, k)
        Curve coordinates, in time order.
    color : str, optional
        Arrowhead color.
    """

    seg = np.hypot(np.diff(path[0]), np.diff(path[1]))
    if len(seg) < 2 or seg.sum() == 0:
        return
    i = min(int(np.searchsorted(np.cumsum(seg), seg.sum() / 2)), len(seg) - 1)
    # Tiny shaft along the local tangent, so the head sits on the curve.
    ax.annotate("", xy=path[:, i + 1], xytext=path[:, i], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.55", color=color, lw=0,
                                mutation_scale=13, shrinkA=0, shrinkB=0))

STYLE = {
    "stable":   dict(color="#1f77b4", marker="o", fill=True),
    "unstable": dict(color="#d62728", marker="o", fill=False),
    "saddle":   dict(color="#7f3fbf", marker="X", fill=True),
    "center":   dict(color="#1a9e77", marker="o", fill=False),
    "other":    dict(color="#555555", marker="D", fill=False),
}


@dataclass
class FixedPoint:
    """A classified fixed point.

    Attributes
    ----------
    p : ndarray, shape (2,)
        Location (x, y).
    jacobian : ndarray, shape (2, 2)
        Jacobian at p.
    eigenvalues : ndarray
        Eigenvalues of the Jacobian.
    eigenvectors : ndarray
        Eigenvectors of the Jacobian, as columns.
    kind : str
        Coarse class, one of the keys of STYLE.
    name : str
        Human-readable classification, e.g. "stable spiral".
    reasons : list of str
        Evidence supporting a confirmed center; empty otherwise.
    """

    p: np.ndarray
    jacobian: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    kind: str    # "stable" | "unstable" | "saddle" | "center" | "other"
    name: str    # human-readable classification
    reasons: list


def analyze_system(sys, xlim=(-3, 3), ylim=(-3, 3), verbose=True, plot=False, **plot_kwargs):
    """Find and classify every fixed point of a system inside a window

    Parameters
    ----------
    sys : System
        The system to analyze.
    xlim : tuple of float, optional
        (min, max) of the x range.
    ylim : tuple of float, optional
        (min, max) of the y range.
    verbose : bool, optional
        If True, print a report of the fixed points.
    plot : bool, optional
        If True, also draw the phase portrait, reusing this analysis.
    **plot_kwargs
        Passed to `phase_portrait`.

    Returns
    -------
    list of FixedPoint
        With plot=True, an `AnalysisResult` whose `ax` attribute holds the plot axes.
    """

    results = []
    for p in find_fixed_points(sys, xlim, ylim):
        J = sys.jacobian(*p)
        kind, name = classify(J)
        w, vecs = np.linalg.eig(J)
        reasons = []
        if kind == "center":
            confirmed, reasons = center_test(sys, p, xlim, ylim)
            name = "center (nonlinear, confirmed)" if confirmed \
                else "center or weak spiral (undecided)"
            kind = "center" if confirmed else "other"
        results.append(FixedPoint(p, J, w, vecs, kind, name, reasons))

    if verbose:
        if not results:
            print("No fixed points found in the window.")
        for fp in results:
            print(f"({fp.p[0]: .4f}, {fp.p[1]: .4f})  {fp.name:<36} "
                  f"eigenvalues {np.round(fp.eigenvalues, 4)}")
            for r in fp.reasons:
                print(f"{'':20}  - {r}")

    if plot:
        ax = phase_portrait(sys, xlim, ylim, analysis=results, **plot_kwargs)[0]
        results = AnalysisResult(results, ax)

    return results


class AnalysisResult(list):
    """List of FixedPoint that also carries the plot axes (when plotted).

    Parameters
    ----------
    items : iterable of FixedPoint
        The fixed points.
    ax : matplotlib.axes.Axes, optional
        Axes of the phase portrait, if one was drawn.
    """

    def __init__(self, items, ax=None):
        super().__init__(items)
        self.ax = ax


def phase_portrait(sys, xlim=(-3, 3), ylim=(-3, 3), n_traj=6, T=30.0, ax=None, title=None, verbose=True, analysis=None):
    """Plot the phase portrait of a system with direction field, nullclines, 
    fixed points, manifolds, and sample trajectories

    Parameters
    ----------
    sys : System
        The system to plot.
    xlim : tuple of float, optional
        (min, max) of the x range.
    ylim : tuple of float, optional
        (min, max) of the y range.
    n_traj : int, optional
        Number of starting points per axis for sample trajectories.
    T : float, optional
        Integration time in each direction for each trajectory.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if None.
    title : str, optional
        Plot title; defaults to the system's label.
    verbose : bool, optional
        Passed to `analyze_system` when `analysis` is not given.
    analysis : list of FixedPoint, optional
        Result of `analyze_system`, to skip re-analyzing.

    Returns
    -------
    ax : matplotlib.axes.Axes
    analysis : list of FixedPoint
    """
    
    if analysis is None:
        analysis = analyze_system(sys, xlim, ylim, verbose=verbose)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")  # leaves room for the legend

    # 1. direction field (normalized arrows)
    X, Y = np.meshgrid(np.linspace(*xlim, 25), np.linspace(*ylim, 25))
    with np.errstate(all="ignore"):
        U, V = sys.f(X, Y), sys.g(X, Y)
        N = np.hypot(U, V)
        N[N == 0] = 1
    ax.quiver(X, Y, U / N, V / N, color="0.75", angles="xy",
              scale=35, width=0.0015, zorder=1)

    # 2. nullclines
    for fun, col, lab in [(sys.f, "#2ca02c", "x-nullcline (x' = 0)"),
                          (sys.g, "#ff7f0e", "y-nullcline (y' = 0)")]:
        Xg, Yg, Z = grid_eval(fun, xlim, ylim, 600)
        ax.contour(Xg, Yg, Z, levels=[0], colors=col, linewidths=2, zorder=3)
        ax.plot([], [], color=col, lw=2, label=lab)

    # 3. sample trajectories, forward and backward from a grid of starts. Skip trajectories close to others
    xs, ys = np.linspace(*xlim, n_traj + 2)[1:-1], np.linspace(*ylim, n_traj + 2)[1:-1]
    tol = 0.35 * min(xs[1] - xs[0], ys[1] - ys[0]) if n_traj > 1 else 0.0
    drawn, tree = [], None
    for a in xs:
        for b in ys:
            if tree is not None and tree.query([a, b])[0] < tol:
                continue
            back = trace(sys, [a, b], T, xlim, ylim, backward=True)
            fwd = trace(sys, [a, b], T, xlim, ylim)
            path = np.hstack([back[:, :0:-1], fwd])  # one curve, in time order
            ax.plot(path[0], path[1], color="0.35", lw=1.3, zorder=2)
            _arrowhead(ax, path)
            if tol > 0:
                # resample by arc length so sparse solver steps leave no gaps
                s = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=1)))]
                if s[-1] > 0:
                    s_new = np.arange(0, s[-1], tol / 4)
                    path = np.vstack([np.interp(s_new, s, path[0]),
                                      np.interp(s_new, s, path[1])])
                drawn.append(path.T)
                tree = cKDTree(np.vstack(drawn))

    # 4. fixed points, classification, separatrices
    seen = set()
    for fp in analysis:
        p, kind, name, w, vecs = fp.p, fp.kind, fp.name, fp.eigenvalues, fp.eigenvectors

        if kind == "saddle":
            # separatrices: start just off the saddle along each eigenvector
            span = 1e-4 * max(xlim[1] - xlim[0], ylim[1] - ylim[0])
            for lam, v in zip(w.real, vecs.T.real):
                for s in (+1, -1):
                    # slow manifolds (small |lam|) need longer to leave the saddle
                    path = trace(sys, p + s * span * v, T + 10 / abs(lam), xlim, ylim,
                                 backward=(lam < 0))
                    ax.plot(path[0], path[1], color=STYLE["saddle"]["color"],
                            lw=1.8, ls="-" if lam > 0 else "--", zorder=4)

        st = STYLE[kind]
        ax.plot(*p, st["marker"], ms=11, mec=st["color"], mew=2,
                mfc=st["color"] if st["fill"] else "white", zorder=6,
                label=None if name in seen else name)
        seen.add(name)

    if "saddle" in seen:
        for ls, lab in (("-", "unstable manifold"), ("--", "stable manifold")):
            ax.plot([], [], color=STYLE["saddle"]["color"], lw=1.8, ls=ls, label=lab)

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(title or sys.label, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, frameon=False)

    return ax, analysis
