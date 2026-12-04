"""Strogatz 5.2.14: what proportion of random 2D linear systems have each type of fixed point?"""

import numpy as np
import matplotlib.pyplot as plt

# Simulation settings
SEED = 42
TARGET_HALF_WIDTH = 0.001
BATCH_SIZE = 100_000
MAX_SAMPLES = 50_000_000

# Plot settings
PLOT_POINTS = 5_000
PLOT_LIMIT = 2  # entries in [-1, 1] bound both trace and determinant by 2

SUMMARY_TEMPLATE = """\
Monte Carlo summary ({num_samples:,} random 2D linear systems)
{rule}
{rows}
{rule}
Intervals are 95% confidence intervals (± 1.96 standard errors).
"""

ROW_TEMPLATE = "{label:<18} {p:7.4f} ± {half_width:.4f}"


def sample_systems(rng, num_samples):
    """Traces and determinants of random matrices [[a, b], [c, d]] whose entries are uniform on [-1, 1]

    Params
    ------
    rng: np.random.Generator
    num_samples: int

    Returns
    -------
    traces, dets: np.ndarray
    """

    a, b, c, d = rng.uniform(-1.0, 1.0, (4, num_samples))

    return a + d, a * d - b * c


def region_masks(traces, dets):
    """Boolean mask of the systems in each fixed point category

    Params
    ------
    traces, dets: np.ndarray
        trace and determinant of each sampled matrix

    Returns
    -------
    Dict
        mask for each fixed point type
    """

    is_saddle = dets < 0
    is_stable = traces < 0
    is_spiral = traces ** 2 - 4 * dets < 0
    is_node = ~is_saddle & ~is_spiral

    return {
        "saddle_points": is_saddle,
        "unstable_nodes": is_node & ~is_stable,
        "stable_nodes": is_node & is_stable,
        "unstable_spirals": is_spiral & ~is_stable,
        "stable_spirals": is_spiral & is_stable,
    }


def classify(traces, dets):
    """Counts how many systems fall in each fixed point category

    Params
    ------
    traces, dets: np.ndarray
        trace and determinant of each sampled matrix

    Returns
    -------
    Dict
        number of systems of each fixed point type (not normalized)
    """

    masks = region_masks(traces, dets)
    
    return {name: np.count_nonzero(mask) for name, mask in masks.items()}


def half_width(p, num_samples):
    """95% confidence interval half-width"""

    return 1.96 * np.sqrt(p * (1 - p) / num_samples)


def run_adaptive(rng, target, batch_size, max_samples):
    """Samples random matrices in batches until every category's 95% confidence interval half-width is below the target

    Params
    ------
    rng: np.random.Generator
        Random number generator
    target: float
        Target CI half-width for every category
    batch_size: int
        Samples drawn between convergence checks
    max_samples: int
        Sample limit so it can't run forever

    Returns
    -------
    relative_counts: Dict
    num_samples: int
    traces, dets: np.ndarray
    """

    totals = None
    num_samples = 0
    plot_traces = plot_dets = None

    while num_samples < max_samples:
        traces, dets = sample_systems(rng, batch_size)
        batch_counts = classify(traces, dets)
        if totals is None:
            totals = batch_counts
            plot_traces, plot_dets = traces, dets
        else:
            totals = {k: totals[k] + v for k, v in batch_counts.items()}
        num_samples += batch_size

        relative_counts = {k: v / num_samples for k, v in totals.items()}
        widest = max(half_width(p, num_samples) for p in relative_counts.values())
        if widest < target:
            break
    else:
        print(f"Warning: hit max_samples={max_samples:,} before reaching "
              f"target half-width {target} (widest: {widest:.4f})")

    return relative_counts, num_samples, plot_traces, plot_dets


def format_label(name):
    """Readable version of a category name, e.g. Stable nodes"""

    return name.replace("_", " ").capitalize()


def summarize(relative_counts, num_samples):
    """Creates a string to summarize the counts

    Params
    ------
    relative_counts: Dict
        relative counts of the fixed point types
    num_samples: int
        number of samples the counts were computed from, used for the
        95% confidence intervals
    """

    rows = []
    for name, p in relative_counts.items():
        rows.append(ROW_TEMPLATE.format(
            label=format_label(name), p=p, half_width=half_width(p, num_samples)
        ))

    return SUMMARY_TEMPLATE.format(
        num_samples=num_samples,
        rule="-" * 34,
        rows="\n".join(rows),
    )


def plot_fixed_points(traces, dets):
    """Plots systems in the Delta-tau plane 

    Params
    ------
    traces, dets: np.ndarray
        trace and determinant of each system to draw

    Returns
    -------
    fig, ax
    """

    lim = PLOT_LIMIT
    xs = np.linspace(0, lim, 200)
    parabola = 2 * np.sqrt(xs)  # tau^2 = 4 * delta separates nodes from spirals

    fig, ax = plt.subplots()
    ax.scatter(dets, traces, s=4, alpha=0.4)

    # Region boundaries
    ax.plot(xs, parabola, c='k', lw=1)
    ax.plot(xs, -parabola, c='k', lw=1)
    ax.axvline(0, c='k', lw=1)
    ax.plot([0, lim], [0, 0], c='k', lw=1)  # stability boundary; not for saddles

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.grid(True, alpha=0.4)
    ax.set_xlabel(r'$\Delta$')
    ax.set_ylabel(r'$\tau$')
    ax.set_title('Fixed points of random 2D linear systems')

    # Placed where there are few points in each region
    for text, x, y in [('Saddle\nNodes', -1.4, 1.5),
                       ('Unstable\nnodes', 0.34, 1.77),
                       ('Stable\nnodes', 0.34, -1.77),
                       ('Unstable\nspirals', 1.5, 0.9),
                       ('Stable\nspirals', 1.5, -0.9)]:
        ax.text(x, y, text, ha='center', va='center', fontsize='small',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1))

    return fig, ax


def main():
    rng = np.random.default_rng(SEED)
    relative_counts, num_samples, traces, dets = run_adaptive(
        rng, TARGET_HALF_WIDTH, BATCH_SIZE, MAX_SAMPLES
    )

    print(summarize(relative_counts, num_samples))

    plot_fixed_points(traces[:PLOT_POINTS], dets[:PLOT_POINTS])
    plt.show()


if __name__ == '__main__':
    main()
