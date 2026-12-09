import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-2, 2)
    Y_RANGE = (-2, 2)

    # Define problem
    sys = System.from_strings("x - y", "1 - exp(x)")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=5.0,
        title="Problem 6.1.1"
    )

    plt.show()
