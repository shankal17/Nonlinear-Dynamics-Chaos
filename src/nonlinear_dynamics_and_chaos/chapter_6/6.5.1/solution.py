import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-3, 3)
    Y_RANGE = (-3, 3)

    # Define problem
    sys = System.from_strings("y", "x^3-x")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=10,
        T=5.0,
        title="Problem 6.5.1"
    )

    plt.show()
