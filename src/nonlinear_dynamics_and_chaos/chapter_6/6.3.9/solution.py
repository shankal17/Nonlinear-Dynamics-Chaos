import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-3, 3)
    Y_RANGE = (-3, 3)

    # Define problem
    sys = System.from_strings("y^3-4*x", "y^3-y-3*x")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=20.0,
        title="Problem 6.3.9"
    )

    plt.show()
