import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-2, 2)
    Y_RANGE = (-2, 2)

    # Define problem
    sys = System.from_strings("y", "x - x^3")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=8,
        T=5.0,
        title=r"Phase portrait of $\dot{x} = y,\ \dot{y} = x - x^3$"
    )

    plt.show()
