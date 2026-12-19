import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-3, 3)
    Y_RANGE = (-3, 3)

    # Define problem
    sys = System.from_strings("2*x*y", "y^2-x^2")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=10.0,
        title=r"Phase portrait of $\dot{x} = 2xy,\ \dot{y} = y^2 - x^2$"
    )

    plt.show()
