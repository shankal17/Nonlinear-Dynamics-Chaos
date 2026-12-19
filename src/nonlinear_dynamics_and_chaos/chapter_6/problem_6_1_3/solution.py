import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-2, 2)
    Y_RANGE = (-2, 2)

    # Define problem
    sys = System.from_strings("x*(x - y)", "y*(2*x-y)")

    analyze_system(
        sys,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=20.0,
        title=r"Phase portrait of $\dot{x} = x(x - y),\ \dot{y} = y(2x - y)$"
    )

    plt.show()
