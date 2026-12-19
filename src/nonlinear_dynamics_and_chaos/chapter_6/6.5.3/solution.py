import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

if __name__ == '__main__':
    X_RANGE = (-3, 3)
    Y_RANGE = (-3, 3)
    T = 10

    # Define problem
    sys_a_negative = System.from_strings("y", "-1-E^x")

    analyze_system(
        sys_a_negative,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=T,
        title="Problem 6.5.3 a<0"
    )

    sys_a_zero = System.from_strings("y", "-E^x")

    analyze_system(
        sys_a_zero,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=T,
        title="Problem 6.5.3 a=0"
    )

    sys_a_positive = System.from_strings("y", "1-E^x")

    analyze_system(
        sys_a_positive,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=6,
        T=T,
        title="Problem 6.5.3 a>0"
    )

    plt.show()
