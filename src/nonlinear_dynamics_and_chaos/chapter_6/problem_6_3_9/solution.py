import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

X_RANGE = (-3, 3)
Y_RANGE = (-3, 3)
N_TRAJ = 6
T = 20.0
TITLE = r"Phase portrait of $\dot{x} = y^3 - 4x,\ \dot{y} = y^3 - y - 3x$"

# Define problem
SYSTEM = System.from_strings("y^3-4*x", "y^3-y-3*x")

if __name__ == '__main__':
    analyze_system(
        SYSTEM,
        xlim=X_RANGE,
        ylim=Y_RANGE,
        plot=True,
        n_traj=N_TRAJ,
        T=T,
        title=TITLE
    )

    plt.show()
