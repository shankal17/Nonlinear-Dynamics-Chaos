import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

X_RANGE = (-2, 2)
Y_RANGE = (-2, 2)
N_TRAJ = 6
T = 5.0
TITLE = r"Phase portrait of $\dot{x} = x(2 - x - y),\ \dot{y} = x - y$"

# Define problem
SYSTEM = System.from_strings("x*(2-x-y)", "x-y")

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
