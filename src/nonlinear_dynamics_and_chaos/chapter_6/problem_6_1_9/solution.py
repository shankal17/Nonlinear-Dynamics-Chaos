import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

X_RANGE = (-3, 3)
Y_RANGE = (-3, 3)
N_TRAJ = 6
T = 10.0
TITLE = r"Phase portrait of $\dot{x} = 2xy,\ \dot{y} = y^2 - x^2$"

# Define problem
SYSTEM = System.from_strings("2*x*y", "y^2-x^2")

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
