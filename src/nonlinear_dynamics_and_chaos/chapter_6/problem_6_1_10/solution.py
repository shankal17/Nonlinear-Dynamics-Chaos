import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

X_RANGE = (-2, 2)
Y_RANGE = (-2, 2)
N_TRAJ = 6
T = 30.0
TITLE = r"Phase portrait of $\dot{x} = y + y^2,\ \dot{y} = -0.5x + 0.2y - xy + 0.8y^2$"

# Define problem
SYSTEM = System.from_strings("y+y^2", "-0.5*x+0.2*y-x*y+0.8*y^2")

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
