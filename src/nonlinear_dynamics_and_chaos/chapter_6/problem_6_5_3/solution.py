import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import System, analyze_system

X_RANGE = (-3, 3)
Y_RANGE = (-3, 3)
N_TRAJ = 6
T = 10

# Define problem: one system for each sign of a, as (name, system, title)
CASES = [
    (
        "a_negative",
        System.from_strings("y", "-1-E^x"),
        r"Phase portrait of $\dot{x} = y,\ \dot{y} = -1 - e^{x}$ ($a < 0$)",
    ),
    (
        "a_zero",
        System.from_strings("y", "-E^x"),
        r"Phase portrait of $\dot{x} = y,\ \dot{y} = -e^{x}$ ($a = 0$)",
    ),
    (
        "a_positive",
        System.from_strings("y", "1-E^x"),
        r"Phase portrait of $\dot{x} = y,\ \dot{y} = 1 - e^{x}$ ($a > 0$)",
    ),
]

if __name__ == '__main__':
    for _, system, title in CASES:
        analyze_system(
            system,
            xlim=X_RANGE,
            ylim=Y_RANGE,
            plot=True,
            n_traj=N_TRAJ,
            T=T,
            title=title
        )

    plt.show()
