import numpy as np
import matplotlib.pyplot as plt
from nonlinear_dynamics_and_chaos.utils import integrate

X_RANGE = (-2, 2)
Y_RANGE = (-2, 2)
NUM_POINTS = 21
SEEDS_PER_AXIS = 8
T_MAX = 5
DT = 0.01

if __name__ == '__main__':

    # Define problem
    x_dot = lambda x, y: x - y
    y_dot = lambda x, y: 1 - np.e ** x

    x = np.linspace(X_RANGE[0], X_RANGE[1], NUM_POINTS)
    y = np.linspace(Y_RANGE[0], Y_RANGE[1], NUM_POINTS)
    X, Y = np.meshgrid(x, y)
    U = x_dot(X, Y)
    V = y_dot(X, Y)
    mag = np.sqrt(U ** 2 + V **2)
    mag = np.where(mag == 0, 1, mag) 
    U_normalized = U / mag
    V_normalized = V / mag

    # nuclines
    x_dot_zero = x
    y_dot_zero = np.zeros_like(y)

    fig = plt.figure()
    ax = fig.add_subplot()
    ax.quiver(X, Y, U_normalized, V_normalized, pivot='middle', width=0.0015)

    ax.plot(x, x_dot_zero, label = 'x_dot = 0 Nulcline')
    ax.plot(y_dot_zero, y, label = 'y_dot = 0 Nulcline')

    # trajectories seeded on a grid, integrated forward and backward in time
    seeds = np.linspace(-1.8, 1.8, SEEDS_PER_AXIS)
    reverse_x = lambda x, y: -x_dot(x, y)
    reverse_y = lambda x, y: -y_dot(x, y)
    for x0 in seeds:
        for y0 in seeds:
            for f, g in ((x_dot, y_dot), (reverse_x, reverse_y)):
                xs, ys = integrate(f, g, x0, y0, x_range=X_RANGE, y_range=Y_RANGE)
                ax.plot(xs, ys, color='tab:blue', lw=0.8, alpha=0.6)

    ax.set_xlim(*X_RANGE)
    ax.set_ylim(*Y_RANGE)
    ax.legend()
    plt.show()
