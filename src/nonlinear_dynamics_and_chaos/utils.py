import numpy as np
DT = 0.01
T_MAX = 10

def integrate(f, g, x0, y0, t_max=T_MAX, dt=DT, x_range=(-2, 2), y_range=(-2, 2)):
    """Fixed-step RK4 integration of x' = f(x, y), y' = g(x, y).

    Stops early if the trajectory leaves the plot window or becomes non-finite.
    """

    xs, ys = [x0], [y0]
    x, y = x0, y0
    for _ in range(int(t_max / dt)):
        k1x, k1y = f(x, y), g(x, y)
        k2x, k2y = f(x + dt / 2 * k1x, y + dt / 2 * k1y), g(x + dt / 2 * k1x, y + dt / 2 * k1y)
        k3x, k3y = f(x + dt / 2 * k2x, y + dt / 2 * k2y), g(x + dt / 2 * k2x, y + dt / 2 * k2y)
        k4x, k4y = f(x + dt * k3x, y + dt * k3y), g(x + dt * k3x, y + dt * k3y)
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        if not (np.isfinite(x) and np.isfinite(y)):
            break
        if not (x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]):
            break
        xs.append(x)
        ys.append(y)
    
    return np.array(xs), np.array(ys)

def find_fixed_points():
    pass

def classify_fixed_points_linearly():
    pass

def plot_vector_field():
    pass

def plot_sample_trajectories():
    pass
