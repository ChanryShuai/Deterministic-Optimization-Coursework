import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

def solve_optimization_problem():
    # 1. Define the objective function for minimization
    # We want to MAXIMIZE f = x(z^2 - y^2)
    # This is equivalent to MINIMIZING -f = -x(z^2 - y^2)
    def objective(vars, x_val):
        y, z = vars
        return -1 * x_val * (z**2 - y**2)

    # 2. Define Constraints
    # Constraint 1: y + |z| <= 1  --->  1 - y - |z| >= 0
    # scipy.optimize.minimize only supports non-negative constraints, so we use 1 - y - |z| >= 0
    # This is the solver: 
    cons = ({'type': 'ineq', 'fun': lambda vars: 1 - vars[0] - np.abs(vars[1])}) 

    # Bounds: y >= 0
    # z is unbounded strictly speaking, but constrained by y + |z| <= 1 implies z in [-1, 1]
    bounds = [(0, None), (None, None)]

    # Store all valid solutions found
    candidates = []

    # 3. Iterate over the discrete variable x (0 and 1)
    for x_val in [0, 1]:
        # Run optimization from multiple random starting points to find all local/global optima
        # (This helps find symmetric solutions like z = 1 and z = -1)
        for _ in range(20): 
            # Random initial guess for y and z within reasonable range [0, 1]
            y_init = np.random.uniform(0, 1)
            z_init = np.random.uniform(-1, 1)
            
            result = minimize(
                objective, 
                x0=[y_init, z_init], 
                args=(x_val,), 
                method='SLSQP', 
                bounds=bounds, 
                constraints=cons,
                tol=1e-6
            )

            if result.success:
                # Calculate the original maximization score
                # Note: result.fun is the minimized value (negative), so flip it back
                score = -result.fun
                candidates.append((score, x_val, result.x[0], result.x[1]))

    # 4. Filter for the Global Maximum
    # Sort candidates by score descending
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    if not candidates:
        print("No solution found.")
        return

    # Get the best score
    best_score = candidates[0][0]

    # Find all solutions that match the best score (within a small tolerance)
    optimal_solutions = []
    tolerance = 1e-5
    
    seen_solutions = set()

    print(f"Global Maximum Objective Value: {best_score:.4f}")
    print("Optimal Solutions (x, y, z):")
    
    for score, x, y, z in candidates:
        if abs(score - best_score) < tolerance:
            # Round values to avoid duplicates due to floating point noise
            sol_tuple = (int(x), round(y, 4), round(z, 4))
            
            if sol_tuple not in seen_solutions:
                seen_solutions.add(sol_tuple)
                print(f"x = {sol_tuple[0]}, y = {sol_tuple[1]}, z = {sol_tuple[2]}")

    # Visualization
    # Setup grid for contours (x=1 case)
    y_vals = np.linspace(-0.5, 1.5, 400)
    z_vals = np.linspace(-1.5, 1.5, 400)
    Y, Z = np.meshgrid(y_vals, z_vals)
    # Objective function for x=1: z^2 - y^2
    Obj = Z**2 - Y**2

    plt.figure(figsize=(8, 6))

    # Plot contours
    contours = plt.contour(Y, Z, Obj, levels=15, cmap='coolwarm', alpha=0.6)
    plt.clabel(contours, inline=True, fontsize=8)

    # Plot Feasible Region (y + |z| <= 1, y >= 0)
    # Vertices: (0, -1), (1, 0), (0, 1)
    t1 = plt.Polygon([(0, -1), (1, 0), (0, 1)], color='lightgreen', alpha=0.5, label='Feasible Region')
    plt.gca().add_patch(t1)
    
    # Outline of region
    plt.plot([0, 1, 0, 0], [-1, 0, 1, -1], 'k-', lw=2)

    # Mark Optimal Solutions
    first_label = True
    for sol in seen_solutions:
        sx, sy, sz = sol
        if sx == 1:
            label = 'Optimal Solution' if first_label else None
            plt.plot(sy, sz, 'r*', markersize=15, label=label, zorder=5)
            first_label = False

    plt.xlim(-0.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.xlabel('y')
    plt.ylabel('z')
    plt.title('Feasible Region and Objective Contours (x=1)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_file = 'Q3_plot.png'
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    solve_optimization_problem()