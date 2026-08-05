import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ============================================================
# Problem 2.1: Minimize f(x1, x2) over the box [-5, 5]^2 = [(-5, 5), (-5, 5)]
# f(x1, x2) = (1 - x2 + x1*x2)^2
#            + (2 - x2 + x1*x2^2)^2
#            + (3 - x2 + x1*x2^3)^2
# Starting point: (0, 0)
# ============================================================

# --- Define the objective function ---
def f(x1, x2):
    t1 = (1 - x2 + x1 * x2) ** 2
    t2 = (2 - x2 + x1 * x2**2) ** 2
    t3 = (3 - x2 + x1 * x2**3) ** 2
    return t1 + t2 + t3

# Wrapper for scipy (since scipy takes a single vector input)
def f_vec(x):
    return f(x[0], x[1])

# --- Gradient of f (analytical) ---
# using this for L-BFGS-B; NOT Nelder-Mead
def grad_f(x):
    x1, x2 = x[0], x[1]

    # Partial derivatives of each term
    # term1 = (1 - x2 + x1*x2)^2
    dt1_dx1 = 2 * (1 - x2 + x1 * x2) * x2
    dt1_dx2 = 2 * (1 - x2 + x1 * x2) * (-1 + x1)

    # term2 = (2 - x2 + x1*x2^2)^2
    dt2_dx1 = 2 * (2 - x2 + x1 * x2**2) * x2**2
    dt2_dx2 = 2 * (2 - x2 + x1 * x2**2) * (-1 + 2 * x1 * x2)

    # term3 = (3 - x2 + x1*x2^3)^2
    dt3_dx1 = 2 * (3 - x2 + x1 * x2**3) * x2**3
    dt3_dx2 = 2 * (3 - x2 + x1 * x2**3) * (-1 + 3 * x1 * x2**2)

    df_dx1 = dt1_dx1 + dt2_dx1 + dt3_dx1
    df_dx2 = dt1_dx2 + dt2_dx2 + dt3_dx2
    return np.array([df_dx1, df_dx2])

# --- Optimization ---
x0 = np.array([0.0, 0.0]) # initial point
bounds = [(-5, 5), (-5, 5)] # bounded interval

# ---- Method 1: Nelder-Mead (derivative-free) ----
result_nm = minimize(f_vec, x0, method='Nelder-Mead', bounds=bounds,
                     options={'maxiter': 1000, 'xatol': 1e-8, 'fatol': 1e-8})

print("\n" + "=" * 60)
print("METHOD 1: Nelder-Mead (Derivative-Free)")
print("=" * 60) 
print(f"Optimal solution:  x* = ({result_nm.x[0]:.6f}, {result_nm.x[1]:.6f})")
print(f"Optimal value:     f(x*) = {result_nm.fun:.6f}")
print(f"Converged:         {result_nm.success}") 
print(f"Iterations:        {result_nm.nit}")
print(f"Function evals:    {result_nm.nfev}")
print("=" * 60)


# ---- Method 2: L-BFGS-B (gradient-based, counter method) ----
result_lbfgsb = minimize(f_vec, x0, jac=grad_f, method='L-BFGS-B', bounds=bounds,
                         options={'maxiter': 1000})

print("\n" + "=" * 60)
print("METHOD 2: L-BFGS-B (Gradient-Based)")
print("=" * 60) 
print(f"Optimal solution:  x* = ({result_lbfgsb.x[0]:.6f}, {result_lbfgsb.x[1]:.6f})")
print(f"Optimal value:     f(x*) = {result_lbfgsb.fun:.6f}")
print(f"Converged:         {result_lbfgsb.success}") 
print(f"Iterations:        {result_lbfgsb.nit}")
print(f"Function evals:    {result_lbfgsb.nfev}")
print("=" * 60)


# ---- Comparison ----
print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)
print(f"{'':20s} {'L-BFGS-B':>15s} {'Nelder-Mead':>15s}")
print(f"{'-'*50}")
print(f"{'x1*':20s} {result_lbfgsb.x[0]:>15.6f} {result_nm.x[0]:>15.6f}")
print(f"{'x2*':20s} {result_lbfgsb.x[1]:>15.6f} {result_nm.x[1]:>15.6f}")
print(f"{'f(x*)':20s} {result_lbfgsb.fun:>15.6f} {result_nm.fun:>15.6f}")
print(f"{'Iterations':20s} {result_lbfgsb.nit:>15d} {result_nm.nit:>15d}")
print(f"{'Function evals':20s} {result_lbfgsb.nfev:>15d} {result_nm.nfev:>15d}") 

# Use the Nelder-Mead result as the primary result for plotting
result = result_nm

# --- Create meshgrid for plotting ---
N = 300
x1_vals = np.linspace(-5, 5, N)
x2_vals = np.linspace(-5, 5, N)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = f(X1, X2)
 
# ============================================================
# Plot 1: 2D Contour Plot
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 8))

# Define f(x_1, x_2) range
min_val = np.floor(Z.min())
max_val = np.ceil(np.percentile(Z, 95))
levels = np.unique(np.concatenate([
    np.geomspace(min_val, 100, 20).round(1),  # Dense near the bottom
    np.geomspace(100, max_val, 10).round(0)   # Sparser near the top
])) 
# Ensure unique and sorted
levels = np.unique(levels)

# Plot contour lines 
contour_lines = ax1.contour(X1, X2, Z, levels=levels, colors='black', linewidths=0.8)
ax1.clabel(contour_lines, inline=True, fontsize=8, fmt='%.1f')

# Mark the starting point and both optimal solutions
ax1.plot(x0[0], x0[1], 'go', markersize=8, markerfacecolor='green', markeredgewidth=1.5, label=f'Start: ({x0[0]}, {x0[1]})')
ax1.plot(result_nm.x[0], result_nm.x[1], 'rs', markersize=8, label=f'Nelder-Mead')
ax1.plot(result_lbfgsb.x[0], result_lbfgsb.x[1], 'b*', markersize=8, label=f'L-BFGS-B')

ax1.set_xlabel('$x_1$', fontsize=14)
ax1.set_ylabel('$x_2$', fontsize=14)
ax1.set_title('2D Contour Plot of $f(x_1, x_2)$', fontsize=16)
ax1.legend(loc='upper left', fontsize=11)
ax1.set_xlim(-5, 5)
ax1.set_ylim(-5, 5)
ax1.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('/Users/chanryshuai/Documents/GATech/ISYE6669_DeterministicOptimization/HW4/HW4_2.1_2D.png',
            dpi=150, bbox_inches='tight') 

# ============================================================
# Plot 2: 3D Surface Plot
# ============================================================
fig2 = plt.figure(figsize=(12, 9))
ax2 = fig2.add_subplot(111, projection='3d') # 111: 1 row, 1 column, 1st subplot

# Use clipped Z for visualization
surf = ax2.plot_surface(X1, X2, Z, cmap='viridis', alpha=0.85,
                        edgecolor='none', antialiased=True, rstride=3, cstride=3)

# Mark both methods with HIGH VISIBILITY markers
# Increased size (s=400/300), bright contrasting colors, and thick edges
ax2.scatter(result_nm.x[0], result_nm.x[1], result_nm.fun, color='magenta', s=300,
            marker='s', zorder=20,
            label=f'Nelder-Mead: ({result_nm.x[0]:.4f}, {result_nm.x[1]:.4f})')

ax2.scatter(result_lbfgsb.x[0], result_lbfgsb.x[1], result_lbfgsb.fun, color='lime', s=400,
            marker='*', zorder=21,
            label=f'L-BFGS-B: ({result_lbfgsb.x[0]:.4f}, {result_lbfgsb.x[1]:.4f})')


ax2.set_xlabel('$x_1$', fontsize=13, labelpad=10)
ax2.set_ylabel('$x_2$', fontsize=13, labelpad=10)
ax2.set_zlabel('$f(x_1, x_2)$', fontsize=13, labelpad=10)
ax2.set_title('3D Plot of $f(x_1, x_2)$', fontsize=16, pad=20)
ax2.legend(loc='upper left', fontsize=11)
ax2.view_init(elev=30, azim=225)

plt.colorbar(surf, ax=ax2, shrink=0.6, pad=0.1)

plt.tight_layout()
plt.savefig('/Users/chanryshuai/Documents/GATech/ISYE6669_DeterministicOptimization/HW4/HW4_2.1_3D.png',
            dpi=150, bbox_inches='tight') 

plt.show() # Commented out to prevent blocking in non-interactive environments
