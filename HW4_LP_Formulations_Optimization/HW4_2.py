import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ============================================================
# Problem 2: Minimize f(x1, x2) over the box [-5, 5]^2
# f(x1, x2) = (x1^2 + 2*x2 - 4)^2 + (x1 + x2^2 - 8)^2
# Goal: Find local minima using heuristic Nelder-Mead; and using L-BFGS-B for comparison
# ============================================================

# --- Define the objective function ---
def f(x1, x2):
    t1 = (x1**2 + 2*x2 - 4) ** 2
    t2 = (x1 + x2**2 - 8) ** 2
    return t1 + t2

# Wrapper for scipy
def f_vec(x):
    return f(x[0], x[1])

# --- Gradient of f (analytical) ---
def grad_f(x):
    x1, x2 = x[0], x[1]
    
    # Partial 
    # d/dx1 (t1) = 2 * (x1^2 + 2*x2 - 4) * (2*x1)
    # d/dx1 (t2) = 2 * (x1 + x2^2 - 8) * (1)
    df_dx1 = 2 * (x1**2 + 2*x2 - 4) * (2*x1) + 2 * (x1 + x2**2 - 8)
    
    # Partial 
    # d/dx2 (t1) = 2 * (x1^2 + 2*x2 - 4) * (2)
    # d/dx2 (t2) = 2 * (x1 + x2^2 - 8) * (2*x2)
    df_dx2 = 2 * (x1**2 + 2*x2 - 4) * (2) + 2 * (x1 + x2**2 - 8) * (2*x2)
    
    return np.array([df_dx1, df_dx2])

# --- Optimization with Targeted Starting Points ---
# Based on visual inspection of contours
starting_points = [
    (-3.0, -3.0),  
    (0.0, 3.0),    
    (3.0, -2.0)   
]
bounds = [(-5, 5), (-5, 5)]

# Store UNIQUE minima found
unique_minima = []
tolerance = 1e-4

print("\n" + "=" * 80)
print("OPTIMIZATION RESULTS")
print("=" * 80)
print(f"{'Start Point':<20s} {'Result (x1*, x2*)':<25s} {'f(x*)':<15s}")
print("-" * 85)

for start_pt in starting_points:
    x0 = np.array(start_pt)
    
    # Use Nelder-Mead (Derivative-Free)
    res = minimize(f_vec, x0, method='Nelder-Mead', bounds=bounds,
                   options={'maxiter': 2000, 'xatol': 1e-9, 'fatol': 1e-9})
    
    # Check uniqueness
    is_new = True
    for existing in unique_minima:
        if np.linalg.norm(res.x - existing['x']) < tolerance:
            is_new = False
            break
            
    status = "Seen"
    if is_new and res.success:
        unique_minima.append({
            'x': res.x,
            'fun': res.fun,
            'start': start_pt,
            'nit': res.nit,
            'nfev': res.nfev
        })
        status = "New!"
        
    print(f"({x0[0]:5.1f}, {x0[1]:5.1f})     ({res.x[0]:7.4f}, {res.x[1]:7.4f})      {res.fun:.8f}")

# --- Comparison with L-BFGS-B (Gradient-Based) ---
print("\n" + "=" * 90)
print("COMPARISON: Nelder-Mead (NM) vs L-BFGS-B (QN)")
print("=" * 90)
print(f"{'Start Point':<15s} | {'Method':<10s} | {'Result (x1*, x2*)':<20s} | {'f(x*)':<12s} | {'Iters':<6s} | {'nfev'}")
print("-" * 95)

for m in unique_minima:
    start_pt = m['start']
    x0 = np.array(start_pt)
    
    # Nelder-Mead result
    nm_x = m['x']
    nm_f = m['fun']
    nm_nit = m['nit']
    nm_nfev = m['nfev']
    
    # Run L-BFGS-B on same point
    res_qn = minimize(f_vec, x0, jac=grad_f, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 1000})
    
    # Print both
    print(f"({x0[0]:4.1f}, {x0[1]:4.1f})   | NM         | ({nm_x[0]:6.4f}, {nm_x[1]:6.4f}) | {nm_f:.8f}   | {nm_nit:<6d} | {nm_nfev}")
    print(f"{'':15s} | L-BFGS-B   | ({res_qn.x[0]:6.4f}, {res_qn.x[1]:6.4f}) | {res_qn.fun:.8f}   | {res_qn.nit:<6d} | {res_qn.nfev}")
    print("-" * 95)

print("=" * 80)
print(f"Found {len(unique_minima)} unique local minima (via Nelder-Mead).")
for i, m in enumerate(unique_minima):
    print(f"Minimum {i+1} (from {m['start']}): x* = ({m['x'][0]:.4f}, {m['x'][1]:.4f}), f(x*) = {m['fun']:.8f}")

# --- Create meshgrid for plotting ---
N = 300
x1_vals = np.linspace(-6, 6, N)
x2_vals = np.linspace(-6, 6, N)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = f(X1, X2)

# ============================================================
# Plot 1: 2D Contour Plot
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 8))

# Use log-like scale for levels
min_val = np.floor(Z.min())
max_val = np.ceil(np.percentile(Z, 95))
# Handle min_val being very close to 0 (which it should be for global min)
viz_min = max(min_val, 1e-5) 
levels = np.unique(np.concatenate([
    np.geomspace(viz_min, 100, 20).round(2),
    np.geomspace(100, max_val, 10).round(0)
]))
levels = np.unique(levels)

# Plot contour lines
contour_lines = ax1.contour(X1, X2, Z, levels=levels, colors='black', linewidths=0.8)
ax1.clabel(contour_lines, inline=True, fontsize=8, fmt='%.1f')

# Plot UNIQUE minima found
colors = ['red', 'blue', 'green', 'magenta', 'orange']

for i, m in enumerate(unique_minima):
    color = colors[i % len(colors)]
    # Changing marker to 'X' (asterisk-like)
    ax1.plot(m['x'][0], m['x'][1], marker='X', color=color, markersize=14, 
             label=f"Min {i+1}: ({m['x'][0]:.2f}, {m['x'][1]:.2f})")

ax1.set_xlabel('$x_1$', fontsize=14)
ax1.set_ylabel('$x_2$', fontsize=14)
ax1.set_title('2D Contour Plot', fontsize=16)
ax1.legend(loc='upper right', fontsize=11, framealpha=0.9)
ax1.set_xlim(-6, 6)
ax1.set_ylim(-6, 6)
ax1.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('/Users/chanryshuai/Documents/GATech/ISYE6669_DeterministicOptimization/HW4/HW4_2.2_2D.png',
            dpi=150, bbox_inches='tight')

# ============================================================
# Plot 2: 3D Surface Plot
# ============================================================
fig2 = plt.figure(figsize=(12, 9))
ax2 = fig2.add_subplot(111, projection='3d')

surf = ax2.plot_surface(X1, X2, Z, cmap='viridis', alpha=0.85,
                        edgecolor='none', antialiased=True, rstride=3, cstride=3)

# Mark minima
for i, m in enumerate(unique_minima):
    color = colors[i % len(colors)]
    # Lift the marker slightly so it's not buried in the surface
    ax2.scatter(m['x'][0], m['x'][1], m['fun'] + 0.5, color=color, s=200,
                marker='X', zorder=20,
                label=f'Min {i+1}')

ax2.set_xlabel('$x_1$', fontsize=13, labelpad=10)
ax2.set_ylabel('$x_2$', fontsize=13, labelpad=10)
ax2.set_zlabel('$f(x_1, x_2)$', fontsize=13, labelpad=10)
ax2.set_title('3D Plot', fontsize=16, pad=20)
ax2.legend(loc='upper left', fontsize=11)
ax2.view_init(elev=30, azim=225)

plt.colorbar(surf, ax=ax2, shrink=0.6, pad=0.1)

plt.tight_layout()
plt.savefig('/Users/chanryshuai/Documents/GATech/ISYE6669_DeterministicOptimization/HW4/HW4_2.2_3D.png',
            dpi=150, bbox_inches='tight')

plt.show()
