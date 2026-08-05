import numpy as np
import matplotlib.pyplot as plt

# 1. Setup the grid for the background contours
x = np.linspace(-1, 5, 400)
y = np.linspace(-1, 5, 400)
X, Y = np.meshgrid(x, y)
Z = X**2 + (Y - 1)**2  # The objective function: distance squared from (0,1)

# 2. Initialize the plot
plt.figure(figsize=(8, 8))

# 3. Plot the Feasible Region (The Triangle)
# We found vertices at (0,0), (0,3), and (2,2)
vertices_x = [0, 2, 0]
vertices_y = [0, 2, 3]
plt.fill(vertices_x, vertices_y, color='lightgreen', alpha=0.5, label='Feasible Region')

# 4. Draw the dashed contours of the objective function
# We highlight the values at the vertices: 1, 4, and 5
# Plus a few others for context
levels = [1, 2, 3, 4, 5, 7, 10]
contours = plt.contour(X, Y, Z, levels=levels, colors='grey', linestyles='dashed')
plt.clabel(contours, inline=True, fontsize=10, fmt='%1.0f')

# 5. Plot the constraints lines (Optional, for clarity)
# x + 2y = 6  =>  y = 3 - 0.5x
y_line1 = 3 - 0.5 * x
plt.plot(x, y_line1, 'k-', linewidth=1, label=r'$x + 2y = 6$')

# y = x
plt.plot(x, x, 'k-', linewidth=1, label=r'$y = x$')

# x = 0, y = 0
plt.axvline(0, color='k', linewidth=1, label=r'$x = 0$')
plt.axhline(0, color='k', linewidth=1, label=r'$y = 0$')

# 6. Mark the Vertices and Optimal Solution
plt.plot(0, 1, 'x', color='blue')  # Center
plt.plot(0, 0, 'ro')  # Origin
plt.plot(0, 3, 'ro')  # y-intercept
plt.plot(2, 2, 'r*', markersize=15, label='Optimal Solution (2, 2), Z=5') # Optimal

# 7. Formatting
plt.xlim(-0.5, 4)
plt.ylim(-0.5, 4)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Maximization of $x^2 + (y-1)^2$ over Feasible Region')
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.6)
plt.gca().set_aspect('equal', adjustable='box') # CRITICAL: Makes circles look like circles

# Remove the outside square box edges
for spine in plt.gca().spines.values():
    spine.set_visible(False)

plt.savefig('Q1_plot.png') 