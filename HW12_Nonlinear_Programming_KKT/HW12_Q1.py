import numpy as np
import matplotlib.pyplot as plt

# ================= part a =================
x = np.array([1, 2, 3])
y = np.array([3, 2, 1])
diff = x - y  # [-2, 0, 2]

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

# Plot the R³₊ orthant boundary planes (semi-transparent)
# x=0 plane (y-z plane)
grid = np.linspace(0, 3, 10)
Y_plane, Z_plane = np.meshgrid(grid, grid)
X_plane = np.zeros_like(Y_plane)
ax.plot_surface(X_plane, Y_plane, Z_plane, alpha=0.15, color='blue')

# y=0 plane (x-z plane)
X_plane2, Z_plane2 = np.meshgrid(grid, grid)
Y_plane2 = np.zeros_like(X_plane2)
ax.plot_surface(X_plane2, Y_plane2, Z_plane2, alpha=0.15, color='green')

# z=0 plane (x-y plane)
X_plane3, Y_plane3 = np.meshgrid(grid, grid)
Z_plane3 = np.zeros_like(X_plane3)
ax.plot_surface(X_plane3, Y_plane3, Z_plane3, alpha=0.15, color='orange')

# Plot origin
ax.scatter([0], [0], [0], color='black', s=80, zorder=5, label='Origin')

# Plot x - y point
ax.scatter([diff[0]], [diff[1]], [diff[2]], color='red', s=150, zorder=5,
           edgecolors='darkred', linewidths=2, label=f'x - y = ({diff[0]}, {diff[1]}, {diff[2]})')

# Annotate
ax.text(diff[0]-0.3, diff[1], diff[2]+0.3,
        f'x - y = ({diff[0]}, {diff[1]}, {diff[2]})',
        fontsize=10, color='red', fontweight='bold')

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_zlabel('$x_3$')
ax.set_title(r'$x - y$ and $\mathbb{R}^3_+$ (Nonnegative Orthant)', fontsize=13)
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('Q1a_plot.png', dpi=150, bbox_inches='tight') 

# ================= part b =================
# Cone K = {(x1,x2,x3) : x1+x2+x3 >= 0, x2 >= 0, x3 >= 0}
# x - y = (-2, 0, 2). Check: -2+0+2=0>=0, 0>=0, 2>=0 => IN K

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

diff_b = np.array([-2, 0, 2])  # same x - y

fig2 = plt.figure(figsize=(9, 7))
ax2 = fig2.add_subplot(111, projection='3d')

S = 5  # size of boundary planes

# Boundary plane 1: x1 + x2 + x3 = 0  (x3 = -x1 - x2)
# Show region where x2 >= 0 and x3 >= 0
# Vertices: origin, (-S, 0, S), (-2S, S, S), (-S, S, 0)
verts1 = [[0,0,0], [-S,0,S], [-2*S,S,S], [-S,S,0]]
poly1 = Poly3DCollection([verts1], alpha=0.2, facecolor='blue', edgecolor='blue', linewidth=0.5)
ax2.add_collection3d(poly1)

# Boundary plane 2: x2 = 0 (show where x3>=0 and x1+x3>=0)
verts2 = [[0,0,0], [S,0,0], [S,0,S], [-S,0,S]]
poly2 = Poly3DCollection([verts2], alpha=0.15, facecolor='green', edgecolor='green', linewidth=0.5)
ax2.add_collection3d(poly2)

# Boundary plane 3: x3 = 0 (show where x2>=0 and x1+x2>=0)
verts3 = [[0,0,0], [S,0,0], [S,S,0], [-S,S,0]]
poly3 = Poly3DCollection([verts3], alpha=0.15, facecolor='orange', edgecolor='orange', linewidth=0.5)
ax2.add_collection3d(poly3)

# Plot origin
ax2.scatter([0], [0], [0], color='black', s=80, zorder=5)

# Plot x - y point
ax2.scatter([diff_b[0]], [diff_b[1]], [diff_b[2]], color='green', s=150, zorder=5,
            edgecolors='darkgreen', linewidths=2,
            label=f'x - y = ({diff_b[0]}, {diff_b[1]}, {diff_b[2]})')

# Annotate
ax2.text(diff_b[0]-0.3, diff_b[1]+0.3, diff_b[2]+0.3,
        f'x - y = ({diff_b[0]}, {diff_b[1]}, {diff_b[2]})',
        fontsize=10, color='red', fontweight='bold')


ax2.set_xlim([-S, S])
ax2.set_ylim([-1, S])
ax2.set_zlim([-1, S])
ax2.set_xlabel('$x_1$')
ax2.set_ylabel('$x_2$')
ax2.set_zlabel('$x_3$')
ax2.set_title(r'$x - y$ and $K = \{x+y+z\geq 0,\; y \geq 0,\; z \geq 0\}$', fontsize=11)
ax2.legend(loc='upper left')

plt.tight_layout()
plt.savefig('Q1b_plot.png', dpi=150, bbox_inches='tight')

# ================= part c =================
# Lorentz cone L³ = {(x1,x2,x3) : sqrt(x1² + x2²) <= x3}
# x - y = (-2, 0, 2). Check: sqrt(4+0) = 2 <= 2 => ON boundary of L³

diff_c = np.array([-2, 0, 2])

fig3 = plt.figure(figsize=(9, 7))
ax3 = fig3.add_subplot(111, projection='3d')

# Plot the Lorentz cone surface: x3 = sqrt(x1² + x2²)
theta = np.linspace(0, 2 * np.pi, 60)
z_cone = np.linspace(0, 5, 30)
Theta, Z_c = np.meshgrid(theta, z_cone)
X_c = Z_c * np.cos(Theta)
Y_c = Z_c * np.sin(Theta)
ax3.plot_surface(X_c, Y_c, Z_c, alpha=0.15, color='cyan', edgecolor='steelblue', linewidth=0.1)

# Plot origin
ax3.scatter([0], [0], [0], color='black', s=80, zorder=5)

# Plot x - y point
ax3.scatter([diff_c[0]], [diff_c[1]], [diff_c[2]], color='green', s=150, zorder=5,
            edgecolors='darkgreen', linewidths=2,
            label=f'x - y = ({diff_c[0]}, {diff_c[1]}, {diff_c[2]})')

# Annotate
ax3.text(diff_c[0]-0.5, diff_c[1]+0.3, diff_c[2]+0.3,
        f'x - y = ({diff_c[0]}, {diff_c[1]}, {diff_c[2]})',
        fontsize=10, color='red', fontweight='bold')

ax3.set_xlim([-5, 5])
ax3.set_ylim([-5, 5])
ax3.set_zlim([0, 5])
ax3.set_xlabel('$x_1$')
ax3.set_ylabel('$x_2$')
ax3.set_zlabel('$x_3$')
ax3.set_title(r'$x - y$ and $\mathbb{L}^3$ (Lorentz Cone)', fontsize=13)
ax3.legend(loc='upper left')

plt.tight_layout()
plt.savefig('Q1c_plot.png', dpi=150, bbox_inches='tight')
plt.show() 