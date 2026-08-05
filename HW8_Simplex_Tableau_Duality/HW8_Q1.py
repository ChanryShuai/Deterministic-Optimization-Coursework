import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, Eq, solve
from itertools import combinations

x1, x2 = symbols('x1 x2')

# ============================================================
# Define the 5 equations (boundary lines) in their original form
# Each entry: (equation set to 0, inequality check, label, color)
#   equation: expression = 0  defines the boundary line
#   inequality: function(x1, x2) -> True if point is on the feasible side
# ============================================================
equations = [
    (x1 - x2 - 2,    lambda v1, v2: v1 - v2 <= 2 + 1e-9,    r'$x_1 - x_2 \leq 2$',  'b'),
    (-2*x1 + x2 - 2, lambda v1, v2: -2*v1 + v2 <= 2 + 1e-9, r'$-2x_1 + x_2 \leq 2$','g'),
    (2*x1 + x2 - 6,  lambda v1, v2: 2*v1 + v2 <= 6 + 1e-9,  r'$2x_1 + x_2 \leq 6$', 'r'),
    (x1,              lambda v1, v2: v1 >= -1e-9,             r'$x_1 \geq 0$',         'purple'),
    (x2,              lambda v1, v2: v2 >= -1e-9,             r'$x_2 \geq 0$',         'orange'),
]

# ============================================================
# Solve all pairs of equations to find intersection points
# ============================================================
n = len(equations)

def is_feasible(v1, v2):
    """Check if a point satisfies ALL inequality constraints."""
    return all(ineq(v1, v2) for (_, ineq, _, _) in equations)

vertices = []
for (i, j) in combinations(range(n), 2):
    eq_i = Eq(equations[i][0], 0)
    eq_j = Eq(equations[j][0], 0)
    sol = solve([eq_i, eq_j], [x1, x2])
    if sol and x1 in sol and x2 in sol:
        v1, v2 = float(sol[x1]), float(sol[x2])
        if is_feasible(v1, v2):
            vertices.append((v1, v2))

# Remove duplicate vertices
vertices = list(set(vertices))

# Sort counterclockwise for proper polygon plotting
cx = np.mean([v[0] for v in vertices])
cy = np.mean([v[1] for v in vertices])
vertices.sort(key=lambda v: np.arctan2(v[1] - cy, v[0] - cx))

print(f"Found {len(vertices)} vertices:")
for v in vertices:
    print(f"  ({v[0]:g}, {v[1]:g})")

# ============================================================
# Plot
# ============================================================
t = np.linspace(-0.5, 4, 400)
plt.figure(figsize=(8, 6))

# Plot constraint boundary lines using original equations
# x1 - x2 = 2  =>  x2 = x1 - 2
plt.plot(t, t - 2, label=r'$x_1 - x_2 \leq 2$', color='b')
# -2x1 + x2 = 2  =>  x2 = 2x1 + 2
plt.plot(t, 2*t + 2, label=r'$-2x_1 + x_2 \leq 2$', color='g')
# 2x1 + x2 = 6  =>  x2 = 6 - 2x1
plt.plot(t, 6 - 2*t, label=r'$2x_1 + x_2 \leq 6$', color='r')


# Fill feasible region using the computed vertices
if len(vertices) >= 3:
    from matplotlib.patches import Polygon
    poly = Polygon(vertices, closed=True, facecolor='gray', alpha=0.3, label='Feasible Region')
    plt.gca().add_patch(poly)

# BFS: Plot and label vertices
x_coords = [v[0] for v in vertices]
y_coords = [v[1] for v in vertices]
plt.scatter(x_coords, y_coords, color='red', zorder=5, s=50)
for v in vertices:
    plt.annotate(f'({v[0]:g}, {v[1]:g})', (v[0], v[1]),
                 textcoords="offset points", xytext=(5, 5), ha='left', fontsize=9)

# BS: Plot and label vertices
plt.scatter(0, 6, color='green', zorder=5, s=50)
plt.annotate(f'(0, 6)', (0, 6),
                 textcoords="offset points", xytext=(5, 5), ha='left', fontsize=9)
plt.scatter(3, 0, color='green', zorder=5, s=50)
plt.annotate(f'(3, 0)', (3, 0),
                 textcoords="offset points", xytext=(5, 5), ha='left', fontsize=9)

plt.xlim((0, 3.5))
plt.ylim((0, 6.5))
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.title('Feasible Region and LP Constraints')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()

# Save the plot
plt.savefig('feasible_region.png', dpi=300)
print("Plot saved to feasible_region.png")
