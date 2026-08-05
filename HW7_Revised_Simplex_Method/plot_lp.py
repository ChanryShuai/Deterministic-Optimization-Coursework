import numpy as np
import matplotlib.pyplot as plt

# Define the lines
x1 = np.linspace(0, 4, 400)

c

y1 = x1 - 1
y2 = 2 * x1 + 1
y3 = 5 - 2 * x1

# Plotting the lines
plt.figure(figsize=(8, 6))

plt.plot(x1, y1, label=r'$x_1 - x_2 \leq 1$', color='b')
plt.plot(x1, y2, label=r'$2x_1 - x_2 \geq -1$', color='g')
plt.plot(x1, y3, label=r'$2x_1 + x_2 \leq 5$', color='r')

# Feasible region
y4 = np.maximum(0, y1) # y >= max(0, x1 - 1)
y5 = np.minimum(y2, y3) # y <= min(2*x1 + 1, 5 - 2*x1)

plt.fill_between(x1, y4, y5, where=(y5 >= y4), color='gray', alpha=0.3, label='Feasible Region')

plt.xlim((0, 3.5))
plt.ylim((0, 6))

# Highlight vertices
vertices = [(0,0), (1,0), (2,1), (1,3), (0,1)]
x_coords = [v[0] for v in vertices]
y_coords = [v[1] for v in vertices]
plt.scatter(x_coords, y_coords, color='black', zorder=5)
for v in vertices:
    plt.annotate(f'({v[0]}, {v[1]})', (v[0], v[1]), textcoords="offset points", xytext=(5,5), ha='left')

plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.title('Feasible Region and LP Constraints')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()

# Save the plot
plt.savefig('feasible_region.png', dpi=300)
print("Plot saved to feasible_region.png")
