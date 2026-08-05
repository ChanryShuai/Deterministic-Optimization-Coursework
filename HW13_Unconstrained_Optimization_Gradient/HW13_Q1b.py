import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(8, 6))

x2 = np.linspace(-2, 4, 400)

# x1 + x2 < 1
const1 = 1 - x2
# x1 - x2 >= 1
const2 = 1 + x2

# Shade x1 + x2 < 1: below the blue line
ax.fill_between(x2, -2, const1, alpha=0.2, color='blue', label=r'$x_1 + x_2 < 1$')
# Shade x1 - x2 >= 1: above the red line
ax.fill_between(x2, const2, 5, alpha=0.2, color='red', label=r'$x_1 - x_2 \geq 1$')

# Draw the boundary lines
ax.plot(x2, const1, 'b--', linewidth=2)   # dashed = strict inequality
ax.plot(x2, const2, 'r-', linewidth=2)    # solid = includes boundary

ax.set_xlabel(r'$x_2$', fontsize=13)
ax.set_ylabel(r'$x_1$', fontsize=13)
ax.legend(fontsize=12, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xlim(-2, 4)
ax.set_ylim(-2, 5)

plt.tight_layout()
plt.savefig('Q1b_plot.png', dpi=150, bbox_inches='tight')
plt.show()
