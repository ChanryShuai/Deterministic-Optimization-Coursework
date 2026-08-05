
import numpy as np
import matplotlib.pyplot as plt

# Define the first derivative, y = f'(x)
def f_prime(x):
    return 2 * x + 1 / (1 + x**2)

# Define the second derivative (slope of the tangent), y = f''(x)
def f_double_prime(x):
    return 2 - (2 * x) / ((1 + x**2)**2)

# Set up the x values for the main curve
x_vals = np.linspace(-1, 2.5, 400)
y_vals = f_prime(x_vals)

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(x_vals, y_vals, label="y = f'(x)", color="blue", linewidth=2)
plt.axhline(0, color='black', linewidth=1.5) # The x-axis (where we want to find the zero)

# Initialize Newton's method
x_k = 2.0 # Starting point x^0
iterations = 4
colors = ['red', 'green', 'darkorange', 'purple']

for i in range(iterations):
    y_k = f_prime(x_k)
    slope = f_double_prime(x_k)
    
    # Calculate the next step using the formula we derived
    x_next = x_k - (y_k / slope)
    
    # Plot the current point on the curve
    plt.scatter(x_k, y_k, s=20, linewidth=3, zorder=10, label=f"$x^{{{i}}}$")
    
    # Plot the tangent line, extended beyond [x_k, x_next]
    # Determine the range of x for the tangent line
    x_min_tangent = min(x_k, x_next) - 0.5
    x_max_tangent = max(x_k, x_next) + 0.5
    
    tangent_x = np.linspace(x_min_tangent, x_max_tangent, 100)
    tangent_y = slope * (tangent_x - x_k) + y_k
    plt.plot(tangent_x, tangent_y, linestyle='--', color=colors[i], label=f"Tangent at $x^{{{i}}}$")
    
    # Update x_k for the next loop
    x_k = x_next

# Format and display the plot
plt.title("Newton's Method for $y = f'(x)$")
plt.xlabel("x")
plt.ylabel("f'(x)")
plt.xlim(-1, 2.5)
plt.ylim(-2, 6) # Added ylim to keep the plot focused since extended lines might go off-chart
plt.legend(fontsize='small')
plt.grid(True, alpha=0.4)
plt.show()