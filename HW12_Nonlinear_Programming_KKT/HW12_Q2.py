import cvxpy as cp
import numpy as np

# Generate 20 towers [0x20][20x0]
rng = np.random.default_rng(seed=42)
# size=(rows, columns)
towers = rng.uniform(0, 20, size=(20, 2))
# print(towers)

# set up optimization problem

# Decision variables
s = cp.Variable(2)
u = cp.Variable(20)

# Objective Function
objective = cp.Minimize(cp.sum(u))

# Second Order Cone Constraints
constraints = []
for i in range(towers.shape[0]):
    # Construct the vector inside the norm: [2(a - xi), 2(b - yi), ui - 1]
    # points[i, 0] is xi, points[i, 1] is yi
    vector = cp.vstack([
        2 * (s[0] - towers[i, 0]),
        2 * (s[1] - towers[i, 1]),
        u[i] - 1
    ])
    # SOC constraint: ||vector||_2 <= ui + 1
    constraints.append(cp.SOC(u[i] + 1, vector))
# Solve the problem
problem = cp.Problem(objective, constraints)
problem.solve()

print("Optimal value:", problem.value)
print(f"Optimal relay station location (a*, b*): ({s.value[0]:.4f}, {s.value[1]:.4f})")
