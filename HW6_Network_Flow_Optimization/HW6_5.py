import cvxpy as cp
import numpy as np

# 1. Define the decision variables
# We use a vector of size 3 for [x_HOT, x_RES, x_MAR]
x = cp.Variable(3)

# 2. Define the objective function
# Maximize Profit: 0.5525(x_HOT) + 0.85(x_RES) + 0.735(x_MAR)
profit_margins = np.array([0.5525, 0.85, 0.735])
objective = cp.Maximize(profit_margins @ x)

# 3. Define the constraints
constraints = [
    # Plant Processing Capacity
    cp.sum(x) <= 100000,
    
    # Minimum Production Requirements
    x[0] >= 10000,  # Hotel Minimum
    x[1] >= 25000,  # Restaurant Minimum
    x[2] >= 30000,  # Market Minimum
    
    # Bean Supply Limits
    0.20 * x[0] + 0.35 * x[1] + 0.10 * x[2] <= 40000,  # Abundo
    0.40 * x[0] + 0.15 * x[1] + 0.35 * x[2] <= 25000,  # Colmado
    0.15 * x[0] + 0.20 * x[1] + 0.40 * x[2] <= 20000,  # Maximo
    0.25 * x[0] + 0.30 * x[1] + 0.15 * x[2] <= 45000   # Saboro
]

# 4. Formulate the problem and solve
prob = cp.Problem(objective, constraints)
prob.solve()

# 5. Print the optimal results
print(f"Optimal Weekly Profit: ${prob.value:,.2f}")
print("--- Optimal Production Quantities ---")
print(f"Hotel Blend produced:      {x.value[0]:,.1f} lbs")
print(f"Restaurant Blend produced: {x.value[1]:,.1f} lbs")
print(f"Market Blend produced:     {x.value[2]:,.1f} lbs")