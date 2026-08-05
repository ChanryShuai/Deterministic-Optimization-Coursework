import cvxpy as cp
import numpy as np

# 1. Define Variables
# p[0]=p1, p[1]=p2, p[2]=p3
p = cp.Variable(3, name="Generation")

# theta[0] to theta[5] for nodes 1 through 6
theta = cp.Variable(6, name="Nodal_Potential")

# f[0]=f12, f[1]=f23, f[2]=f34, f[3]=f45, f[4]=f56, f[5]=f61
f = cp.Variable(6, name="Line_Flows")

# 2. Parameters
costs = np.array([10, 5, 8])
p_min = np.array([20, 20, 10])
p_max = np.array([270, 250, 300])
d = np.array([0, 120, 0, 95, 0, 105]) # Demands at nodes 1-6 respectively
B = np.array([11.6, 5.9, 13.7, 9.8, 5.6, 10.5])
f_max = np.array([100, 120, 50, 90, 60, 50])

# 3. Objective Function (Minimize Cost)
objective = cp.Minimize(costs[0]*p[0] + costs[1]*p[1] + costs[2]*p[2])

# 4. Constraints
# Create constraint lists
gen_limits = [
    p >= p_min,
    p <= p_max
]

line_limits = [
    f >= -f_max,
    f <= f_max
]

dc_power_flow = [
    f[0] == B[0] * (theta[0] - theta[1]),
    f[1] == B[1] * (theta[1] - theta[2]),
    f[2] == B[2] * (theta[2] - theta[3]),
    f[3] == B[3] * (theta[3] - theta[4]),
    f[4] == B[4] * (theta[4] - theta[5]),
    f[5] == B[5] * (theta[5] - theta[0])
]

nodal_balance = [
    f[0] - f[5] == p[0] - d[0], # Node 1 (Gen 1)
    f[1] - f[0] == 0    - d[1], # Node 2 (Load 120)
    f[2] - f[1] == p[1] - d[2], # Node 3 (Gen 2)
    f[3] - f[2] == 0    - d[3], # Node 4 (Load 95)
    f[4] - f[3] == p[2] - d[4], # Node 5 (Gen 3)
    f[5] - f[4] == 0    - d[5]  # Node 6 (Load 105)
]

ref_angle = [theta[0] == 0]

# Combine all constraints
constraints = gen_limits + line_limits + dc_power_flow + nodal_balance + ref_angle

# 5. Solve the problem
prob = cp.Problem(objective, constraints)
prob.solve()

# 6. Print the Optimal Solution
print(f"Status: {prob.status}")
print(f"Optimal Total Cost: ${prob.value:.2f}\n")

print("--- Generator Dispatch ---")
print(f"p1 (Node 1): {p.value[0]:.2f} MW")
print(f"p2 (Node 3): {p.value[1]:.2f} MW")
print(f"p3 (Node 5): {p.value[2]:.2f} MW\n")

print("--- Line Flows ---")
print(f"f12: {f.value[0]:.2f} MW")
print(f"f23: {f.value[1]:.2f} MW")
print(f"f34: {f.value[2]:.2f} MW")
print(f"f45: {f.value[3]:.2f} MW")
print(f"f56: {f.value[4]:.2f} MW")
print(f"f61: {f.value[5]:.2f} MW")

print("\n--- Electric Prices ---")
print(f"Node 2: $ {nodal_balance[1].dual_value:.2f} ")
print(f"Node 4: $ {nodal_balance[3].dual_value:.2f} ")
print(f"Node 6: $ {nodal_balance[5].dual_value:.2f} ")