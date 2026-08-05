import cvxpy as cp
import numpy as np

# ============================================================
# Cutting Stock Problem – Restricted Master Problem (RMP)
# ISYE 6669 HW10, Question 1(b)
# ============================================================

# Problem data
w = np.array([20, 35, 45])   # item widths
b = np.array([25, 15, 10])   # demands
W = 100                       # big roll width

# Initial cutting patterns
#   A1 = [5,0,0], A2 = [0,2,0], A3 = [0,0,2]
A = np.array([
    [5, 0, 0],
    [0, 2, 0],
    [0, 0, 2]
], dtype=float)

def solve_rmp(A):
    n = A.shape[1]  # number of patterns: 3 initially

    # ----- Solve the RMP -----
    x = cp.Variable(n, nonneg=True)
    objective = cp.Minimize(cp.sum(x))
    constraints = [A @ x == b]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS)

    # ----- Results -----
    print("=" * 50)
    print("RMP Solution")
    print("=" * 50) 
    print(f"Optimal objective (min rolls): {prob.value:.4f}")
    print()

    for j in range(n):
        print(f"  x_{j+1} = {x.value[j]:.4f}")

    # ----- Identify basic variables (x_j != 0) -----
    tol = 1e-4
    basic_idx = [j for j in range(n) if x.value[j] > tol]
    B = A[:, basic_idx]
    B_inv = np.linalg.inv(B)

    print()
    print(f"Basic variables: {['x_'+str(j+1) for j in basic_idx]}")
    print("Optimal Basis B:")
    print(B)
    print()
    print("B^{-1}:")
    print(B_inv)

    # ----- Dual solution  y^T = c_B^T * B^{-1} -----
    c_B = np.ones(len(basic_idx))
    y_hat = c_B @ B_inv

    print()
    print("Dual solution  ŷ^T = c_B^T * B^{-1}:")
    print(y_hat)

    # Also retrieve duals directly from CVXPY: .dual_value
    y_cvxpy = constraints[0].dual_value
    print()
    print("Dual values from CVXPY (constraint duals):")
    print(y_cvxpy)

    return prob, y_hat

# ============================================================
# Pricing Problem (Knapsack Subproblem) – Question 1(d)
# ============================================================
def knapsack_subproblem(y_hat):
    print()
    print("=" * 50)
    print("Pricing Problem (Knapsack Subproblem)")
    print("=" * 50)

    m = len(b)  # number of item types: 3
    a = cp.Variable(m, integer=True)

    knapsack_obj = cp.Maximize(y_hat @ a)
    knapsack_constraints = [
        w @ a <= W,
        a >= 0
    ]

    knapsack_prob = cp.Problem(knapsack_obj, knapsack_constraints)
    knapsack_prob.solve()

    print(f"Status : {knapsack_prob.status}")
    print(f"Optimal Ẑ  : {knapsack_prob.value:.4f}")
    print(f"New pattern : {np.round(a.value).astype(int)}")
    print()

    reduced_cost = 1 - knapsack_prob.value
    print(f"Reduced cost: 1 - Ẑ = 1 - {knapsack_prob.value:.4f} = {reduced_cost:.4f}") 

    new_pattern = np.round(a.value).astype(int)
    return reduced_cost, new_pattern

# ============================================================
# Column Generation Loop – Question 1(e)
# ============================================================

# Initial iteration
prob, y_hat = solve_rmp(A)
reduced_cost, new_pattern = knapsack_subproblem(y_hat)

iteration = 1
while reduced_cost < -1e-6:
    print(f"\n>>> ITERATION {iteration}: Adding pattern {new_pattern} to RMP <<<\n")
    A = np.hstack((A, new_pattern.reshape(-1, 1)))
    prob, y_hat = solve_rmp(A)
    reduced_cost, new_pattern = knapsack_subproblem(y_hat)
    iteration += 1