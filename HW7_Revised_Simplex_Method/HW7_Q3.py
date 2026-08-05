import numpy as np
from itertools import combinations

b = np.array([1, -1, 5])
c = np.array([-1, -2, 0, 0, 0])

A = np.array([[1, -1, 1, 0, 0],
              [2, -1, 0, -1, 0],
              [2, 1, 0, 0, 1]])


# Find all unique combinations of 3 columns from 5 columns
col_combos = list(combinations(range(5), 3))

print(f"Total combinations: {len(col_combos)}\n")

bfs_list = []

for i, cols in enumerate(col_combos):
    B_mat = A[:, cols]  # Extract the 3x3 submatrix
    non_basic = np.setdiff1d(range(5), cols)

    # Check for linear dependence
    det = np.linalg.det(B_mat)
    independent = abs(det) > 1e-10
    if not independent:
        continue

    # Compute the Basic Solution xB = B^{-1} * b
    xb = np.linalg.solve(B_mat, b)

    # Get cost coefficients
    cB = c[list(cols)]
    cN = c[non_basic]

    # Check feasibility (all xB >= 0)
    feasible = np.all(xb >= -1e-10)

    # Print in homework format
    col_labels = ", ".join([f"A_{j+1}" for j in cols])
    xB_labels = ", ".join([f"x_{j+1}" for j in cols])
    xN_labels = ", ".join([f"x_{j+1}" for j in non_basic])

    print(f"Combination {i+1}: B = [{col_labels}]")
    print(f"  B =\n{B_mat}")
    print(f"  xB = [{xB_labels}] = {xb}")
    print(f"  xN = [{xN_labels}] = {np.zeros(len(non_basic))}")
    print(f"  cB = {cB}")
    print(f"  cN = {cN}")
    print(f"  Feasible: {'YES' if feasible else 'NO'}")
    if feasible:
        # Build full x vector and compute objective
        x_full = np.zeros(5)
        x_full[list(cols)] = xb
        z = c @ x_full
        print(f"  z = c^T x = {z:.4f}")
        bfs_list.append((i+1, cols, x_full, z))
    print()

# Summary of Basic Feasible Solutions
print("=" * 60)
print("BASIC FEASIBLE SOLUTIONS (BFS):")
print("=" * 60)
for combo_num, cols, x, z in bfs_list:
    col_labels = ", ".join([f"A_{j+1}" for j in cols])
    print(f"  Combo {combo_num} (B=[{col_labels}]): (x_1, x_2) = ({x[0]:.1f}, {x[1]:.1f}), z = {z:.4f}")

# Find optimal
best = min(bfs_list, key=lambda t: t[3])
print(f"\nOptimal BFS: Combo {best[0]}, (x_1, x_2) = ({best[2][0]:.1f}, {best[2][1]:.1f}), z* = {best[3]:.4f}")
