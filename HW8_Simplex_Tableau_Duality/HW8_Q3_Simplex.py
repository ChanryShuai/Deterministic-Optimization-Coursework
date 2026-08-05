import numpy as np

# Problem data
b = np.array([2, 2, 6])
c = np.array([-1, -2, 0, 0, 0])
A = np.array([
    [1, -1, 1, 0, 0],
    [-2, 1, 0, 1, 0],
    [2, 1, 0, 0, 1]
])

n = A.shape[1]  # number of variables
m = A.shape[0]  # number of constraints

# ============================================================
# Simplex Method: Start at k=1 with basis B^1 = [A_3, A_4, A_5]
# ============================================================
basis_indices = [2, 3, 4]  # 0-indexed: A_3, A_4, A_5

k = 1
while True:
    non_basic = sorted(set(range(n)) - set(basis_indices))

    B_mat = A[:, basis_indices]
    N_mat = A[:, non_basic]
    B_inv = np.linalg.inv(B_mat)

    cB = c[basis_indices]
    cN = c[non_basic]

    # Basic feasible solution: xB = B^{-1} b
    xB = B_inv @ b

    # Full solution vector
    x_full = np.zeros(n)
    x_full[basis_indices] = xB

    # Objective value
    z = c @ x_full

    # Print iteration header
    basis_labels = ", ".join([f"A_{j+1}" for j in basis_indices])
    print("=" * 60)
    print(f"ITERATION k = {k}")
    print(f"Basis: B^{k} = [{basis_labels}]")
    print("=" * 60)
    print(f"  B =\n{B_mat}")
    print(f"  B^{{-1}} =\n{B_inv}")
    print(f"  xB = B^{{-1}} b = {xB}")
    bfs_str = ", ".join([f"x_{j+1} = {x_full[j]:.4f}" for j in range(n)])
    print(f"  BFS: ({bfs_str})")
    print(f"  z = c^T x = {z:.4f}")
    print()

    # ---- Step 2: Reduced costs for each nonbasic variable ----
    print("  Reduced costs:")
    cj_hat = {}
    for idx, j in enumerate(non_basic):
        c_bar_j = c[j] - cB @ B_inv @ A[:, j]
        cj_hat[j] = c_bar_j
        print(f"    c_bar_{j+1} = c_{j+1} - c_B^T B^{{-1}} A_{j+1} = {c[j]} - {cB} @ {B_inv @ A[:, j]} = {c_bar_j:.4f}")
    print()

    # ---- Step 2.1 / 2.2: Optimality check ----
    all_nonneg = all(v >= -1e-10 for v in cj_hat.values())
    if all_nonneg:
        print("  All reduced costs c_bar_j >= 0.")
        print(f"  *** OPTIMAL SOLUTION FOUND at iteration k = {k} ***")
        print(f"  Optimal BFS: ({bfs_str})")
        print(f"  Optimal cost z* = {z:.4f}")
        break

    # Find entering variable (most negative reduced cost)
    entering_var = min(cj_hat, key=cj_hat.get)
    print(f"  Not optimal: c_bar_{entering_var+1} = {cj_hat[entering_var]:.4f} < 0")
    print(f"  => x_{entering_var+1} enters the basis")
    print()

    # ---- Step 3: Direction dB = -B^{-1} A_j ----
    dB = -B_inv @ A[:, entering_var]
    dB_str = ", ".join([f"{v:.4f}" for v in dB])
    print(f"  Direction: dB = -B^{{-1}} A_{entering_var+1} = [{dB_str}]")

    # Step 3.1: Check if dB >= 0 (unbounded)
    if np.all(dB >= -1e-10):
        print(f"  *** dB >= 0 => Problem is UNBOUNDED (optimal cost = -infinity) ***")
        break

    # Step 3.2: Some entry of dB is negative => continue
    print(f"  Some dB(i) < 0 => not unbounded, proceed to min-ratio test")
    print()

    # ---- Step 4: Min-ratio test ----
    print("  Min-ratio test: theta* = min {{ xB(i) / (-dB(i)) : dB(i) < 0 }}")
    ratios = []
    for i_local in range(m):
        if dB[i_local] < -1e-10:
            ratio = xB[i_local] / (-dB[i_local])
            ratios.append((ratio, i_local))
            print(f"    x_{basis_indices[i_local]+1} / (-dB_{i_local+1}) = {xB[i_local]:.4f} / {-dB[i_local]:.4f} = {ratio:.4f}")
        else:
            print(f"    dB_{i_local+1} = {dB[i_local]:.4f} >= 0, skip")

    theta, leaving_local_idx = min(ratios, key=lambda t: t[0])
    leaving_var = basis_indices[leaving_local_idx]
    print(f"  theta* = {theta:.4f}")
    print(f"  => x_{leaving_var+1} exits the basis")
    print()

    # ---- Step 5: Form new basis ----
    new_basis = basis_indices.copy()
    new_basis[leaving_local_idx] = entering_var
    new_basis_labels = ", ".join([f"A_{j+1}" for j in new_basis])
    print(f"  New basis: Replace A_{leaving_var+1} with A_{entering_var+1}")
    print(f"  B^{k+1} = [{new_basis_labels}]")
    print()

    # Update basis and iterate
    basis_indices = new_basis
    k += 1
