import numpy as np

# CONSTANTS
epsilon = 1e-4

def fxn_grad_hessian(x):
    """
    Computes the function value, gradient, and Hessian at a given point x.
    """
    x1, x2 = x[0], x[1]

    # Function value
    fxn = (2*x1+x2**2-4)**2+(x1**2+x2-8)**2

    # Gradient: First-Derivative 
    df_dx1 = 4*x1**3 + 4*x1*x2 + 4*x2**2 - 24*x1 - 16
    df_dx2 = 4*x2**3 + 8*x1*x2 + 2*x1**2 - 14*x2 - 16
    
    grad = np.array([df_dx1, df_dx2])
    
    # Hessian: Second-Derivative 
    d2f_d2x1 = 12*x1**2 + 4*x2 - 24
    d2f_dx1x2 = 4*x1 + 8*x2 
    d2f_dx2x1 = 4*x1 + 8*x2 
    d2f_d2x2 = 12*x2**2 + 8*x1 - 14
    
    hessian = np.array([[d2f_d2x1, d2f_dx1x2], [d2f_dx2x1, d2f_d2x2]])

    return fxn, grad, hessian

def calculate_d(grad, hessian):
    # d = -H^(-1) * g
    # Using np.linalg.solve for better numerical stability than inv
    d = -np.linalg.solve(hessian, grad)
    return d

def Newton_Method(x0):
    k = 0
    alpha_bar = 1.0 # initial step size
    rho = 0.5       # Step size reduction factor
    c = 1e-4        # Sufficient decrease parameter
    
    x_k = np.array(x0, dtype=float)
    f_k, g_k, h_k = fxn_grad_hessian(x_k)
    d_k = calculate_d(g_k, h_k)
    
    print(f"\nStarting at k={k}, x={x_k}")
    
    # Algorithm Loop
    while np.linalg.norm(g_k) > epsilon:
        alpha_k = alpha_bar
        
        # Line Search (Armijo Condition / Sufficient Decrease): while f(x + alpha*d) > f(x) + c * alpha * grad.T * d
        directional_derivative = np.dot(g_k, d_k) # grad.T * d
        
        while True:
            # Evaluate at partial step: f(x + alpha*d)
            x_candidate = x_k + alpha_k * d_k
            f_candidate, _, _ = fxn_grad_hessian(x_candidate)
            
            # Check Armijo condition
            required_decrease = c * alpha_k * directional_derivative # c * alpha * grad.T * d
            
            if f_candidate > f_k + required_decrease:
                alpha_k = rho * alpha_k
            else:
                break
        
        print(f"Iter {k}: alpha={alpha_k}, x={x_k}")
        
        # Update State
        x_k = x_k + alpha_k * d_k
        f_k, g_k, h_k = fxn_grad_hessian(x_k)
        d_k = calculate_d(g_k, h_k)
        
        k = k + 1

    print(f"Converged at k={k}")
    print(f"Final x = {x_k}")
    print(f"Final f(x) = {f_k}")
    return x_k

# TWO STARTING POINTS
x0_1 = [-3, -3] 
x0_2 = [-2, -2] 

print("========================================")
print("Starting Point 1")
print("========================================")
x0_1_res = Newton_Method(x0_1)

print("\n")
print("========================================")
print("Starting Point 2")
print("========================================")
x0_2_res = Newton_Method(x0_2)
