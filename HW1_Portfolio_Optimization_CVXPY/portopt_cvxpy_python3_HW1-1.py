"""
Portfolio optimization with CVXPY
See examples at http://cvxpy.org
Author: Shabbir Ahmed
"""

import pandas as pd
import numpy as np
import cvxpy as cp

# Read monthly prices from CSV file. 
# Make sure the 'data' folder and 'monthly_prices.csv' exist in your working directory.
mp = pd.read_csv("data/monthly_prices.csv",index_col=0) #update to match your path

# Initialize a DataFrame to store monthly returns
mr = pd.DataFrame()

# Calculate monthly returns for each symbol
# Loop through each column (symbol) in the price data
for s in mp.columns:
    date = mp.index[0]
    pr0 = mp[s][date] 
    # Loop through each time step to calculate return: (Price_t - Price_{t-1}) / Price_{t-1}
    for t in range(1,len(mp.index)):
        date = mp.index[t]
        pr1 = mp[s][date]
        ret = (pr1-pr0)/pr0
        mr.at[date,s]=ret
        pr0 = pr1
        
# Extract symbols and return data for calculations
symbols = mr.columns
return_data = mr.values.T

# Calculate expected return vector (mean of historical returns)
r = np.mean(return_data, axis=1).astype(float)

# Calculate covariance matrix of returns
C = np.cov(return_data).astype(float)
# Enforce symmetry on the covariance matrix:  
C = 0.5*(C + C.T) # guarantees that C[i,j] and C[j,i] are bit-for-bit identical
print(C)

# Print out expected return and risk (std dev) for each individual asset
print("----------------------")
for j in range(len(symbols)):
    # print('%s: Exp ret = %f, Risk = %f' %(symbols[j],r[j], C[j,j]**0.5))
    print(f"{symbols[j]}: Exp ret = {r[j]:.6f}, Risk = {C[j,j]**0.5:.6f}")
    # risk is the standard deviation (sqrt(variance)) of the returns 
   

###### optimization model ######
n = len(symbols) # ['MSFT', 'V', 'WMT'] 

# Decision variables: x represents the fraction of wealth invested in each asset
x = cp.Variable(n) 

# Minimum required expected return for the portfolio
req_return = 0.02

# Portfolio expected return expression: sum(x_i * r_i)
ret = r.T @ x
# @: matrix multiplication operator

# Portfolio risk expression (variance): (x^T * C * x) or (x.T @ C @ x)
risk = cp.quad_form(x, C)

# Objective: Minimize portfolio risk (variance)
# objective = cp.Minimize(risk)

# Objective: Maximize portfolio expected return
objective = cp.Maximize(ret)

# Constraints:
# 1. Sum of weights must equal 1 (budget constraint)
# 2. Expected return must be at least req_return
# 3. No short selling allowed (weights >= 0)
constraints = [cp.sum(x) == 1, ret >= req_return, x >= 0]

# Define the optimization problem
problem = cp.Problem(objective, constraints)

problem.solve(solver=cp.SCS)

# Solve the problem and print output
try:
    # Use SCS solver (others can be used like CVXOPT, OSQB, ECOS etc. if installed)
    problem.solve(solver=cp.SCS)
    
    print("----------------------")
    print("Optimal portfolio")
    print("----------------------")
    
    # Print optimal weights for each asset
    for s in range(len(symbols)):
        print('x[%s] = %f'%(symbols[s],x.value[s]))
        
    print("----------------------")
    # Print portfolio expected return and risk (standard deviation)
    print('Exp ret = %f' %(ret.value))
    print('risk    = %f' %((risk.value)**0.5))
    print("----------------------")
except:
    print('Error')
