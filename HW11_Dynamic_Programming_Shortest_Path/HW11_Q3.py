import numpy as np
import matplotlib.pyplot as plt

X = np.loadtxt("data/tech_tower.txt")
print("Original Matrix Shape: ", X.shape) 

# SVD
U, S, Vt = np.linalg.svd(X)
print("=======SVD======= ")
print("U Shape: ", U.shape)
print("S Shape: ", S.shape)
print("Vt Shape: ", Vt.shape)
 
# Rank-k Approximation
print("=======Rank-k Approximation======= ")
ks = [5, 15, 25]

# Plot original image
plt.imshow(X, cmap='gray')
plt.title("Original Image")
plt.axis('off')
plt.show()


for i, k in enumerate(ks):
    # keeping of first k singular values and vectors
    Xk = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    print("Rank-", k, "Approximation Shape: ", Xk.shape)
    plt.imshow(Xk, cmap='gray')
    plt.title(f"Rank-{k} Approximation")
    plt.axis('off')
    plt.show()
    
    
