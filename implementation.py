import numpy as np
import time
import statistics
from numba import njit

@njit
def matmul_naive(A, B):
        """
        Standard Matrix Multiplication (O(n^3)).
        Multiplies two square matrices using a basic triple-nested loop.
        """
        n = A.shape[0]
        C = np.zeros((n, n), dtype=np.float64)
        
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    # Standard dot product of row A[i] and column B[j]
                    s += A[i, k] * B[k, j]
                C[i, j] = s
        return C

@njit
def matmul_blocked(A, B, block_size):
        """
        Tiled/Blocked Matrix Multiplication.
        Divides matrices into smaller 'tiles' to improve L1/L2 cache locality,
        reducing memory access latency and increasing performance.
        """
        n = A.shape[0]
        C = np.zeros((n, n), dtype=np.float64)
        
        # Outer loops: Iterate through the blocks (tiles)
        for ii in range(0, n, block_size):
            for jj in range(0, n, block_size):
                for kk in range(0, n, block_size):
                    
                    # Determine boundaries for the current block
                    i_max = min(ii + block_size, n)
                    j_max = min(jj + block_size, n)
                    k_max = min(kk + block_size, n)
                    
                    # Inner loops: Perform multiplication within the local block
                    for i in range(ii, i_max):
                        for k in range(kk, k_max):
                            # Cache the value of A[i, k] to reuse across the 'j' loop
                            a_ik = A[i, k]
                            for j in range(jj, j_max):
                                C[i, j] += a_ik * B[k, j]
        return C

def benchmark(fn, *args, repeats=5):
        """
        Measures execution time over multiple runs.
        Returns the mean and standard deviation for statistical accuracy.
        """
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn(*args)
            end = time.perf_counter()
            times.append(end - start)
        return statistics.mean(times), statistics.stdev(times)

# --- Configuration & Initialization ---
n = 256
block_size = 64
np.random.seed(42)

# Generate random matrices for testing
A = np.random.rand(n, n)
B = np.random.rand(n, n)

# Warm-up: Numba compiles the functions on the first call.
# This prevents compilation time from skewing the benchmark results.
matmul_naive(A, B)
matmul_blocked(A, B, block_size)

# --- Performance Measurement ---
naive_mean, naive_sd = benchmark(matmul_naive, A, B)
blocked_mean, blocked_sd = benchmark(matmul_blocked, A, B, block_size)

# Calculate efficiency gain
speedup = naive_mean / blocked_mean

# --- Display Results ---
print(f"Naive mean time: {naive_mean:.6f} seconds")
print(f"Naive standard deviation: {naive_sd:.6f} seconds")

print(f"Blocked mean time: {blocked_mean:.6f} seconds")
print(f"Blocked standard deviation: {blocked_sd:.6f} seconds")

print(f"Speedup: {speedup:.4f}x")
