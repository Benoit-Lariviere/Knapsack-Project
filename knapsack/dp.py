from .instance import Instance, Result 
import time

def solve(inst: Instance, time_limit: float = 60.0) -> Result:
    """Dynamic programming solution for the knapsack problem.

    This function implements a dynamic programming approach to solve the knapsack problem.
    It constructs a DP table to find the optimal set of jobs that maximizes the total value
    while respecting the CPU and RAM constraints.

    Args:
        inst (Instance): The instance of the knapsack problem.
        time_limit (float): The maximum time allowed for solving the problem in seconds.

    Returns:
        Result: The result containing the optimal value, chosen jobs, and other information.
    """

    start = time.perf_counter()
    n = inst.n
    C, R = inst.C, inst.R

    values = inst.values
    cpu = inst.cpu
    ram = inst.ram
    
    memo = {}

    def dp(i: int, c: int, r: int) -> int:
        """Recursive DP function to compute the maximum value for the first i jobs with given capacities."""
        
        #Base case
        if i == 0:
            return 0

        #Checking if case exists already
        if (i,c,r) in memo:
            return memo[(i,c,r)]

        #Remove current job
        best = dp(i-1, c, r)

        #Check if job can fit
        if cpu[i-1] <= c and ram[i-1] <= r:
            include = values[i-1] + dp(i-1, c-cpu[i-1],r-ram[i-1])
            best = max(best, include)

        #Assign memoization to best
        memo[(i,c,r)] = best
        return best

    optimal_value = dp(n, C, R)
    chosen = []
    c, r = C, R

    for i in range(n, 0, -1):
        if dp(i,c,r) != dp(i-1,c,r):
            chosen.append(i-1)
            c -= cpu[i-1]
            r -= ram[i-1]

    return Result(
        value = optimal_value, 
        chosen = tuple(sorted(chosen)),
        optimal = True,
        runtime_s=time.perf_counter() - start,
        info = {
            "algorithm": "dp",
            "states": len(memo)
        }
    )