# Model and equilibrium derivation

## 1. Discrete execution schedules

There are M traders and N execution intervals. Trader i sells X_i > 0 units using q_i = (q_i,1, ..., q_i,N). Feasible schedules belong to

    S_i = {q_i in R^N : q_i >= 0, 1^T q_i = X_i}.

Let L be the lower-triangular matrix of ones. Inventory immediately after each execution is x_i = X_i 1 - L q_i. Thus the final inventory is zero for every feasible schedule.

## 2. Transient impact

For equally spaced times t_k = k dt, use

    K_kl = gamma_infinity + gamma_0 exp(-rho |t_k - t_l|).

The exponential matrix is the covariance matrix of a stationary AR(1)-type sequence sampled on a regular grid, and is positive semidefinite for rho > 0. The constant component is positive semidefinite because it is a nonnegative multiple of 1 1^T.

The kernel is symmetric. This is the discrete execution-cost kernel used in the quadratic impact functional. It is not a causal response matrix for reconstructing every tick of a market price path.

## 3. Player objective

Player i minimizes

    J_i = 0.5 q_i^T K q_i
        + q_i^T K sum_{j != i} q_j
        + eta_i / (2 dt) q_i^T q_i
        + lambda_i sigma^2 dt / 2 * x_i^T x_i.

Here eta_i > 0 is temporary-impact cost, lambda_i >= 0 is risk aversion and sigma >= 0 is the unaffected-price volatility parameter. The risk term is the discrete variance penalty associated with Brownian price risk over the remaining inventory.

The own transient-impact term has a factor of one half. The cross-impact term is not halved: it is the impact cost paid by trader i due to the other traders' aggregate flow under the symmetric kernel convention.

## 4. Potential-game structure

Stack all schedules into q = (q_1, ..., q_M). The gradient of player i's objective with respect to its own schedule is

    grad_i J_i = K q_i + K sum_{j != i} q_j
               + eta_i / dt * q_i
               + lambda_i sigma^2 dt * L^T (L q_i - X_i 1).

This is the i-th block of A q + b, where

    A_ii = K + eta_i / dt * I + lambda_i sigma^2 dt * L^T L,
    A_ij = K, for i != j,

and

    b_i = -lambda_i sigma^2 dt X_i L^T 1.

The matrix is symmetric. For any block vector z,

    z^T A z = (sum_i z_i)^T K (sum_i z_i)
              + sum_i [
                    eta_i / dt * ||z_i||^2
                    + lambda_i sigma^2 dt * ||L z_i||^2
                ].

All terms are nonnegative and the temporary-impact term is strictly positive for every nonzero z. Therefore A is positive definite.

The scalar function

    Phi(q) = 0.5 q^T A q + b^T q

has gradient equal to the stacked player pseudo-gradient. Each feasible set is a compact convex simplex. Strict convexity gives one global minimizer of Phi, and the potential-game first-order conditions imply that this minimizer is the unique Nash equilibrium.

This uniqueness result is for the specified finite-dimensional model. It is not a claim about arbitrary transient-impact games.

## 5. Numerical solution

The solver applies Euclidean projection onto each liquidation simplex. If mu and L_A are the smallest and largest eigenvalues of A, the constant step is

    alpha = 2 / (L_A + mu).

For this positive-definite quadratic, the unconstrained gradient map has contraction factor bounded by

    (L_A - mu) / (L_A + mu).

Euclidean projection is non-expansive, so the projected iteration converges to the unique constrained minimizer. The implementation stops when the infinity norm of the projected fixed-point displacement is below the requested inventory-scaled tolerance. A non-converged status is returned explicitly.

## 6. Almgren-Chriss benchmark

The single-agent baseline minimizes

    eta / dt * q^T q
    + lambda sigma^2 dt * (X 1 - Lq)^T (X 1 - Lq)

subject to 1^T q = X. The solution is obtained from the equality-constrained KKT system. The linear permanent-impact term 0.5 gamma X^2 is constant for fixed total liquidation and does not alter the schedule.

## 7. Brownian risk check

For inventory x_i,k held after execution k, let the next unaffected-price increment be sigma sqrt(dt) Z_k, with independent standard normal Z_k. The risk component of execution cost is

    R_i = -sigma sqrt(dt) sum_k x_i,k Z_k.

Therefore

    E[R_i] = 0,
    Var(R_i) = sigma^2 dt sum_k x_i,k^2.

The Monte Carlo module checks this variance identity against simulated paths.

## References

- Almgren, R. and Chriss, N. (2001). Optimal Execution of Portfolio Transactions. Journal of Risk, 3(2), 5-39. DOI: 10.21314/JOR.2001.041.
- Obizhaeva, A. A. and Wang, J. (2013). Optimal Trading Strategy and Supply/Demand Dynamics. Journal of Financial Markets, 16(1), 1-32. DOI: 10.1016/j.finmar.2012.09.001.

The multi-agent potential game and projected solver are this repository's specified discrete-time construction, not a verbatim implementation of either paper.
