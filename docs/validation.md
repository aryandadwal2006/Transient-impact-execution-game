# Validation protocol

The project uses synthetic data and has no external-data dependency. Its tests verify the implementation against mathematical properties of the stated model.

## Deterministic checks

1. **Kernel definition:** Entries are checked against the exponential formula.
2. **Kernel symmetry and semidefiniteness:** The symmetric kernel's minimum eigenvalue is checked within floating-point tolerance.
3. **Inventory accounting:** Each schedule is nonnegative, sums to initial inventory and leaves zero terminal inventory.
4. **Almgren-Chriss KKT conditions:** The equality constraint and stationarity residual are checked.
5. **Risk-aversion direction:** Increasing risk aversion front-loads the optimal single-agent schedule in the tested parameter regime.
6. **Potential Hessian:** Symmetry and positive definiteness are checked.
7. **Symmetric-player invariance:** Identical players with identical parameters obtain identical schedules.
8. **Zero cross-impact reduction:** When the impact kernel is zero, each game player reproduces its independent Almgren-Chriss solution.
9. **Simplex projection:** The projection is nonnegative and preserves the required sum.

## Monte Carlo check

Conditional on a fixed schedule, the Brownian implementation has a known theoretical standard deviation:

    sigma * sqrt(dt * sum_k x_i,k^2).

A seeded Monte Carlo experiment compares its sample standard deviation and sample mean with the analytical values. This checks the simulation and risk-accounting code; it does not validate the economic specification of the risk model.

## Reproducibility

The experiment uses explicit parameters and a fixed random seed. The CLI writes a JSON summary and a CSV of per-player schedules. Re-running the same command with the same package versions, parameters and seed produces the same output up to platform-level floating-point differences.

## What these tests do not establish

- They do not show that the exponential kernel is a good fit to any particular market.
- They do not demonstrate live or out-of-sample trading profitability.
- They do not establish that traders actually follow the modelled objectives.
- They do not model order-book queue priority, discrete lots, stochastic liquidity replenishment, asymmetric information or venue-specific execution rules.
- They do not show that the equilibrium remains valid under a different impact functional or information structure.

A valid result must be described as a numerical equilibrium of the specified model, not as a profitable strategy or a universal equilibrium result.
