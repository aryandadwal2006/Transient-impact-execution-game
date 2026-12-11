"""Multi-agent optimal execution with transient market impact."""

from .almgren_chriss import AlmgrenChrissResult, solve_almgren_chriss
from .game import ExecutionGameResult, player_costs, solve_execution_game
from .kernels import exponential_impact_kernel, inventory_operator

__all__ = [
    "AlmgrenChrissResult",
    "ExecutionGameResult",
    "exponential_impact_kernel",
    "inventory_operator",
    "player_costs",
    "solve_almgren_chriss",
    "solve_execution_game",
]

__version__ = "1.0.0"
