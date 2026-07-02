"""Physics-constrained residual neural surrogate for a C-Core hybrid
magnetic bearing.

This package predicts 24 signed half-pole flux-density components and the
2 suspension-force components (Fx, Fy) of a 12-pole hybrid magnetic bearing
from the 4 operating-point inputs (Ix, Iy, xc, yc), by combining a
differentiable analytical magnetic-circuit layer with three residual neural
networks. See the top-level README for the full scientific description.
"""

__version__ = "0.1.0"
