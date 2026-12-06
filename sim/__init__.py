"""Article-based (analytic) models for MEC input cells and conjunctive predictions.

Pure numpy/scipy/matplotlib.  No TensorFlow.
"""

from .inputs import compute_input_rates, DEFAULT_PARAMS  # noqa: F401
from .analytic import (  # noqa: F401
    product_prediction,
    additive_prediction,
    conjunctivity_metrics,
)
