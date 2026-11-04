"""Plotting: IEEE figure style and shared CSV/figure helpers."""

from .style import (
    ALG_STYLES, ALIASES, FULL_ALGORITHM_ORDER, MAIN_FIGURE_ALGOS,
    apply_ieee_style, get_style,
)
from .utils import (
    as_csv_paths,
    import_style,
    load_results_csv,
    normalize_algorithm_columns,
    normalize_algorithm_name,
    pick_train_k,
    pick_x_column,
    read_csv_sources,
    save_fig,
    variant_path,
)

__all__ = [
    "ALG_STYLES", "ALIASES", "FULL_ALGORITHM_ORDER", "MAIN_FIGURE_ALGOS",
    "apply_ieee_style", "get_style",
    "import_style", "normalize_algorithm_name", "normalize_algorithm_columns",
    "load_results_csv", "pick_x_column", "pick_train_k", "save_fig",
    "as_csv_paths", "read_csv_sources", "variant_path",
]
