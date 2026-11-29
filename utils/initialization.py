"""Optional initial values for source-gene Hill thresholds."""

import numpy as np
from sklearn.mixture import GaussianMixture


def source_thresholds_from_bimodality(expression, random_state=0):
    """Estimate one S per source gene from a two-component density valley.

    ``expression`` has cells in rows and genes in columns. A gene without
    clearly separated modes falls back to its positive median. This is an
    initialization aid, not an automatic test of biological bistability.
    """
    values = np.asarray(expression, dtype=float)
    if values.ndim != 2 or values.shape[0] < 3:
        raise ValueError('expression must be a cells-by-genes matrix with at least 3 cells.')
    thresholds = np.empty(values.shape[1], dtype=float)
    for gene in range(values.shape[1]):
        column = values[:, gene]
        if not np.all(np.isfinite(column)):
            raise ValueError('expression contains non-finite values.')
        positive_median = max(float(np.median(column)), 1e-6)
        if np.unique(column).size < 3:
            thresholds[gene] = positive_median
            continue
        gmm = GaussianMixture(n_components=2, random_state=random_state).fit(column[:, None])
        means = np.sort(gmm.means_.ravel())
        sigma = np.sqrt(np.max(gmm.covariances_))
        if means[1] - means[0] < 2 * sigma:
            thresholds[gene] = positive_median
            continue
        grid = np.linspace(means[0], means[1], 256)
        valley = grid[np.argmin(gmm.score_samples(grid[:, None]))]
        thresholds[gene] = max(float(valley), 1e-6)
    return thresholds
