"""One-to-one polygon detection metrics (Shapely >= 2)."""

import numpy as np
import shapely as shp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def _polygons(items):
    if not len(items):
        return np.empty(0, dtype=object)
    try:
        coords = np.asarray(items, dtype=float)
    except ValueError:  # different vertex counts
        coords = None
    if coords is not None and coords.ndim == 3 and coords.shape[1] >= 3:
        if not np.isfinite(coords).all():
            raise ValueError("Polygon coordinates must be finite")
        shapes = shp.polygons(coords)
    else:
        shapes = np.asarray([shp.Polygon(p) if len(p) >= 3 else shp.Polygon()
                             for p in items], dtype=object)
        if not np.isfinite(shp.get_coordinates(shapes)).all():
            raise ValueError("Polygon coordinates must be finite")
    invalid = ~shp.is_valid(shapes)
    if invalid.any():
        shapes[invalid] = shp.make_valid(shapes[invalid])
    return shapes


def _edges(ref, pred, minimum):
    a, b = _polygons(ref), _polygons(pred)
    i, j = shp.STRtree(b).query(a)
    x, y = shp.area(a)[i], shp.area(b)[j]
    # Even complete containment cannot exceed the ratio of areas.
    keep = (np.minimum(x, y) > 0) & (np.minimum(x, y) >= minimum * np.maximum(x, y))
    i, j = i[keep], j[keep]
    inter = shp.area(shp.intersection(a[i], b[j]))
    return i, j, np.minimum(1., inter / (x[keep] + y[keep] - inter))


def _assign(edges, n, m, threshold):
    i, j, values = edges
    keep = values >= threshold
    i, j, values = i[keep], j[keep], values[keep]
    if not i.size:
        return []
    if np.bincount(i).max() == np.bincount(j).max() == 1:
        return sorted(zip(i.tolist(), j.tolist(), values.tolist()))
    # Each reference has its own dummy column. One extra real match
    # outweighs any possible change in the sum of IoUs.
    rows = np.arange(n)
    costs = csr_matrix((np.r_[2. - values, np.full(n, min(n, m) + 3.)],
                        (np.r_[i, rows], np.r_[j, m + rows])), shape=(n, m + n))
    r, c = min_weight_full_bipartite_matching(costs)
    selected = np.full(n, -1)
    selected[r] = c
    use = selected[i] == j
    return sorted(zip(i[use].tolist(), j[use].tolist(), values[use].tolist()))


def match(ref, pred, threshold=0.5):
    """Return sorted (reference index, prediction index, IoU) triples."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    return _assign(_edges(ref, pred, threshold), len(ref), len(pred), threshold)


def _metrics(n, m, tp50, tp75, mean):
    result = dict(reference_objects=n, predicted_objects=m)
    for level, tp in ((50, tp50), (75, tp75)):
        for key, value in (
            ("true_positive", tp), ("false_positive", m - tp),
            ("false_negative", n - tp), ("precision", tp / m if m else float(n == 0)),
            ("recall", tp / n if n else float(m == 0)),
            ("f1", 2 * tp / (n + m) if n + m else 1.),
        ):
            result[f"{key}_{level}"] = value
    result["mean_iou"] = mean
    return result


def score(ref, pred):
    """Score one page; mean IoU is over matches at 0.50."""
    n, m = len(ref), len(pred)
    edges = _edges(ref, pred, .5)
    pairs = _assign(edges, n, m, .5)
    strict = _assign(edges, n, m, .75)
    mean = sum(v for _, _, v in pairs) / len(pairs) if pairs else 0.
    return _metrics(n, m, len(pairs), len(strict), mean)


def aggregate(df):
    """Pool pages from one dataset, split and method."""
    n, m, tp, strict = (int(df[k].sum()) for k in (
        "reference_objects", "predicted_objects", "true_positive_50", "true_positive_75"))
    mean = float((df.mean_iou * df.true_positive_50).sum() / tp) if tp else 0.
    result = _metrics(n, m, tp, strict, mean)
    error = df.predicted_objects - df.reference_objects
    result.update(count_images=len(df), count_mae=float(error.abs().mean()) if len(df) else 0.,
                  count_rmse=float(np.sqrt((error ** 2).mean())) if len(df) else 0.,
                  count_bias=float(error.mean()) if len(df) else 0.)
    return result
