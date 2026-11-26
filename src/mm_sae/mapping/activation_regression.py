"""Ridge readouts trained on paired SAE activation magnitudes or occurrence indicators."""

import numpy as np
from scipy.linalg import solve


def retain_positive_energy(weights, fraction):
    """Keep the shortest descending positive prefix reaching the requested squared mass."""
    result = np.zeros_like(weights)
    for j, column in enumerate(weights.T):
        ids = np.flatnonzero(column > 0)
        if ids.size:
            ids = ids[np.argsort(-column[ids], kind="stable")]
            mass = np.cumsum(column[ids].astype(np.float64) ** 2)
            keep = ids[: np.searchsorted(mass, fraction * mass[-1]) + 1]
            result[keep, j] = column[keep]
    return result


def fit_regression(stats, cfg):
    event = cfg.method == "activation_presence_regression"
    arrays = {f"{s}_{k}": stats[f"{s}_{k}"] for s in ("image", "text") for k in ("mean", "inv")}
    meta = {"method": cfg.method, "direction": cfg.direction}

    def direction(reverse):
        source, target = ("text", "image") if reverse else ("image", "text")
        cov, target_cov = (stats["yy"], stats["xx"]) if reverse else (stats["xx"], stats["yy"])
        if event:
            cross = stats[f"{source}_to_{target}_event"]
            diag = target_cov.diagonal()
            scale = np.divide(stats[target + "_event_diag"], diag, out=np.zeros_like(diag), where=diag > 0)
        else:
            inv = arrays[target + "_inv"]
            scale = np.divide(1, inv, out=np.zeros_like(inv), where=inv > 0)
            cross = (stats["xy"].T if reverse else stats["xy"]) * scale
        strength = cov.diagonal().mean()
        meta[source + "_ridge"] = float(strength)
        if strength:
            gram = cov.copy()
            gram.flat[:: len(gram) + 1] += strength
            weights = solve(gram, cross, assume_a="pos")
        else:
            weights = np.zeros_like(cross)
        return weights, np.diag(scale)

    if cfg.direction != "text_to_image":
        image, text = direction(False)
    if cfg.direction != "image_to_text":
        reverse, native = direction(True)
        if cfg.direction == "symmetric":
            image, text = np.column_stack((native, image)), np.column_stack((reverse, text))
        else:
            image, text = native, reverse
    for side, matrix in (("image", image), ("text", text)):
        arrays[side] = retain_positive_energy(matrix, cfg.positive_energy) if cfg.positive_energy else matrix
    meta["output_width"] = image.shape[1]
    return arrays, meta
