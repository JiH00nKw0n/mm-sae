from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mm_sae.config import Mapping
from mm_sae.mapping import statistics
from mm_sae.mapping.model import fit
from mm_sae.mapping.activation_regression import retain_positive_energy


@pytest.mark.parametrize("event", [False, True])
def test_directions_against_dense_training_pairs(monkeypatch, event):
    rng = np.random.default_rng(129)
    raw = {s: rng.integers(0, 4, (28, d)).astype(float) for s, d in (("image", 4), ("text", 6))}
    raw["image"][:, 0] = 0

    class Table:
        def __init__(self, _, side):
            self.values = raw[side]

        def __len__(self):
            return len(self.values)

        def __getitem__(self, indices):
            return self.values[indices]

        def close(self):
            pass

    monkeypatch.setattr(statistics, "ChunkedMatrix", Table)
    saes = SimpleNamespace(
        models={s: SimpleNamespace(config=SimpleNamespace(latent_size=x.shape[1])) for s, x in raw.items()},
        activations=lambda _, x: csr_matrix(x),
    )
    stats = statistics.fit_moments(None, saes, 5, events=event)

    def reference(src, dst):
        x, y = raw[src], raw[dst]
        z = (x - x.mean(0)) * stats[src + "_inv"]
        t = (y > 0).astype(float) if event else y
        t = t - t.mean(0)
        g = z.T @ z / len(x)
        w = np.linalg.solve(g + np.eye(len(g)) * g.diagonal().mean(), z.T @ t / len(x))
        v = (y - y.mean(0)) * stats[dst + "_inv"]
        var = v.var(0)
        native = np.divide((v * t).mean(0), var, out=np.zeros_like(var), where=var > 0)
        return w, np.diag(native)

    a, b = reference("image", "text")
    v, u = reference("text", "image")
    method = "activation_presence_regression" if event else "activation_magnitude_regression"
    for direction, left, right in [
        ("image_to_text", a, b),
        ("text_to_image", u, v),
        ("symmetric", np.column_stack((u, a)), np.column_stack((v, b))),
    ]:
        result, _ = fit(stats, Mapping(method=method, direction=direction), None, None, 5)
        np.testing.assert_allclose(result["image"], left, atol=1e-12)
        np.testing.assert_allclose(result["text"], right, atol=1e-12)


def test_retained_energy_counts_only_positive_coefficients_per_column():
    w = np.array([[3.0, -1.0], [2.0, 0.0], [1.0, -2.0], [-10.0, -3.0]])
    np.testing.assert_array_equal(
        retain_positive_energy(w, 0.7), [[3.0, 0.0], [2.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
