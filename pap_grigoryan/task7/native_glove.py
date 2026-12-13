"""Optional GloVe objective implementation for modern Python (Numba AdaGrad)."""
from collections import Counter
import numpy as np
from numba import njit


@njit
def epoch_step(w, c, bw, bc, aw, ac, abw, abc, rows, cols, values, order, lr):
    loss = 0.0
    for k in order:
        i, j, x = rows[k], cols[k], values[k]
        weight = min((x / 100.0) ** 0.75, 1.0)
        error = np.dot(w[i], c[j]) + bw[i] + bc[j] - np.log(x)
        loss += weight * error * error
        delta = 2.0 * weight * error
        for d in range(w.shape[1]):
            gw = delta * c[j, d]
            gc = delta * w[i, d]
            w[i, d] -= lr * gw / np.sqrt(aw[i, d])
            c[j, d] -= lr * gc / np.sqrt(ac[j, d])
            aw[i, d] += gw * gw
            ac[j, d] += gc * gc
        bw[i] -= lr * delta / np.sqrt(abw[i])
        bc[j] -= lr * delta / np.sqrt(abc[j])
        abw[i] += delta * delta
        abc[j] += delta * delta
    return loss / len(order)


def fit_glove(sentences, size, window, epochs, lr, seed):
    words = list(dict.fromkeys(w for s in sentences for w in s))
    ids = {w: i for i, w in enumerate(words)}
    pairs = Counter()
    for sentence in sentences:
        indexes = [ids[w] for w in sentence]
        for i, a in enumerate(indexes):
            for j in range(max(0, i - window), i):
                b = indexes[j]
                weight = 1.0 / (i - j)
                pairs[a, b] += weight
                pairs[b, a] += weight
    if not pairs:
        raise ValueError('No co-occurrences in training corpus.')
    n = len(pairs)
    rows = np.fromiter((p[0] for p in pairs), dtype=np.int32, count=n)
    cols = np.fromiter((p[1] for p in pairs), dtype=np.int32, count=n)
    values = np.fromiter(pairs.values(), dtype=np.float64, count=n)
    del pairs
    rng = np.random.default_rng(seed)
    shape = (len(words), size)
    w = rng.uniform(-0.5 / size, 0.5 / size, shape)
    c = rng.uniform(-0.5 / size, 0.5 / size, shape)
    bw = np.zeros(len(words)); bc = np.zeros(len(words))
    aw = np.ones(shape); ac = np.ones(shape)
    abw = np.ones(len(words)); abc = np.ones(len(words))
    for epoch in range(epochs):
        loss = epoch_step(w, c, bw, bc, aw, ac, abw, abc, rows, cols,
                          values, rng.permutation(n), lr)
        print(f'GloVe epoch {epoch + 1}/{epochs}: weighted loss = {loss:.6f}', flush=True)
    return words, (w + c).astype(np.float32)
