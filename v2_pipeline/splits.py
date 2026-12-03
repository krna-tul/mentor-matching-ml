from data_and_features import *
def get_split(mode, seed):
    """Grouped split, or a random record-level split with exactly the same part sizes."""
    tr, va, te = grouped_split(seed)
    if mode == 'grouped': return tr, va, te
    p = np.random.default_rng(seed).permutation(len(df))
    return np.sort(p[:len(tr)]), np.sort(p[len(tr):len(tr)+len(va)]), np.sort(p[len(tr)+len(va):])
