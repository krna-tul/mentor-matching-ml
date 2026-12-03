"""Tuned LR / RF / GB on lexical and hybrid features plus three baselines, grouped and random splits."""
import sys, time
from data_and_features import *
from splits import get_split
from step2_embeddings import semantic_features
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
SEM = semantic_features()

def space(seed):
    return {
     'LR': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
            {'logisticregression__C': [0.01, 0.1, 1, 10]}),
     'RF': (RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=1),
            {'min_samples_leaf': [2, 5, 10, 20], 'max_depth': [None, 5]}),
     'GB': (GradientBoostingClassifier(learning_rate=0.05, subsample=0.8, random_state=seed),
            {'n_estimators': [50, 100, 200], 'max_depth': [1, 2, 3]})}

def fit(name, est, X, t):
    kw = {'sample_weight': compute_sample_weight('balanced', t)} if name == 'GB' else {}
    return est.fit(X, t, **kw)

def tune_fit(name, est, grid, X, tr, seed, grouped=True):
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed) if grouped else StratifiedKFold(3, shuffle=True, random_state=seed)
    folds = list(cv.split(tr, y[tr], groups[tr] if grouped else None)); best = (-1, None)
    for p in ParameterGrid(grid):
        s = np.mean([average_precision_score(y[tr[b]], fit(name, clone(est).set_params(**p), X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])[:, 1]) for a, b in folds])
        if s > best[0] + 1e-12: best = (s, p)
    return fit(name, clone(est).set_params(**best[1]), X[tr], y[tr]), best[1]

def one(mode, seed):
    tr, va, te = get_split(mode, seed); L = lexical_features(tr); H = np.column_stack([L, SEM]); rows, preds = [], []
    def add(method, s, grid=THRESHOLDS, params=''):
        t = pick_threshold(y[va], s[va], grid); pr = (s[te] >= t).astype(int)
        rows.append(dict(seed=seed, mode=mode, method=method, n_train=len(tr), n_test=len(te), **evaluate(y[te], pr),
                         ap=average_precision_score(y[te], s[te]), threshold=t, params=str(params)))
    q = lambda c: np.unique(np.quantile(c[tr], np.linspace(0, 1, 101)))
    maj = np.full(len(df), float(np.bincount(y[tr]).argmax()))
    rows.append(dict(seed=seed, mode=mode, method='Majority', n_train=len(tr), n_test=len(te), **evaluate(y[te], maj[te].astype(int)),
                     ap=y[te].mean(), threshold=np.nan, params=''))
    add('TF-IDF cosine', L[:, 2], q(L[:, 2])); add('MiniLM cosine', SEM[:, 2], q(SEM[:, 2]))
    for fs, X in [('lex', L), ('hyb', H)]:
        for n, (est, grid) in space(seed).items():
            m, p = tune_fit(n, est, grid, X, tr, seed, mode == 'grouped'); add(f'{n}-{fs}', m.predict_proba(X)[:, 1], params=p)
    return rows

if __name__ == '__main__':
    t0 = time.time()
    res = Parallel(n_jobs=6)(delayed(one)(m, s) for m in ['grouped', 'random'] for s in range(1000, 1030))
    R = pd.DataFrame([r for rr in res for r in rr]); R.to_csv(OUT / 'classical.csv', index=False)
    print('seconds', round(time.time() - t0))
    print(R.groupby(['mode', 'method'])[['macro_f1', 'ap', 'precision', 'recall']].agg(['mean', 'std']).round(3).to_string())
