"""Statistics for protocol v2. Safe to rerun; BERT parts are added when its result files exist."""
import warnings; warnings.filterwarnings('ignore')
from data_and_features import *
from step3_classical_models import space, tune_fit, SEM
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import average_precision_score
R = pd.read_csv(OUT / 'classical.csv'); G = R[R['mode'] == 'grouped']; res = {}
W = G.pivot(index='seed', columns='method', values='macro_f1')
ratio = (G.drop_duplicates('seed').n_test / G.drop_duplicates('seed').n_train).mean()

def corrected(d, r=ratio):
    """Nadeau-Bengio corrected resampled t-test on paired split differences."""
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1 / n + r) * d.var(ddof=1)); t = d.mean() / se
    h = stats.t.ppf(0.975, n - 1) * se
    return dict(n=n, diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h, t=t, p=2 * stats.t.sf(abs(t), n - 1), wins=int((d > 0).sum()))
def family(pairs, W, r=ratio):
    o = {f'{a} - {b}': corrected(W[a] - W[b], r) for a, b in pairs}
    ks = sorted(o, key=lambda k: o[k]['p']); run = 0
    for i, k in enumerate(ks): run = max(run, min(1, (len(ks) - i) * o[k]['p'])); o[k]['p_holm'] = run
    return o
res['ratio_test_train'] = ratio
res['F1'] = family([('LR-lex', 'RF-lex'), ('LR-lex', 'GB-lex'), ('RF-lex', 'GB-lex')], W)
res['F2'] = family([(f'{m}-hyb', f'{m}-lex') for m in ['LR', 'RF', 'GB']], W)
res['summary30'] = {m: {k: [float(v.mean()), float(v.std())] for k, v in d[['macro_f1', 'ap', 'precision', 'recall']].items()} for m, d in G.groupby('method')}
res['split_design_30'] = {m: float(R[(R.method == m) & (R['mode'] == 'random')].macro_f1.mean() - d.macro_f1.mean()) for m, d in G.groupby('method')}

# BERT (10 splits)
f = {k: OUT / f'bert_{k}.csv' for k in ['grouped_manual', 'grouped_synthetic', 'random_manual']}
if f['grouped_manual'].exists():
    B = pd.read_csv(f['grouped_manual']).set_index('seed'); W10 = W.loc[W.index.intersection(B.index)].copy(); W10['BERT'] = B.macro_f1
    pairs = [('BERT', 'LR-hyb')]
    if f['grouped_synthetic'].exists():
        S = pd.read_csv(f['grouped_synthetic']).set_index('seed'); W10 = W10.loc[W10.index.intersection(S.index)]; W10['BERT+syn'] = S.macro_f1
        pairs.append(('BERT+syn', 'BERT'))
    if len(W10) > 1:
        # ratio of the splits used here; synthetic pairs are not counted as training data (larger ratio, wider interval)
        g10 = G[G.seed.isin(W10.index)].drop_duplicates('seed'); res['ratio10'] = float((g10.n_test / g10.n_train).mean())
        res['F3'] = family(pairs, W10, res['ratio10']); res['summary10'] = {m: [float(W10[m].mean()), float(W10[m].std())] for m in W10}
        res['seeds10'] = list(map(int, W10.index))
        for nm, k in [('BERT', 'grouped_manual'), ('BERT+syn', 'grouped_synthetic')]:
            if f[k].exists():
                q = pd.read_csv(f[k]); q = q[q.seed.isin(W10.index)]
                res.setdefault('bert_other', {})[nm] = {c: [float(q[c].mean()), float(q[c].std())] for c in ['ap', 'precision', 'recall']}
        if f['random_manual'].exists():
            Q = pd.read_csv(f['random_manual']); s = Q[Q.seed.isin(B.index)].seed
            rr = R[(R['mode'] == 'random') & R.seed.isin(s)].groupby('method').macro_f1.mean(); gg = G[G.seed.isin(s)].groupby('method').macro_f1.mean()
            res['split_design_10'] = {**{m: float(rr[m] - gg[m]) for m in gg.index}, 'BERT': float(Q.set_index('seed').loc[s].macro_f1.mean() - B.loc[s].macro_f1.mean()), 'n': int(len(s))}
            res['bert_random'] = {c: [float(Q[c].mean()), float(Q[c].std())] for c in ['macro_f1', 'ap', 'precision', 'recall']}

# ---- error hypotheses and ranking on the 880 pairs outside the v1 primary test set
_, _, te42 = grouped_split(42); keep = np.setdiff1d(np.arange(len(df)), te42)
assert not set(groups[te42]) & set(groups[keep]); res['confirm_n'] = int(len(keep))
P = {'lex': np.zeros(len(df)), 'hyb': np.zeros(len(df))}; D = {k: np.zeros(len(df), int) for k in P}
for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(keep, y[keep], groups[keep]):
    tv, te = keep[tr_], keep[te_]
    a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(tv, y[tv], groups[tv])); tr, va = tv[a], tv[b]
    L = lexical_features(tr)
    for k, X in [('lex', L), ('hyb', np.column_stack([L, SEM]))]:
        est, grid = space(0)['LR']; m, _ = tune_fit('LR', est, grid, X, tr, 0); p = m.predict_proba(X)[:, 1]
        P[k][te] = p[te]; D[k][te] = (p[te] >= pick_threshold(y[va], p[va])).astype(int)
words = lambda s: {w for w in re.findall(r'\b[a-z][a-z\-\+#]*\b', s.casefold()) if w not in ENGLISH_STOP_WORDS}
zero = np.array([not (words(a) & words(b)) for a, b in zip(df.skill_text, df.course_title + ' ' + df.matched_course_sentence)])
part = (df.eval_all_tit != df.eval_all_sen).to_numpy()
rng = np.random.default_rng(0); ug = np.unique(groups[keep]); idx_by = {g: keep[groups[keep] == g] for g in ug}
def boot(fn, n=2000):
    v = []
    for _ in range(n):
        s = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
        x = fn(s)
        if np.isfinite(x): v.append(x)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def rec(s, k, z): q = s[(y[s] == 1) & (zero[s] == z)]; return D[k][q].mean() if len(q) else np.nan
res['E1'] = {}
for z, nm in [(True, 'no_shared_words'), (False, 'some_shared_words')]:
    q = keep[(y[keep] == 1) & (zero[keep] == z)]
    b01, b10 = int(((D['lex'][q] == 0) & (D['hyb'][q] == 1)).sum()), int(((D['lex'][q] == 1) & (D['hyb'][q] == 0)).sum())
    res['E1'][nm] = dict(n=len(q), recall_lex=rec(keep, 'lex', z), recall_hyb=rec(keep, 'hyb', z), gain=rec(keep, 'hyb', z) - rec(keep, 'lex', z),
                         ci=boot(lambda s: rec(s, 'hyb', z) - rec(s, 'lex', z)), only_hyb=b01, only_lex=b10)
res['E2'] = {}
for k in P:
    def gap(s):
        n = s[y[s] == 0]; fp = D[k][n] == 1
        return part[n][fp].mean() - part[n][~fp].mean() if fp.any() and (~fp).any() else np.nan
    n = keep[y[keep] == 0]; fp = D[k][n] == 1
    res['E2'][k] = dict(n_neg=len(n), n_FP=int(fp.sum()), partial_FP=part[n][fp].mean(), partial_TN=part[n][~fp].mean(), gap=gap(keep), ci=boot(gap))
res['oof'] = {k: evaluate(y[keep], D[k][keep]) for k in P}
# ranking: MAP per competency (annotated candidates only); random = expected AP by simulation
K = df.iloc[keep].assign(i=keep); sk = [g.i.to_numpy() for _, g in K.groupby('skill_label') if 0 < g.eval_all.sum() < len(g)]
res['rank'] = dict(n_skills=len(sk), n_pairs=int(sum(map(len, sk))), **{k: float(np.mean([average_precision_score(y[s], P[k][s]) for s in sk])) for k in P},
                   random=float(np.mean([np.mean([average_precision_score(y[s], rng.random(len(s))) for _ in range(300)]) for s in sk])))
dm = np.array([average_precision_score(y[s], P['hyb'][s]) - average_precision_score(y[s], P['lex'][s]) for s in sk])
res['rank']['gain_ci'] = [float(x) for x in np.percentile([rng.choice(dm, len(dm)).mean() for _ in range(5000)], [2.5, 97.5])]
json.dump(res, open(OUT / 'analysis.json', 'w'), indent=1, default=float)
pd.DataFrame(dict(record_id=df.record_id[keep], y=y[keep], lex=D['lex'][keep], hyb=D['hyb'][keep], zero_overlap=zero[keep], partial=part[keep])).to_csv(OUT / 'confirm_oof.csv', index=False)
if __name__ == '__main__':
    print(json.dumps({k: v for k, v in res.items() if k != 'summary30'}, indent=1, default=lambda x: round(float(x), 4)))
