"""(A) reproduce the published LR/RF/GB numbers; (B) measure course overlap in the authors' released split."""
from data_and_features import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def models(seed):
    return {'LR': make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, class_weight='balanced', random_state=seed)),
            'RF': RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight='balanced', random_state=seed, n_jobs=-1),
            'GB': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed)}
def run(seed):
    tr, va, te = grouped_split(seed); X = lexical_features(tr); out = {}
    for n, m in models(seed).items():
        p = m.fit(X[tr], y[tr]).predict_proba(X)[:, 1]
        out[n] = evaluate(y[te], (p[te] >= pick_threshold(y[va], p[va])).astype(int))
    return out, (len(tr), len(va), len(te))
r, sizes = run(42); print('primary', sizes); print(pd.DataFrame(r).T.round(4))
R = pd.DataFrame([dict(seed=1000 + s, method=n, **v) for s in range(30) for n, v in run(1000 + s)[0].items()])
new = R.pivot(index='seed', columns='method', values='macro_f1')
old = pd.read_csv(V1_RESULTS / 'repeated_metrics.csv').pivot(index='seed', columns='method', values='macro_f1')[['GB', 'LR', 'RF']]
print('mean now\n', new.mean().round(4).to_dict(), '\nmean published\n', old.mean().round(4).to_dict())
print('max abs per-split difference', (new - old).abs().max().round(6).to_dict())

print('\n=== Overlap in the released UniSkill split (manual + synthetic) ===')
U = RAW
T, V, E_ = (pd.read_excel(U / f'{n}_public_m.xlsx') for n in ['traindf', 'validationdf', 'evaldf'])
print('train columns', list(T.columns)); print('eval columns', list(E_.columns))
print(T.data_source.value_counts(dropna=False).to_dict())
key = lambda s: s.fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip().str.casefold()
real, syn = T[T.data_source == 'real'], T[T.data_source != 'real']
res = {}
for nm, Q in [('test', E_), ('validation', V)]:
    for tn, A in [('manual_train', real), ('synthetic_train', syn)]:
        o = {'n': len(Q)}
        for c in ['course_title', 'matched_course_sentence', 'skill_label']:
            if c in Q and c in A:
                o[c] = int(key(Q[c]).isin(set(key(A[c])) - {''}).sum())
        if {'course_title', 'matched_course_sentence'} <= set(A.columns):
            o['title_or_sentence'] = int((key(Q.course_title).isin(set(key(A.course_title)) - {''}) |
                                          key(Q.matched_course_sentence).isin(set(key(A.matched_course_sentence)) - {''})).sum())
        res[f'{nm}_vs_{tn}'] = o
print(json.dumps(res, indent=1)); (OUT / 'released_split_overlap.json').write_text(json.dumps(res, indent=2))
