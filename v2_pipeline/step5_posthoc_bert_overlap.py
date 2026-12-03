"""Post hoc check (Protocol v2, Amendment 2): BERT on random splits, by course-text overlap with the training part."""
from data_and_features import *
from splits import get_split
from sklearn.metrics import f1_score, recall_score, precision_score
P = pd.read_csv(OUT / 'bert_random_manual_preds.csv'); rows = []
T, C = df.course_title.str.casefold(), df.matched_course_sentence.str.casefold()
for s, q in P.groupby('seed'):
    tr, va, te = get_split('random', s)
    assert list(q.record_id) == list(df.record_id.iloc[te])
    a, b = set(T.iloc[tr]) - {''}, set(C.iloc[tr]) - {''}
    rows.append(q.assign(shared=[(T.iloc[i] in a) or (C.iloc[i] in b) for i in te]))
Q = pd.concat(rows); res = {'n_splits': int(Q.seed.nunique()), 'share_overlapping': float(Q.shared.mean())}
for nm, q in [('all', Q), ('shared', Q[Q.shared]), ('not_shared', Q[~Q.shared])]:
    res[nm] = dict(n=int(len(q)), positive_rate=float(q.y.mean()), macro_f1=float(f1_score(q.y, q.pred, average='macro')),
                   precision=float(precision_score(q.y, q.pred)), recall=float(recall_score(q.y, q.pred)))
json.dump(res, open(OUT / 'posthoc_bert_overlap.json', 'w'), indent=1); print(json.dumps(res, indent=1))
