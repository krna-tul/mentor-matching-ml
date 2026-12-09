"""Compare the saved rankings with the department's 11 assignments (protocol §7-8). The only script that reads them."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from aitu_data import DATA_PATH, OUT

S = pd.read_csv(OUT / 'aitu_scores.csv')
GT = {p['mentee_id']: p['assigned_mentor_id'] for p in json.loads(DATA_PATH.read_text(encoding='utf-8'))['ground_truth_pairs']}
S['random'] = 0.0                     # constant score: every candidate tied -> exact random expectation
METHODS = {'random': 'Random', 'topic_overlap': 'Topic overlap', 'tfidf_uniskill': 'TF-IDF cosine (UniSkill vocab.)',
           'tfidf_aitu': 'TF-IDF cosine (AITU vocab.)*', 'minilm': 'MiniLM cosine', 'hybrid_lr': 'Hybrid LR', 'bert': 'BERT'}
METHODS = {k: v for k, v in METHODS.items() if k in S}
S['is_gt'] = [GT.get(a) == b for a, b in zip(S.mentee_id, S.mentor_id)]

def rank_stats(scores, gt_idx):
    """Exact expectations over uniform random tie-breaking. gt_idx None = true mentor filtered out (a miss)."""
    if gt_idx is None: return dict(p1=0.0, hr3=0.0, rr=0.0, rank=np.nan)
    s = np.round(scores, 12); g = int((s > s[gt_idx]).sum()); k = int((s == s[gt_idx]).sum()) - 1
    r = np.arange(g + 1, g + k + 2)
    return dict(p1=float(np.mean(r == 1)), hr3=float(np.mean(r <= 3)), rr=float(np.mean(1 / r)), rank=float(r.mean()))

def per_mentee(flag):
    rows = []
    for mt, grp in S[S[flag]].groupby('mentee_id'):
        gi = np.flatnonzero(grp.is_gt.values); gi = int(gi[0]) if len(gi) else None
        for meth, name in METHODS.items():
            rows.append(dict(mentee_id=mt, method=name, n_candidates=len(grp), **rank_stats(grp[meth].values, gi)))
    return pd.DataFrame(rows)

def summarise(R, B=10000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for name in METHODS.values():
        r = R[R.method == name].sort_values('mentee_id'); n = len(r); idx = rng.integers(0, n, (B, n))
        row = dict(method=name, n_mentees=n)
        for m, lab in [('p1', 'P@1'), ('hr3', 'HR@3'), ('rr', 'MRR')]:
            v = r[m].values; bs = v[idx].mean(1)
            row[lab] = v.mean(); row[lab + '_lo'], row[lab + '_hi'] = np.percentile(bs, [2.5, 97.5])
        row['mean_rank'] = r['rank'].mean(); out.append(row)
    return pd.DataFrame(out)

def assignment(flag, meth, runs, seed=0):
    rng = np.random.default_rng(seed); D = S[S[flag]]
    mentees = sorted(D.mentee_id.unique()); caps = D.drop_duplicates('mentor_id').set_index('mentor_id').max_mentees
    slots = [m for m in caps.index for _ in range(int(caps[m]))]
    base = np.full((len(mentees), len(slots)), -1e6)
    lut = {(a, b): v for a, b, v in zip(D.mentee_id, D.mentor_id, D[meth])}
    hits = []
    for _ in range(runs):
        M = base.copy()
        noise = rng.random(len(D)) if meth == 'random' else rng.random(len(D)) * 1e-9
        nz = dict(zip(zip(D.mentee_id, D.mentor_id), noise))
        for i, a in enumerate(mentees):
            for j, b in enumerate(slots):
                if (a, b) in lut: M[i, j] = lut[(a, b)] + nz[(a, b)]
        ri, ci = linear_sum_assignment(M, maximize=True)
        assert (M[ri, ci] > -1e5).all(), 'infeasible assignment'
        hits.append(np.mean([GT[mentees[i]] == slots[j] for i, j in zip(ri, ci)]))
    return float(np.mean(hits))

if __name__ == '__main__':
    audit = pd.DataFrame([dict(mentee_id=a, assigned_mentor_id=b,
                               candidates_school=int(S[(S.mentee_id == a) & S.pass_school].shape[0]),
                               candidates_all_filters=int(S[(S.mentee_id == a) & S.pass_all].shape[0]),
                               true_mentor_passes_school=bool(S[(S.mentee_id == a) & (S.mentor_id == b)].pass_school.any()),
                               true_mentor_passes_all=bool(S[(S.mentee_id == a) & (S.mentor_id == b)].pass_all.any()))
                          for a, b in sorted(GT.items())])
    audit.to_csv(OUT / 'aitu_filter_audit.csv', index=False); print(audit.to_string(index=False))
    res = {}
    for flag, tag in [('pass_all', 'all_filters'), ('pass_school', 'school_only')]:
        R = per_mentee(flag); R.to_csv(OUT / f'aitu_per_mentee_{tag}.csv', index=False)
        T = summarise(R); T['assignment_agreement'] = [assignment(flag, k, 1000 if k == 'random' else 200) for k in METHODS]
        T.to_csv(OUT / f'aitu_metrics_{tag}.csv', index=False); res[tag] = T
        print(f'\n=== {tag} ===')
        print(T[['method', 'P@1', 'HR@3', 'MRR', 'MRR_lo', 'MRR_hi', 'mean_rank', 'assignment_agreement']].round(3).to_string(index=False))
        print(R.pivot(index='mentee_id', columns='method', values='rank')[list(METHODS.values())].round(1).to_string())
