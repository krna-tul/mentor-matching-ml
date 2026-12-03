"""Shared data preparation, grouped splits, lexical features and metrics.

Identical to v1 notebook 4_model_comparison.ipynb so that the published numbers stay reproducible.
"""
from pathlib import Path
import hashlib, json, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

HERE = Path(__file__).resolve().parent          # v2_pipeline/
ROOT = HERE.parent                               # repository root
DATA = ROOT / 'data'                             # manual_records.csv, source_manifest.json
V1_RESULTS = ROOT / 'v1_notebooks' / 'results'   # version 1 outputs (read by step1)
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)  # version 2 outputs go here
# raw UniSkill .xlsx files (not committed): in the repository root or next to it
RAW = ROOT / 'uniskill_raw' if (ROOT / 'uniskill_raw').exists() else ROOT.parent / 'uniskill_raw'
manifest = json.loads((DATA / 'source_manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256((DATA / 'manual_records.csv').read_bytes()).hexdigest() == manifest['manual_csv_sha256']
raw = pd.read_csv(DATA / 'manual_records.csv')
TEXT_COLS = ['skill_label', 'skill_description', 'matched_course_sentence', 'course_title']

def clean(d):
    d = d.copy()
    for c in TEXT_COLS:
        d[c] = d[c].fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    return d

df = clean(raw).drop_duplicates(TEXT_COLS).reset_index(drop=True)
df['record_id'] = [f'R{i:04d}' for i in range(len(df))]
df['skill_text'] = df.skill_label + ' ' + df.skill_description
y = df.eval_all.astype(int).to_numpy()

parent = list(range(len(df)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for col in ['course_title', 'matched_course_sentence']:
    seen = {}
    for i, t in enumerate(df[col]):
        k = t.casefold()
        if k in seen: parent[find(seen[k])] = find(i)
        else: seen[k] = i
df['group'] = [find(i) for i in range(len(df))]
groups = df.group.to_numpy()

def grouped_split(seed):
    dev, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(df, groups=groups))
    a, b = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(dev, groups=groups[dev]))
    return dev[a], dev[b], test

def jaccard(a, b):
    a, b = set(re.findall(r'\b\w+\b', a.casefold())), set(re.findall(r'\b\w+\b', b.casefold()))
    return len(a & b) / len(a | b) if a | b else 0.0
JAC_S = np.array([jaccard(a, b) for a, b in zip(df.matched_course_sentence, df.skill_label)])
JAC_T = np.array([jaccard(a, b) for a, b in zip(df.course_title, df.skill_label)])

def lexical_features(tr):
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=20000, norm='l2')
    t = df.iloc[tr]
    vec.fit(pd.concat([t.course_title, t.matched_course_sentence, t.skill_text]).tolist())
    sk, ti, se = (vec.transform(df[c]) for c in ['skill_text', 'course_title', 'matched_course_sentence'])
    cs = np.asarray(se.multiply(sk).sum(1)).ravel(); ct = np.asarray(ti.multiply(sk).sum(1)).ravel()
    return np.column_stack([cs, ct, np.minimum(cs, ct), JAC_S, JAC_T])

THRESHOLDS = np.linspace(0.05, 0.95, 19)
def pick_threshold(yv, pv, grid=THRESHOLDS):
    sc = [(f1_score(yv, pv >= t, average='macro', zero_division=0), t) for t in grid]
    best = max(s for s, _ in sc)
    return min((t for s, t in sc if s == best), key=lambda t: (abs(t - 0.5), t))

def evaluate(yt, yp):
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, zero_division=0),
                recall=recall_score(yt, yp, zero_division=0), f1_match=f1_score(yt, yp, zero_division=0),
                macro_f1=f1_score(yt, yp, average='macro', zero_division=0))
