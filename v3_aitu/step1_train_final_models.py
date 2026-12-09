"""Train the final Hybrid LR and BERT on UniSkill only (protocol §6) and save them. No AITU data is read here.

usage: python step1_train_final_models.py [lr|bert|all]
"""
import sys, time, random, copy, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'v2_pipeline'))
from data_and_features import *          # UniSkill df, y, groups, jaccard, JAC_S, JAC_T (hash-checked)
from step2_embeddings import semantic_features
import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

MODELS = Path(__file__).resolve().parent / 'models'; MODELS.mkdir(exist_ok=True)
SEED = 1000

def fit_vectorizer(texts_frame):
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=20000, norm='l2')
    vec.fit(pd.concat([texts_frame.course_title, texts_frame.matched_course_sentence, texts_frame.skill_text]).tolist())
    return vec

def lexical(vec, d, jac_s=None, jac_t=None):
    """The 5 lexical features of v2 for any frame with UniSkill-schema columns."""
    sk, ti, se = (vec.transform(d[c]) for c in ['skill_text', 'course_title', 'matched_course_sentence'])
    cs = np.asarray(se.multiply(sk).sum(1)).ravel(); ct = np.asarray(ti.multiply(sk).sum(1)).ravel()
    if jac_s is None:
        jac_s = np.array([jaccard(a, b) for a, b in zip(d.matched_course_sentence, d.skill_label)])
        jac_t = np.array([jaccard(a, b) for a, b in zip(d.course_title, d.skill_label)])
    return np.column_stack([cs, ct, np.minimum(cs, ct), jac_s, jac_t])

def train_lr():
    vec = fit_vectorizer(df); X = np.column_stack([lexical(vec, df, JAC_S, JAC_T), semantic_features()])
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X, y, groups)); best = (-1, None)
    for C in [0.01, 0.1, 1, 10]:
        s = np.mean([average_precision_score(y[b], clone(est).set_params(logisticregression__C=C).fit(X[a], y[a]).predict_proba(X[b])[:, 1]) for a, b in folds])
        print(f'  C={C}: CV AP {s:.3f}')
        if s > best[0] + 1e-12: best = (s, C)
    model = clone(est).set_params(logisticregression__C=best[1]).fit(X, y)
    joblib.dump(dict(vectorizer=vec, model=model, C=best[1], cv_ap=best[0], n_train=len(y)), MODELS / 'hybrid_lr.joblib')
    coef = model.named_steps['logisticregression'].coef_.ravel()
    names = ['tfidf_sent', 'tfidf_title', 'tfidf_min', 'jac_sent', 'jac_title', 'minilm_sent', 'minilm_title', 'minilm_min']
    print('Hybrid LR saved, C =', best[1], 'CV AP %.3f' % best[0]); print(dict(zip(names, coef.round(3))))

def train_bert():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    NAME, MAXLEN, BS, LR, EPOCHS = 'bert-base-uncased', 192, 16, 2e-5, 5
    tok = AutoTokenizer.from_pretrained(NAME)
    ENC = tok(('title: ' + df.course_title + ' sentence: ' + df.matched_course_sentence).tolist(),
              ('skill: ' + df.skill_label + ' description: ' + df.skill_description).tolist(), truncation='longest_first', max_length=MAXLEN)
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=groups))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    batch = lambda idx: {k: v.to(dev) for k, v in tok.pad({k: [ENC[k][i] for i in idx] for k in ENC.keys()}, return_tensors='pt').items()}
    m = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)
    w = torch.tensor(len(tr) / (2 * np.bincount(y[tr])), dtype=torch.float32, device=dev)
    lossf = torch.nn.CrossEntropyLoss(weight=w); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(tr) / BS)); sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(SEED); best = (-1, None, None)
    for ep in range(EPOCHS):
        t0 = time.time(); m.train(); order = tr[rng.permutation(len(tr))]
        for i in range(0, len(order), BS):
            b = order[i:i+BS]; loss = lossf(m(**batch(b)).logits.float(), torch.tensor(y[b], device=dev))
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
        m.eval(); pv = []
        with torch.no_grad():
            for i in range(0, len(va), 64): pv.append(torch.softmax(m(**batch(va[i:i+64])).logits.float(), 1)[:, 1].cpu().numpy())
        ap = average_precision_score(y[va], np.concatenate(pv)); print(f'  epoch {ep+1}: val AP {ap:.3f}  {time.time()-t0:.0f}s', flush=True)
        if ap > best[0]: best = (ap, ep + 1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[2]); out = MODELS / 'bert_final'
    m.save_pretrained(out); tok.save_pretrained(out)
    (out / 'training_info.json').write_text(json.dumps(dict(best_epoch=best[1], val_ap=best[0], n_train=len(tr), n_val=len(va), seed=SEED), indent=2))
    print('BERT saved, best epoch', best[1], 'val AP %.3f' % best[0])

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('lr', 'all'): train_lr()
    if what in ('bert', 'all'): train_bert()
