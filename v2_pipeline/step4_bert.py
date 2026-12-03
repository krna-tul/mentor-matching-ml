"""Fine-tune bert-base-uncased on one or more splits. Usage: step4_bert.py MODE(grouped|random) DATA(manual|synthetic) SEED_FROM SEED_TO"""
import os, sys, time, random
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from data_and_features import *
from splits import get_split
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import average_precision_score
MODE, DATA, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
NAME, MAXLEN, BS, LR = 'bert-base-uncased', 192, 16, 2e-5
EPOCHS = 5 if DATA == 'manual' else 3
tok = AutoTokenizer.from_pretrained(NAME)

def enc(d):
    a = ('title: ' + d.course_title + ' sentence: ' + d.matched_course_sentence).tolist()
    b = ('skill: ' + d.skill_label + ' description: ' + d.skill_description).tolist()
    return tok(a, b, truncation='longest_first', max_length=MAXLEN)
ENC = enc(df)
if DATA == 'synthetic':
    T = pd.read_excel(RAW / 'traindf_public_m.xlsx')
    syn = clean(T[T.data_source == 'synthetic'].reset_index(drop=True))
    for c in ['course_title', 'matched_course_sentence']:      # no course text may be shared with manual data
        assert not (set(syn[c].str.casefold()) - {''}) & set(df[c].str.casefold()), c
    SE, sy = enc(syn), syn.eval_all.astype(int).to_numpy()

def batch(e, idx):
    return {k: v.to(dev) for k, v in tok.pad({k: [e[k][i] for i in idx] for k in e.keys()}, return_tensors='pt').items()}
def predict(m, idx):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            out.append(torch.softmax(m(**batch(ENC, idx[i:i+64])).logits.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def run(seed):
    tr, va, te = get_split(MODE, seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)
    items = [(0, i) for i in tr] + ([(1, i) for i in range(len(sy))] if DATA == 'synthetic' else [])
    lab = np.array([y[i] if s == 0 else sy[i] for s, i in items])
    w = torch.tensor(len(lab) / (2 * np.bincount(lab)), dtype=torch.float32, device=dev)   # balanced, as for LR/RF/GB
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(items) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(seed); best = (-1, None, None, None)
    for ep in range(EPOCHS):
        m.train(); order = rng.permutation(len(items))
        for i in range(0, len(order), BS):
            b = [items[j] for j in order[i:i+BS]]
            feats = {k: [(ENC if s == 0 else SE)[k][q] for s, q in b] for k in ENC.keys()}
            x = {k: v.to(dev) for k, v in tok.pad(feats, return_tensors='pt').items()}
            yy = torch.tensor([y[q] if s == 0 else sy[q] for s, q in b], device=dev)
            loss = lossf(m(**x).logits.float(), yy); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
        pv = predict(m, va); ap = average_precision_score(y[va], pv)
        if ap > best[0]: best = (ap, ep + 1, pv, predict(m, te))
    ap_val, ep, pv, pt = best; t = pick_threshold(y[va], pv)
    return dict(evaluate(y[te], (pt >= t).astype(int)), ap=average_precision_score(y[te], pt), threshold=t, epoch=ep), te, pt, t

if __name__ == '__main__':
    out = OUT / f'bert_{MODE}_{DATA}.csv'
    done = set(pd.read_csv(out).seed) if out.exists() else set()
    for s in range(A, B):
        if s in done: continue
        t0 = time.time(); r, te, pt, t = run(s)
        row = pd.DataFrame([dict(seed=s, mode=MODE, method='BERT' if DATA == 'manual' else 'BERT+syn', **r)])
        row.to_csv(out, mode='a', header=not out.exists(), index=False)
        pd.DataFrame(dict(seed=s, record_id=df.record_id.iloc[te].values, y=y[te], prob=pt, pred=(pt >= t).astype(int))).to_csv(
            OUT / f'bert_{MODE}_{DATA}_preds.csv', mode='a', header=not (OUT / f'bert_{MODE}_{DATA}_preds.csv').exists(), index=False)
        print(MODE, DATA, s, 'F1 %.3f AP %.3f epoch %d  %.0fs' % (r['macro_f1'], r['ap'], r['epoch'], time.time() - t0), flush=True)
        if dev == 'mps': torch.mps.empty_cache()
