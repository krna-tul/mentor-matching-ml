"""Score every same-school mentee x mentor pair with all methods (protocol §6).

Does NOT read the department's assignments. Output: results/aitu_scores.csv
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'v2_pipeline'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib
from aitu_data import pair_table, OUT, MODELS
from step1_train_final_models import lexical, fit_vectorizer

P = pair_table()
print(f'{len(P)} same-school pairs, {P.mentee_id.nunique()} mentees; candidates after all filters per mentee:',
      P[P.pass_all].groupby('mentee_id').size().to_dict())

# 2. topic overlap (Jaccard of canonical topic sets)
P['topic_overlap'] = [len(a & b) / len(a | b) if a | b else 0.0 for a, b in zip(P.mentee_topics, P.mentor_topics)]

# 3. TF-IDF cosine, vectoriser fitted on UniSkill (as in v2) and, secondary, on the AITU texts themselves
lr = joblib.load(MODELS / 'hybrid_lr.joblib')
L = lexical(lr['vectorizer'], P); P['tfidf_uniskill'] = L[:, 2]
P['tfidf_aitu'] = lexical(fit_vectorizer(P.drop_duplicates(['mentee_id']).pipe(lambda a: pd.concat([a, P.drop_duplicates(['mentor_id'])]))), P)[:, 2]

# 4. MiniLM cosine (frozen)
from sentence_transformers import SentenceTransformer
st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
e = {c: st.encode(P[c].tolist(), normalize_embeddings=True, batch_size=32) for c in ['skill_text', 'course_title', 'matched_course_sentence']}
s = (e['skill_text'] * e['matched_course_sentence']).sum(1); t = (e['skill_text'] * e['course_title']).sum(1)
SEM = np.column_stack([s, t, np.minimum(s, t)]); P['minilm'] = SEM[:, 2]

# 5. Hybrid LR (trained on UniSkill only)
P['hybrid_lr'] = lr['model'].predict_proba(np.column_stack([L, SEM]))[:, 1]
print('lexical features on AITU (mean):', L.mean(0).round(3), '| MiniLM features (mean):', SEM.mean(0).round(3))

# 6. BERT (trained on UniSkill only)
bert_dir = MODELS / 'bert_final'
if bert_dir.exists():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(bert_dir); m = AutoModelForSequenceClassification.from_pretrained(bert_dir).eval()
    enc = tok(('title: ' + P.course_title + ' sentence: ' + P.matched_course_sentence).tolist(),
              ('skill: ' + P.skill_label + ' description: ' + P.skill_description).tolist(),
              truncation='longest_first', max_length=192, padding=True, return_tensors='pt')
    with torch.no_grad(): P['bert'] = torch.softmax(m(**enc).logits.float(), 1)[:, 1].numpy()
    print('BERT truncated pairs:', int((enc['attention_mask'].sum(1) >= 192).sum()), 'of', len(P))
else:
    print('BERT model not found yet; run step1_train_final_models.py bert')

cols = ['mentee_id', 'mentor_id', 'max_mentees', 'pass_all', 'pass_school', 'topic_overlap', 'tfidf_uniskill', 'tfidf_aitu', 'minilm', 'hybrid_lr'] + (['bert'] if 'bert' in P else [])
P[cols].to_csv(OUT / 'aitu_scores.csv', index=False)
print('saved', OUT / 'aitu_scores.csv')
