"""MiniLM sentence embeddings (frozen, so no training text is involved) and three cosine features."""
from data_and_features import *
F = OUT / 'minilm_features.npy'
def semantic_features():
    if F.exists(): return np.load(F)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    e = {c: m.encode(df[c].tolist(), normalize_embeddings=True, batch_size=64) for c in ['skill_text', 'course_title', 'matched_course_sentence']}
    s = (e['skill_text'] * e['matched_course_sentence']).sum(1); t = (e['skill_text'] * e['course_title']).sum(1)
    X = np.column_stack([s, t, np.minimum(s, t)]); np.save(F, X); return X
if __name__ == '__main__':
    X = semantic_features(); print(X.shape, X.mean(0).round(3))
