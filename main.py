import pandas as pd
import numpy as np
import time
import os
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity
from datetime import datetime
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
from scipy.stats import rankdata
from imblearn.over_sampling import SMOTE

start_time = time.time()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------------------------
# Step 1: Load Data
# ---------------------------
df = pd.read_csv('sample_data/papers_metadata.csv')
train_citations = pd.read_csv('sample_data/train.csv')
test_citations = pd.read_csv('sample_data/test.csv')
paper_texts = {}
papers_path = 'sample_data/paper_database/'  # adjust if needed

# ---------------------------
# Step 2: Preprocess Metadata
# ---------------------------
for filename in os.listdir(papers_path):
    if filename.endswith('.txt'):
        paper_id = filename.replace('.txt', '')
        with open(os.path.join(papers_path, filename), 'r', encoding='utf-8') as f:
            content = f.read()
            paper_texts[paper_id] = content.lower()

df['full_text'] = df['paper_id'].map(paper_texts).fillna('')
df[['title', 'authors', 'concepts']] = df[['title', 'authors', 'concepts']].fillna('')
df['title'] = df['title'].str.lower()
df['concepts'] = df['concepts'].str.lower()
df['authors'] = df['authors'].str.lower()

# Sentence Embeddings
embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)

# Separate metadata (short) and full text (long)
meta_input = (df['title'] + ' ' + df['concepts'] + ' ' + df['authors']).tolist()
full_input = df['full_text'].tolist()

# Encode metadata
meta_embeddings = embedder.encode(meta_input, convert_to_tensor=True, batch_size=64, show_progress_bar=True)

# Function to chunk and average-embed long texts
def embed_long_text(text, chunk_size=512):
    tokens = text.split()
    chunks = [' '.join(tokens[i:i+chunk_size]) for i in range(0, len(tokens), chunk_size)]
    if not chunks:
        return embedder.encode([''], convert_to_tensor=True)[0]
    chunk_embeddings = embedder.encode(chunks, convert_to_tensor=True, show_progress_bar=False, device=device)
    return chunk_embeddings.mean(dim=0).cpu()

# Encode full texts with chunking
print("Encoding long full texts with chunking...")
full_embeddings = []
for txt in tqdm(full_input, desc="Encoding full texts"):
    full_embeddings.append(embed_long_text(txt))
full_embeddings = np.stack([emb.cpu().numpy() for emb in full_embeddings])  # to array for faster access

# Indexing
paper_index = {pid: idx for idx, pid in enumerate(df['paper_id'])}
years = df['publication_year'].values
cites = df['cited_by_count'].values

# Create TF-IDF vectors
tfidf_vectorizer = TfidfVectorizer(max_features=10000)
tfidf_matrix = tfidf_vectorizer.fit_transform(meta_input)

# Citation rank
citation_ranks = rankdata(-cites, method='average')

# ---------------------------
# Step 3: Feature Extraction
# ---------------------------
def jaccard_sim(set1, set2):
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0

def build_features(pairs_df):
    features, valid_indices = [], []
    current_year = datetime.now().year

    for idx, row in pairs_df.iterrows():
        pid1, pid2 = row['paper'], row['referenced_paper']
        if pid1 in paper_index and pid2 in paper_index:
            i1, i2 = paper_index[pid1], paper_index[pid2]

            # Metadata embedding similarity
            meta_sim = cosine_similarity(meta_embeddings[i1], meta_embeddings[i2], dim=0).item()

            # Full text embedding similarity
            full_sim = np.dot(full_embeddings[i1], full_embeddings[i2]) / (
                np.linalg.norm(full_embeddings[i1]) * np.linalg.norm(full_embeddings[i2]) + 1e-8)


            # TF-IDF cosine similarity
            tfidf_sim = cos_sim(tfidf_matrix[i1], tfidf_matrix[i2])[0, 0]

            # Title/Concept token overlap
            tokens1 = set((df.loc[i1, 'title'] + ' ' + df.loc[i1, 'concepts']).split())
            tokens2 = set((df.loc[i2, 'title'] + ' ' + df.loc[i2, 'concepts']).split())
            token_overlap = len(tokens1 & tokens2) / max(len(tokens1 | tokens2), 1)

            # Year & citation differences
            year_diff = years[i1] - years[i2]
            cite_diff = cites[i1] - cites[i2]

            # Paper age
            age1 = max(current_year - years[i1], 1)
            age2 = max(current_year - years[i2], 1)

            # Citation rank difference
            rank_diff = citation_ranks[i1] - citation_ranks[i2]

            # Author overlap
            authors1 = set(df.loc[i1, 'authors'].split(';'))
            authors2 = set(df.loc[i2, 'authors'].split(';'))
            author_overlap = len(authors1 & authors2) / max(len(authors1 | authors2), 1)

            # Field similarity (concepts)
            concepts1 = set(df.loc[i1, 'concepts'].split(';'))
            concepts2 = set(df.loc[i2, 'concepts'].split(';'))
            field_sim = jaccard_sim(concepts1, concepts2)

            # Relative citation popularity
            rel_cite1 = cites[i1] / age1
            rel_cite2 = cites[i2] / age2
            rel_cite_diff = rel_cite1 - rel_cite2

            features.append([
                meta_sim,
                full_sim,
                tfidf_sim,
                token_overlap,
                year_diff,
                cite_diff,
                author_overlap,
                field_sim,
                rel_cite_diff,
                age1,
                age2,
                rank_diff,
                field_sim * meta_sim,
                author_overlap * cite_diff,
                token_overlap * tfidf_sim,
                author_overlap * meta_sim,
            ])

            valid_indices.append(idx)

    return np.array(features), valid_indices


# ---------------------------
# Step 4: Prepare Training Data
# ---------------------------
X_train_raw, valid_train_idx = build_features(train_citations)
y_train = train_citations.loc[valid_train_idx, 'is_referenced'].values

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)

# ---------------------------
# Step 5: Cross-Validation Training
# ---------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
mcc_scores = []
best_thresholds = []
feature_importance_accum = np.zeros(X_train.shape[1])

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # Apply SMOTE to the training split
    smote = SMOTE(random_state=fold)
    X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)

    model = LGBMClassifier(n_estimators=200, class_weight='balanced', random_state=fold, device='gpu')
    model.fit(X_tr_res, y_tr_res)

    # Probability predictions
    probs = model.predict_proba(X_val)[:, 1]

    # Threshold tuning
    best_thresh = 0.5
    best_mcc = -1
    for thresh in np.linspace(0.1, 0.9, 50):
        preds = (probs >= thresh).astype(int)
        score = matthews_corrcoef(y_val, preds)
        if score > best_mcc:
            best_mcc = score
            best_thresh = thresh

    best_thresholds.append(best_thresh)
    mcc_scores.append(best_mcc)
    feature_importance_accum += model.feature_importances_

    print(f"Fold {fold+1} Best Threshold: {best_thresh:.3f}, MCC: {best_mcc:.3f}")


# ---------------------------
# Step 6: Cross-Validation Summary
# ---------------------------
print(f"\nMean MCC: {np.mean(mcc_scores):.3f} ± {np.std(mcc_scores):.3f}")

print("Feature importance:", model.feature_importances_)

feature_names = [
    "Metadata Similarity (SBERT)",
    "Full Text Similarity (SBERT)",
    "TF-IDF Cosine Similarity",
    "Token Overlap",
    "Year Difference",
    "Citation Count Difference",
    "Author Overlap",
    "Field Similarity",
    "Relative Citation Popularity",
    "Paper Age 1",
    "Paper Age 2",
    "Citation Rank Difference",
    "Field * Metadata Similarity",
    "Author * Citation Diff"
]



print("\nAverage Feature Importances:")
for name, importance in zip(feature_names, feature_importance_accum / skf.get_n_splits()):
    print(f"{name}: {importance:.3f}")

# ---------------------------
# Step 7: Predict on Test Set
# ---------------------------
X_test_raw, valid_test_idx = build_features(test_citations)
X_test = scaler.transform(X_test_raw)

# Predict probabilities on test set
test_probs = model.predict_proba(X_test)[:, 1]

# Apply global threshold computed from cross-validation
global_best_thresh = np.mean(best_thresholds)
print(f"Recommended Global Threshold for Test Set: {global_best_thresh:.3f}")

# Make final predictions
test_preds = (test_probs >= global_best_thresh).astype(int)

test_result = test_citations.loc[valid_test_idx].copy()
test_result['is_referenced'] = test_preds
submission = test_result[['id', 'is_referenced']]
submission.to_csv('sample_data/submission(3).csv', index=False)

end_time = time.time()
total_time = end_time - start_time
print(f"\nTotal Execution Time: {total_time / 60:.2f} minutes ({total_time:.2f} seconds)")
