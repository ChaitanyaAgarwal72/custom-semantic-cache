import re
import numpy as np
import faiss
import os
import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
FAISS_PATH = os.path.join(DATA_DIR, "faiss.index")
GMM_PATH = os.path.join(DATA_DIR, "gmm.pkl")
PCA_PATH = os.path.join(DATA_DIR, "pca.pkl")
DOCS_PATH = os.path.join(DATA_DIR, "docs.pkl")

class MLEngine:
    def __init__(self):
        self.model = None
        self.pca = None
        self.gmm = None
        self.index = None
        self.doc_store = {}

    def clean_text(self, text: str) -> str:
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text.lower()

    def initialize(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        
        print("Loading BGE-small embedding model...")
        self.model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        
        if os.path.exists(FAISS_PATH) and os.path.exists(GMM_PATH) and os.path.exists(PCA_PATH) and os.path.exists(DOCS_PATH):
            print("Loading pre-computed models and embeddings from disk...")
            self.index = faiss.read_index(FAISS_PATH)
            self.gmm = joblib.load(GMM_PATH)
            self.pca = joblib.load(PCA_PATH)
            self.doc_store = joblib.load(DOCS_PATH)
            print("ML Engine initialization complete!")
            return

        print("Fetching dataset...")
        newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
        raw_docs = newsgroups.data
        
        print("Cleaning documents...")
        cleaned_docs = [self.clean_text(doc) for doc in raw_docs]
        valid_indices = [i for i, doc in enumerate(cleaned_docs) if len(doc) > 20]
        cleaned_docs = [cleaned_docs[i] for i in valid_indices]
        
        print("Generating embeddings...")
        embeddings = self.model.encode(cleaned_docs, normalize_embeddings=True, show_progress_bar=True)
        embeddings_array = np.array(embeddings).astype('float32')
        
        print("Initializing FAISS index...")
        dimension = embeddings_array.shape[1]
        faiss.normalize_L2(embeddings_array)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings_array)
        
        self.doc_store = {i: {"text": text} for i, text in enumerate(cleaned_docs)}
        
        print("Fitting PCA and GMM (9 clusters)...")
        self.pca = PCA(n_components=50, random_state=42)
        reduced_embeddings = self.pca.fit_transform(embeddings_array)
        
        self.gmm = GaussianMixture(n_components=9, covariance_type='full', random_state=42)
        self.gmm.fit(reduced_embeddings)
        
        print("Saving models to disk for future use...")
        faiss.write_index(self.index, FAISS_PATH)
        joblib.dump(self.gmm, GMM_PATH)
        joblib.dump(self.pca, PCA_PATH)
        joblib.dump(self.doc_store, DOCS_PATH)
        
        print("ML Engine initialization complete!")

ml_engine = MLEngine()