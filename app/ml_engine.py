import re
import numpy as np
import faiss
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sentence_transformers import SentenceTransformer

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
        print("Fetching dataset...")
        newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
        raw_docs = newsgroups.data
        
        print("Cleaning documents...")
        cleaned_docs = [self.clean_text(doc) for doc in raw_docs]
        valid_indices = [i for i, doc in enumerate(cleaned_docs) if len(doc) > 20]
        cleaned_docs = [cleaned_docs[i] for i in valid_indices]
        
        # cleaned_docs = cleaned_docs[:3000]
        
        print("Loading BGE-small embedding model...")
        self.model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        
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
        print("ML Engine initialization complete!")

ml_engine = MLEngine()