# Lightweight Semantic Search System

A high-performance, lightweight semantic search API built for the 20 Newsgroups dataset. This system integrates a custom **Cluster-Routed Semantic Cache** backed by a **Gaussian Mixture Model (GMM)** and **FAISS** to deliver fast, context-aware document retrieval.

## System Architecture

* **Framework:** FastAPI
* **Embedding Model:** `BAAI/bge-small-en-v1.5` (Chosen for its dense vector quality and lightweight CPU footprint).
* **Vector Store:** FAISS (Inner Product / Cosine Similarity).
* **Clustering:** Scikit-learn Gaussian Mixture Model (GMM) over PCA-reduced vectors.
* **Cache:** Custom, in-memory, LRU (Least Recently Used) cluster-partitioned semantic cache.

---

## Part 1 & 2: Semantic Clustering & Boundary Analysis

The task required clustering the 20 Newsgroups dataset while acknowledging that "hard cluster assignments are not acceptable" due to semantic overlap.

### 1. Determining the Optimal Clusters (The Math)
Instead of arbitrarily selecting *K*, I utilized the **Bayesian Information Criterion (BIC)** to mathematically prove the optimal number of semantic groupings.
While the original dataset has 20 arbitrary labels, the BIC score demonstrated that the corpus naturally resolves into **9 distinct semantic clusters**.

### 2. The Boundary Documents (Uncertainty Threshold)

Because topics naturally overlap, I implemented a probabilistic approach using a Gaussian Mixture Model (GMM). To isolate documents sitting exactly at the semantic boundaries, I applied an **Uncertainty Threshold of 0.55**.

By filtering for documents where the GMM's maximum confidence was `< 0.55` (representing a near 55/45 split between two topics), the system successfully identified **105 strict boundary documents**.

**Example Boundary Case:**
> *"i would like to publicly apologize to our anisa aldoubosh for playing well anisa i am not sure that i feel the necessary remorse..."*

The model correctly recognized this document does not belong to a single category. It was mathematically distributed as **54.9% Cluster 1 (Interpersonal/Apology)** and **45.1% Cluster 5 (Religion/Culture)**.

---

## Part 3: The Cluster-Routed Semantic Cache

To prevent redundant FAISS computations, this system implements a custom, in-memory semantic cache.
Instead of searching the entire cache history, incoming queries are first routed to their dominant GMM cluster. The system then performs an O(N) cosine similarity check *only* against previously asked questions within that specific topic. An LRU (Least Recently Used) eviction policy prevents memory bloat.

### The Tunable Decision: Similarity Threshold

The core mechanism for deciding if two queries are "close enough" is the semantic similarity threshold. I systematically tested a range of thresholds against a ground-truth suite of paraphrased, related, and unrelated questions.

* **Threshold 0.75 (Aggressive):** Resulted in unacceptable false positives. The dense vector space of BGE-small caused distinct hardware questions (e.g., "sound card" vs. "graphics card") to trigger false cache hits.
* **Threshold 0.98 (Conservative):** Degraded the cache into a rigid exact-match system. It failed to recognize valid paraphrases, bypassing the cache entirely.
* **Threshold 0.85 (Optimal):** I set the final system threshold to **0.85**. This provided the optimal mathematical boundary, successfully returning a cache hit for semantic paraphrases (e.g., "gun control laws" vs. "firearms legislation" scored 0.8577) while safely blocking false positives.

---

## Part 4: API Endpoints

The API exposes three primary endpoints:

* **`POST /query`**: Accepts a JSON payload `{"query": "your text"}`. Returns the cached result on a semantic hit, or computes the FAISS retrieval, stores it in the LRU cache, and returns the document on a miss.
* **`GET /cache/stats`**: Returns current cache health, including total entries, hits, misses, and hit rate.
* **`DELETE /cache`**: Flushes the in-memory cache and resets statistics.

---

## Setup & Installation

### Local Development
1. Clone the repository and navigate to the project root.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --reload
   ```
> **Note:** The `data/` directory (pre-computed embeddings and FAISS index) is committed to this repository. The server starts immediately with no embedding generation step required.

### Docker (Production)

Because the pre-computed `data/` artifacts are committed to the repository, Docker builds skip the embedding generation step entirely, resulting in fast startup times.

**Option 1 — Docker Compose (recommended):**
```bash
docker compose up --build
```
To run in detached mode:
```bash
docker compose up --build -d
```
To stop the container:
```bash
docker compose down
```

**Option 2 — Plain Docker:**
```bash
docker build -t semantic-search-api .
docker run -p 8000:8000 semantic-search-api
```

Once running, access the interactive API documentation at: http://localhost:8000/docs