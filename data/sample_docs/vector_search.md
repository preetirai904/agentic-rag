# Vector Search and Hybrid Retrieval

Dense retrieval represents text as embeddings, which are vectors of numbers that capture meaning. Two passages with similar meaning have embeddings that point in a similar direction, so semantic similarity can be measured with cosine similarity. Dense retrieval can match a question to a passage even when they share no exact words, for example matching "car" with "automobile".

Sparse retrieval, such as the BM25 algorithm, scores documents by exact keyword overlap. BM25 weights each matching term by its inverse document frequency, so rare words count more than common words, and it normalises for document length. BM25 is excellent for names, codes, product numbers and rare technical terms that embeddings often miss.

Hybrid search combines sparse and dense retrieval to get the strengths of both. Because BM25 scores and cosine similarities are on different scales, they are usually combined with Reciprocal Rank Fusion. Reciprocal Rank Fusion gives each document a score of one divided by a constant plus its rank in each result list, and then sums these scores. The constant is commonly set to 60. Benchmarks show that hybrid search usually beats either method alone.

Maximal Marginal Relevance is a re-ranking method that balances relevance and diversity. It selects passages that are relevant to the query but not too similar to passages already selected, which avoids filling the context window with near-duplicate chunks.

Vector databases such as FAISS, Chroma, Qdrant, Weaviate, Milvus and pgvector store embeddings and support fast approximate nearest neighbour search. Indexes like HNSW build a navigable graph over the vectors so that search stays fast even with millions of documents.

Latent Semantic Analysis is a classic way to build embeddings without a neural network. It applies truncated singular value decomposition to a TF-IDF matrix, which compresses thousands of word dimensions into a smaller number of latent topics.
