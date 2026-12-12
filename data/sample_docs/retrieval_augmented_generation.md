# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is a technique that connects a large language model to an external knowledge source. Instead of relying only on what the model memorised during training, a RAG system first retrieves relevant passages from a document collection and then passes them to the model as context for generating the answer.

RAG reduces hallucinations because the model is instructed to answer only from the retrieved evidence. When the evidence is missing, a well-designed RAG system says that it does not know rather than inventing facts. RAG also keeps answers up to date, since new documents can be added to the index without retraining the model.

A typical RAG pipeline has three stages. The ingestion stage loads documents, cleans the text and splits it into chunks. The retrieval stage converts the user question into a search query and finds the most relevant chunks. The generation stage builds a prompt containing the chunks and asks the language model to write an answer with citations.

Chunking strategy strongly affects quality. Chunks that are too small lose context, while chunks that are too large add noise and cost more tokens. Overlapping chunks help preserve facts that cross a chunk boundary. A common starting point is 100 to 300 words per chunk with an overlap of 10 to 25 percent.

Citations make RAG answers verifiable. Each sentence of the answer should point to the passage that supports it, so a user can check the original source. Citations are especially important in legal, medical and enterprise settings where trust matters.

Agentic RAG extends the classic pipeline with autonomous agents. A planner agent breaks complex questions into sub-questions, a researcher agent retrieves evidence for each one, a writer agent drafts the answer and a critic agent checks whether the answer is grounded in the evidence. If the critic finds unsupported claims, the system rewrites the query and searches again. This self-correction loop is sometimes called corrective RAG or self-reflective RAG.
