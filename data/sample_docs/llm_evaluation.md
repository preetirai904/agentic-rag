# Evaluating LLM and RAG Systems

Evaluation is what turns a demo into a reliable product. A RAG system should be evaluated at two levels: retrieval quality and answer quality.

Retrieval quality measures whether the right passages are found. Hit rate, also called recall at k, is the fraction of questions for which a relevant passage appears in the top k results. Mean Reciprocal Rank, or MRR, rewards systems that place the first relevant passage near the top; it averages one divided by the rank of the first relevant result.

Answer quality measures whether the generated answer is correct and faithful. Faithfulness, also called groundedness, checks that every claim in the answer is supported by the retrieved context. Answer relevance checks that the answer actually addresses the question. Low faithfulness is a sign of hallucination.

LLM-as-a-judge is a popular evaluation method in which a strong language model grades the outputs of another system against a rubric. It scales better than human review, but judges can be biased, so their scores should be validated against a sample of human labels.

Frameworks such as RAGAS, TruLens and DeepEval provide ready-made metrics for faithfulness, context precision and answer relevance. A small, carefully written golden dataset of questions with known answers and sources is often more valuable than a large noisy one.

Latency and cost are also important metrics. Teams usually track the number of tokens per request, the end-to-end response time and the cost per thousand queries alongside quality metrics.
