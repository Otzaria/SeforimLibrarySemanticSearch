# To do

## Explore an optional reranker

A reranker is a cross-encoder: it reads the query and a candidate line together and returns
one relevance score. It would re-score the top 20–50 results of the vector search, which
compares the query and each line only through separately computed vectors.

To explore:

- **Model.** Fine-tune a copy of the embedding model's base as a cross-encoder with a small
  scoring head. The embedding model itself cannot score pairs: it was trained only to turn
  one text into one vector.
- **LoRA as an option.** Train the reranker as a small LoRA adapter on top of the embedding
  model rather than as a full copy. The device keeps one set of base weights and loads a few
  MB more, so search-time memory stays close to what the embedder already uses. The cost is
  more setup in the ONNX runtime, and possibly a little less accuracy than a full fine-tune.
- **Training data.** Query–line pairs from `seforim.db`'s commentary links, with a held-out
  set to measure whether reranking helps on these texts.
- **Score threshold.** Use the score to drop weak results, not only to reorder them.
- **Device limits.** It must not strain the device (requirement 9): measure latency and peak
  memory on low-end Windows, Android and iOS before adopting it. It stays optional.
- **Cheaper first step.** Re-score the top results by exact similarity from their full
  vectors, which fixes small SQ8 ordering errors. It is not real reranking.
