# To do

## Explore an optional reranker

**Status: assessed on 2026-12-20 and set aside for now, because it is too slow on devices.**

- Re-scoring 50 results with a LoRA cross-encoder (merged, int8, ONNX Runtime on CPU) took
  0.2–0.5 s on an Apple M4 with Meivin (8 layers) and about 1 s with Daas (BERT-base),
  projected at 3–8 s on weak devices. Every pair is a full pass of the base model, so a
  shared base saves disk, not time.
- The feasible variant, if it is revisited: re-score only the top 10–20 in the background,
  after the results are already shown (90–220 ms on the M4), in batches of at most 8 pairs
  to stay near 150 MiB.
- Training is practical on the Mac (LoRA on MPS: a 50k-pair pilot takes 0.5–2 h with
  Meivin and 1.5–7 h with Daas), and a full run takes hours on one rented GPU.
- Blockers found:
  - Meivin's licence is non-commercial and binds derivatives.
  - Daas's trainable weights exist only in a zip in a private repository.
  - Commentary–line pairs are not user questions.
  - A commentary's opening words (dibur hamatchil) copy the base line, so the model could
    learn word matching instead of meaning.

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
