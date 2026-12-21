# Semantic-result highlighting: how professional systems do it, and what Otzaria should do

Date: 2026-12-20. Read-only research; no repository was changed.
Convention: every factual claim carries a URL. Lines marked **[inference]** are my own reasoning, not a source's.

---

## 1. Findings per system

### OpenSearch (neural search, "semantic" highlighter)
- **What:** whole sentences; matching sentences wrapped in `<em>`. https://opensearch.org/blog/introducing-semantic-highlighting-in-opensearch/
- **How:** a BERT-based cross-encoder (query + document encoded together), trained as a sentence-level classifier for extractive QA. https://opensearch.org/blog/introducing-semantic-highlighting-in-opensearch/ — Model card: ~0.1B params; tokens mean-pooled per sentence, then a linear head gives a relevance probability per sentence; threshold 0.5 with a backoff (alpha 0.05) that forces at least one sentence; input clamped to 512 tokens, longer docs split with stride 128; the document is pre-split into words tagged with sentence IDs. https://huggingface.co/opensearch-project/opensearch-semantic-highlighter-v1
- **Cost:** P50 latency, semantic search alone vs with highlighting: k=1 21 ms vs 38 ms; k=10 26 ms vs 180 ms; k=50 24 ms vs 806 ms. Local CPU k=1 180 ms vs remote GPU 40 ms. Accuracy on MultiSpanQA: P 66.4 / R 79.2 / F1 72.2; may drop out of domain. https://opensearch.org/blog/introducing-semantic-highlighting-in-opensearch/ — Out-of-domain F1 reported ~0.46 by a competitor. https://milvus.io/blog/zilliz-trained-and-open-sourced-bilingual-semantic-highlighting-model-for-production-ai.md
- **Batching:** 3.3 cut inference calls from N per query to 1; e.g. short docs k=50, 8 clients: 3,162 ms -> 219 ms; long docs k=10, 1 client: 209 -> 123 ms (remote models only). https://opensearch.org/blog/batch-processing-semantic-highlighting-in-opensearch-3-3
- **Where:** server (in-cluster CPU or remote GPU endpoint). https://opensearch.org/blog/introducing-semantic-highlighting-in-opensearch/

### Milvus / Zilliz ("Semantic Highlighter")
- **What:** highlighted fragments plus confidence scores in a separate `highlight` field, on top-K hits only; does not change ranking; a `threshold` drops low-confidence highlights. https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Highlighter/SemanticHighlighter.md , https://docs.zilliz.com/reference/python/python/Highlighter-SemanticHighlighter
- **How:** hosted model `zilliz/semantic-highlight-bilingual-v1` (EN/ZH), built on a BGE-M3 reranker (0.6B params, 8,192-token context), trained on >1M LLM-labelled samples; example output is per-sentence scores. https://milvus.io/blog/zilliz-trained-and-open-sourced-bilingual-semantic-highlighting-model-for-production-ai.md
- **Cost:** no measured latency published (goal stated only). Same source.
- **Where:** server (Zilliz Cloud model deployment). https://docs.zilliz.com/reference/python/python/Highlighter-SemanticHighlighter

### Azure AI Search (semantic captions and highlights)
- **What:** a caption = verbatim passage (often <200 words) with highlighted key phrases inside it (`<em>` default); optional extractive answers. https://learn.microsoft.com/en-us/azure/search/semantic-search-overview , https://learn.microsoft.com/en-us/azure/search/semantic-how-to-query-request
- **How:** top 50 results only; a summarization step builds a ≤2,048-token summary string per doc from configured fields, then machine-reading-comprehension models pick passages; models adapted from Bing; no generation. https://learn.microsoft.com/en-us/azure/search/semantic-search-overview
- **Cost:** premium, billed per query; ~10 concurrent semantic queries per replica, throttled beyond. https://learn.microsoft.com/en-us/azure/search/semantic-how-to-query-request
- **Where:** server (Microsoft-hosted models). https://learn.microsoft.com/en-us/azure/search/semantic-search-overview

### Google Vertex AI Search
- **What:** snippets (short, with `<b>` hit highlighting), extractive answers (0–5 per result, verbatim paragraph/table/list), extractive segments (0–10, longer, optional score −1..1, up to 3 neighbours each side). https://docs.cloud.google.com/generative-ai-app-builder/docs/snippets
- **How:** not documented beyond "verbatim". Same source.
- **Cost:** scores and adjacent segments "can increase latency"; some features Enterprise-only. Same source.
- **Where:** server.

### Cohere Rerank 5 ("Context Focus" / `relevant_spans`)
- **What:** character spans `[start, end)` in Unicode code points plus a score per span, per document, in the same rerank call; `threshold` and `max_spans`; omitted when nothing passes. https://docs.cohere.com/reference/rerank , https://docs.cohere.com/v2/docs/rerank
- **How:** cross-encoder reranker (`rerank-v5.0-pro` / `-fast`), 100+ languages. https://docs.cohere.com/v2/docs/rerank
- **Cost:** no separate cost/latency documented. Same source.
- **Where:** server (API).
- Note the output contract: offsets + score, not HTML. This is the same shape as our candidate `highlights(...)`.

### Naver Provence / XProvence (context pruning = sentence highlighting)
- **What:** per-sentence keep/drop. **How:** cross-encoder reranker with an extra token-level head; labels are sentences mapped to tokens; a sentence is dropped if most of its tokens are predicted 0; the rerank score and the mask come from one forward pass ("zero-cost" inside reranking). Provence: DeBERTa-v3, 0.4B. https://huggingface.co/blog/nadiinchi/provence
- XProvence: BGE-M3 base, 568M params, trained on 16 languages; **Hebrew is not among them** (claimed 100+ via transfer); licence CC BY-NC-ND (non-commercial). https://huggingface.co/naver/xprovence-reranker-bgem3-v2 , https://arxiv.org/abs/2601.18886
- **Where:** server (RAG pipelines).

### Lucene-based commercial engine (`semantic_text` + semantic highlighter)
- **What:** the most relevant stored fragments (chunks) of a `semantic_text` field, ordered by score with `"order": "score"` and `number_of_fragments`. (the vendor's documentation)
- **How:** "based on their semantic similarity to the query" (same highlighting page). The docs do not say whether stored chunk embeddings are reused; **[inference]** since chunks are embedded at index time, chunk-level selection by stored vectors is the natural design — chunk-level, not sentence/word-level.
- **Where:** server.

### Vespa
- **Lexical:** dynamic snippets and bolding are built "based on the query keywords" (juniper). https://docs.vespa.ai/en/querying/document-summaries.html
- **Semantic, chunk level:** `select-elements-by` returns only the best-scoring array elements (chunks) chosen by a rank function, e.g. `top(3, chunk_scores)` over per-chunk closeness/elementwise BM25; `closest(field)` returns the label of the closest chunk. Uses stored chunk embeddings, no extra inference. https://docs.vespa.ai/en/working-with-chunks.html , https://blog.vespa.ai/vespa-newsletter-june-2025/
- **Semantic, token level (ColBERT):** MaxSim is explainable; a demo with a small quantized ColBERT model "runs entirely in the browser" and highlights the words contributing most to MaxSim; doc vectors binarized (128 dims -> 16 bytes per token, 32x smaller). https://blog.vespa.ai/announcing-colbert-embedder-in-vespa/ — Long-context ColBERT exposes a per-context-window MaxSim as a match feature. https://blog.vespa.ai/announcing-long-context-colbert-in-vespa/ , https://pyvespa.readthedocs.io/en/stable/examples/colbert_standalone_long_context_Vespa-cloud.html
- **Where:** server (chunks); browser/client (ColBERT demo).

### Weaviate
- No highlighting/snippet feature found in its docs; `autocut` only truncates the result list at score jumps. https://docs.weaviate.io/weaviate/api/graphql/additional-operators
- Older `qna-transformers` module returned one extractive answer with `startPosition`/`endPosition` character offsets, computed by best-effort case-insensitive string matching, "not guaranteed". https://docs.weaviate.io/weaviate/modules/qna-transformers
- **Where:** server.

### Qdrant
- No highlighting feature found; it returns payloads, and users build highlighting on the client (e.g. an app issue asking for match highlights over Qdrant chunks). https://github.com/engram-app/Engram/issues/612 , https://github.com/qdrant/qdrant/issues/2955
- Its multi-vector course computes per-token MaxSim contributions client-side in NumPy for ColPali heatmaps. https://qdrant.tech/course/multi-vector-search/module-2/visual-interpretability/

### Pinecone
- No highlighting feature found; search returns IDs, scores and requested fields; rerank is a second pass producing scores. https://docs.pinecone.io/guides/search/rerank-results — **[inference]** highlighting is left to the application.

### Late interaction (ColBERT) in general
- Per query token, the max-similar document token is what counts toward the score; heatmaps show which tokens drive a match. Caveats: special/marker tokens and stop words show structural, not content, matches; ColBERT is "not a complete answer" to explainability; example model English-only. https://jina.ai/news/ai-explainability-made-easy-how-late-interaction-makes-jina-colbert-transparent/
- **Cost [inference]:** needs a second (multi-vector) model or per-token document vectors; for on-device that is an extra model download, or token vectors stored per line (far bigger than one 256-dim vector).

### Research on snippet sentence selection (bi-encoder vs cross-encoder)
- DeepQSE (EMNLP 2022): P@1 English — Poly-Encoder (bi-encoder) 64.45; DeepQSE (cross-encoder) 77.05; two-stage Efficient-DeepQSE 77.03. Latency: 31.91 ms vs 3.09 ms (Poly-Encoder 0.19 ms). Stage 1 uses sentence representations **computed offline and cached**, only the query is encoded at query time; top K=20 go to a cross-encoder stage. https://ar5iv.labs.arxiv.org/html/2210.08809
- Implication **[inference]:** a bi-encoder clause pick (what Otzaria does) is the cheaper, ~10–13 point weaker class in this benchmark; quality gains come from a cross-encoder stage, not from tuning the bi-encoder.

### Token-importance by perturbation (txtai `explain`)
- Runs the similarity query and scores each token's contribution; console has `.highlight`. https://dev.to/neuml/model-explainability-2998 , https://medium.com/neuml/insights-from-the-txtai-console-d307c28e149e — **[inference]** removal-based attribution costs ~one inference per token: far more than our 6 clause inferences.

### Late chunking (one pass, pooled per span)
- Embed the whole text once, then mean-pool token outputs per chunk; works with mean-pooling models without training. https://arxiv.org/abs/2409.04701 , https://github.com/jina-ai/late-chunking
- Applicability **[inference, from our code]:** Daas-P256 is loaded with `Pooling::InGraph` and a `sentence_embedding` output (`otzaria-semantic-search/src/semantic/embedding.rs`), so token states are not exposed; this needs a new ONNX export. Not a simple change.

### On-device / mobile
- The only on-device semantic highlighting found is Vespa's in-browser ColBERT demo. https://blog.vespa.ai/announcing-colbert-embedder-in-vespa/ — Every production sentence-level highlighter above runs server-side with 0.1B–0.6B cross-encoders. No Hebrew sentence-highlighter model was found (OpenSearch: English training; Zilliz: EN/ZH; XProvence: 16 languages without Hebrew). Sources above.

---

## 2. How today's Otzaria approach compares

Today (`otzaria_search_engine/rust/src/semantic_highlight.rs` and `api/search_engine.rs`): split long lines into clauses (4–20 words, 14-word windows step 10), preselect ≤6 clauses (first + highest word overlap), embed each with Daas-P256, mark the cosine-nearest, widen ≤3 words to include query words, emit HTML with `<mark>`. Only visible lines. Verified in code: `embed_passages` calls `runtime.embed_one` in a loop although `embed_batch` exists (`otzaria-semantic-search/src/semantic/engine.rs:722`, `embedding.rs:382`).

**In line with practice:**
- Unit = sentence/clause span inside the hit: same unit as OpenSearch, Milvus, Provence, Azure captions (all sentence/passage level, not word level).
- Two-stage cheap-then-model selection = the DeepQSE / Efficient-DeepQSE pattern (cheap preselect, then model on few candidates).
- Highlight only top/visible hits = OpenSearch/Milvus/Azure (top-K only).
- Lazy, cached, bounded per call = the cost discipline everyone applies.

**Better than practice for our constraints:**
- Runs on device with the already-loaded 256-dim model: zero extra download, Hebrew-capable by construction. No public sentence highlighter supports Hebrew or fits a weak phone (0.1B–0.6B cross-encoders, 40–180 ms per hit even on server CPU/GPU).
- Query-word widening adds a lexical cue the pure semantic highlighters lack (Azure and Vertex do mix phrase/term bolding with semantic captions).

**Worse than practice:**
- Quality class: bi-encoder clause pick, the class DeepQSE measured ~13 P@1 points under a cross-encoder. Accepted trade-off on device.
- **No abstain / threshold:** always marks the nearest clause. Milvus (`threshold`), OpenSearch (0.5 + backoff), Cohere (`threshold`, span omitted) all return "nothing" when weak.
- **Engine emits HTML:** every API surveyed for spans returns offsets + score (Cohere: code-point offsets; Weaviate: character offsets; Milvus: fragments + scores). HTML belongs to the app.
- **One inference per clause, sequential:** OpenSearch's move from N calls to 1 is its largest measured win.

---

## 3. Recommendation (clear-gain items only)

**Keep the method; move it behind the engine function.** No surveyed alternative gives a clear gain on weak devices:
- Cross-encoder / Provence-style: no Hebrew model, 0.1–0.6B params, needs a second model on device: rejected.
- ColBERT token MaxSim: second model or huge per-token storage: rejected.
- Precomputed clause vectors shipped from the server (the DeepQSE stage-1 trick): **[inference]** with ~4 clauses per long line at 256 bytes (int8) each, storage grows several times beyond the one-vector-per-window index: rejected for downloads.
- Late chunking: needs a new ONNX export exposing token states: not simple; maybe later.

**Concrete shape (each item has a cited precedent):**
1. `highlights(query_vector, query_terms, [(line_text, window)]) -> Vec<Option<(start, end, score)>>` in the engine; the app applies `<mark>`. Pass the query vector the search already computed (no re-embedding). Precedent: Cohere `relevant_spans` (start/end/score), Milvus fragments+scores.
   - **Pin the offset unit in the API.** Rust slices are UTF-8 bytes; Dart strings index UTF-16 units; Cohere specifies Unicode code points. Hebrew letters are 2 bytes in UTF-8 and niqqud are combining marks **[inference]**: return UTF-16 offsets (or chars) and test with niqqud and cantillation, or the marks will land mid-letter.
2. **Abstain with `None`** when the best clause is not clearly better: e.g. `best_cos - second_cos < margin` or `best_cos < floor`. Precedent: Milvus/OpenSearch/Cohere thresholds. Gain: no misleading mark on lines where the match is diffuse. Cost: zero.
3. **One batched inference per call** (all chosen clauses of all visible lines -> `embed_batch`, padded to a similar length since clauses are 4–20 words). Precedent: OpenSearch batch, 209 -> 123 ms at k=10 on long docs, much more at k=50. Gain on weak CPUs **[inference]:** fewer session runs and better SIMD use; must be measured on the weakest device (padding waste is small because clause lengths are bounded).

Nothing else is recommended.

---

## 4. Open questions to measure
1. Batched vs sequential clause embedding: ms per screen of hits (e.g. 10 visible long lines × ≤6 clauses) on the weakest laptop and phone; check padding overhead.
2. Abstain threshold: on a small labelled Hebrew set (query, line, correct clause), choose margin/floor; report how often the top clause is right, and how often `None` would have been better.
3. Preselection recall: how often the clause chosen with all clauses embedded falls outside the 6 preselected (justifies or retunes the cap of 6).
4. Win rate vs trivial baselines: a lexical-overlap-only pick and "first clause" — if the model pick does not beat them clearly on the labelled set, the inference is not earning its cost.
5. Offset correctness: round-trip tests of returned offsets in Dart on lines with niqqud, cantillation, parentheses and dashes.
6. (Optional, later) late chunking: if a model export with token outputs is ever produced, compare one pass per line vs ≤6 clause passes on quality and ms.

### Measured (2026-12-20, Mac M4, Daas-P256 int8, set v43)

Labelled set: `crates/api/tests/data/highlight_calibration.jsonl`, 175 items over 48 Hebrew queries (halacha,
Talmud, Tanakh, machshava; short and long; two with niqqud). 141 are lines of 13+ words from the top results of
a real search for the query (the first three such lines per query), labelled with the clauses that answer it;
57 of them accept more than one clause. 34 pair a query with a line from an unrelated query's results, labelled
"no answer". One labeller; one item too ambiguous to label was left out. The ignored test
`highlight::tests::calibration_on_labelled_hebrew` recomputes the numbers below.

| Pick | Right clause (141) | Abstains on "no answer" (34) | Right mark or right abstain (175) |
|---|---|---|---|
| Nearest clause, never abstaining | 93.6% | 0% | 75.4% |
| Floor 0.2, margin 0.01 (the first guess) | 87.9% | 82.4% | 86.9% |
| Floor 0.45, margin 0, six preselected (the first calibration) | 93.6% | 100% | 94.9% |
| The same, three preselected | 95.0% | 100% | 96.0% |
| **The same, and words decide a clause sharing 2+ query words, more than any other (adopted)** | **94.3%** | **100%** | **95.4%** |
| Most shared query words (preselection's count, earlier on a tie) | 90.1% | 0% | 72.6% |
| The same, abstaining when no word is shared | 86.5% | 91.2% | 87.4% |
| First clause | 63.1% | 0% | 50.9% |

- Q2, threshold: the best cosine was at most 0.37 on "no answer" items and at least 0.53 on labelled ones, so any
  floor from 0.38 to 0.52 gives the same, best, result; 0.45 sits in the middle. Raising it further costs right
  marks (0.60: 90.1%; 0.70: 83.7%). The margin only hurt: 0.005 dropped 3 right marks, 0.01 dropped 8, and none of
  the 9 wrong marks until 0.02; near-ties are mostly two clauses that both answer.
- Q4, baselines: the model beats word overlap by 3.5 points (5 on lines of 3+ clauses: 91.1% vs 88.1%; 100% vs
  95% on two-clause lines) and the first clause by 30.
- Q3, preselection: on the 37 lines with more than six clauses, the nearest of all clauses was outside the six
  preselected three times; accuracy was the same either way (21 of 26 labelled). Three preselected lose nothing
  (above) and embed 479 clauses of the set instead of 678; letting words decide (2+ shared query words, more than
  any other clause; never on a "no answer" item) leaves 258, at one right mark less than three alone.
- Q1, cost (2026-12-20, ONNX Runtime 1.28): the int8 graph's weights (`MatMulNBits`, 8-bit) are dequantized on every
  run, whatever its length: ~40 ms on the M4 (4 threads, KleidiAI off as for every Pardes session) and ~80 ms on two
  x86 threads. That was the 45 ms "per clause". Padded into one `[n, len]` run the vectors match the single runs
  (cosine ≥ 0.9999999: weights-only quantization, masked mean pooling), so the clauses now go in padded runs,
  shortest together, cut where a run costs less than its padding (a run ≈ 70 tokens on both machines). Per screen:
  17 screens of 10 consecutive set lines with the first line's query, so ~9 of 10 lines are another query's and need
  the model, worse than a screen of real results:

  | Path | Clauses per screen | M4, load ~6 | x86, 2 CPUs (i7-14700, `AllowedCPUs=4,5`) |
  |---|---|---|---|
  | One run per clause, six preselected (before) | 38.9 | 1,536 ms | 4,586 ms |
  | Padded runs, six preselected | 38.9 | 460 ms | 989 ms |
  | **Padded runs, three preselected, words decide (adopted)** | 24.4 | **310 ms** (max 419) | **688 ms** (max 963) |
  | **`highlights_now`, no model** | 0 | **0.2 ms** | **0.4 ms** |

  `highlights_now` returns at once every line settled without the model, final (83 of the 175 set lines, 59% of
  the labelled ones: words decide), and which are pending; `highlights` brings the rest.
- Q1, the per-run cost removed (2026-12-20): highlights run on a second session of the same int8 graph, loaded on
  the first call, with `accuracy_level` 4 set on every `MatMulNBits` in a temporary copy of the graph file (int8 products against
  weights packed once; `EmbeddingDeployment::int8_arithmetic`). Calibration unchanged: right 94.3%, abstain 100%,
  joint 95.4%; vectors at cosine ≥ 0.997 to the default on both machines. Same 17 screens, measured side by side in
  one process (the M4 under load ~27, so its numbers are high):

  | Clause session | Screen, M4 | Screen, x86 2 CPUs | One pending line (3 clauses), M4 / x86 | Extra memory, M4 / x86 |
  |---|---|---|---|---|
  | The query session (dequantizes per run) | 570 ms | 525 ms | 136 / 121 ms | none |
  | **int8 arithmetic session (adopted)** | **133 ms** | **300 ms** | **18 / 41 ms** | 355 / 260 MB |

  Extra memory is the engine process's own, measured in one process over open, 20 searches, a similar, the 17
  screens and 5 pending lines on the real keyed set (v43, 11.5 M slots): phys_footprint on the M4, anonymous RSS
  on x86. The whole process after highlights is 744 MB on the M4 (main: 326–376) and 556 MB anonymous on x86
  (main: 296–303), plus ~850 MB of mapped IVF pages after searches on either, which the system reclaims. The
  session was first committed from the rewritten graph in memory: +770–840 MB on the M4, so it is a file now.
  The session is held only while highlighting: loaded in the background by the first call (served meanwhile by
  the query session, same calibration), dropped after 120 s without a call. Measured the same way (2026-12-21):

  | | M4 footprint | x86 2 CPUs, anon (glibc) | Windows 2 CPUs, private |
  |---|---|---|---|
  | Query session alone | 329–348 MB | 285 MB | 275 MB |
  | Highlight session loaded | +265 MB | +215–230 MB | +270 MB |
  | After the idle drop | +27 MB first, ~250–290 MB over 30 reloads (allocator's free cache, bounded) | ±0 after `malloc_trim` (+70–170 without) | +2–9 MB, no call needed |
  | First screen while absent / after a drop | 0.4–0.5 s (query session, load running beside it) | | |
  | Screen / pending line, loaded | 0.15 s / 11–15 ms | 0.3 s / ~40 ms | 0.47 s / – |

  Live allocations stay the same over reloads on the M4 (278.7 MB, same count, `vmmap`); what grows is macOS
  malloc's free large regions, which `malloc_zone_pressure_relief` does not return. A CPU arena off for this
  session left less after a drop on the M4 but slowed Windows 5–10%, so the default stays.
  The x86 "2 CPUs" (`AllowedCPUs=4,5`) are the two threads of one physical core. Also measured, in Python on ORT
  1.28 (screen means, the M4 under load ~6; float `MatMul` vectors equal the default's, cosine 1.00000):

  | Variant | Screen, M4 | Screen, x86 2 CPUs | Extra RSS, M4 / x86 |
  |---|---|---|---|
  | Dequantized once into float `MatMul` (as the 736 MB FP32 release graph would run) | 195 ms | 361 ms | 449 / 510 MB |
  | The same with KleidiAI on | 63 ms | (ARM only) | 449 MB |
  | The query graph with KleidiAI on | 132 ms | (ARM only) | 259 MB |
  | int8 arithmetic | 88–91 ms | 291 ms | 320 / 203 MB |

  int8 arithmetic is the fastest on x86, the weak machine, and the smallest; float `MatMul` with KleidiAI wins on
  ARM only, at 450 MB. ONNX Runtime has no session option that changes an existing `MatMulNBits` node.
  What is left is the model's arithmetic (~170 MFLOP a token, ~360 tokens a screen): two x86 threads cannot run a
  whole screen in tens of ms with this model; a line scrolling into view takes ~40 ms there, and `highlights_now`
  shows the lines the words settle at once.
- Rejected: KleidiAI on in the query session (the Pardes policy turns it off there); showing the
  most-shared-words clause while a line is pending would agree with the model's mark on 62 of the 92 pending set
  lines, so a third of them would jump.
