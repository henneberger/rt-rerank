# RT-J as a feature reranker

This repository tests one claim:

> With retrieval and candidate coverage fixed, can RT-J use text, numeric
> features, and relational structure to produce a better ranking?

On all 280 queries in the STaRK-PrimeKG `test-0.1` split, the direct RT-J
feature ranker improves frozen MiniLM-L12 retrieval from **14.51% to 16.17%
MRR**, from **8.21% to 10.36% Hit@1**, and from **23.00% to 25.81%
Recall@20**.

There is no hybrid search or result-list fusion. Every reported condition uses
the same frozen top-100 candidates. RT-J assigns one direct score to each
query-candidate record using the paper-compatible embeddings and checkpoint.

## Result

All metrics average over every test query, including queries whose frozen top
100 contains no correct answer.

| Direct ranking | Hit@1 | Hit@5 | Hit@10 | Recall@20 | MRR | MRR@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen MiniLM-L12 | 8.21% | 21.43% | 26.07% | 23.00% | 14.51% | 13.87% | 13.63% |
| **FK-linked RT-J feature ranker** | **10.36%** | **21.43%** | **26.43%** | **25.81%** | **16.17%** | **15.42%** | **14.49%** |

The paired MRR improvement is **+1.66 percentage points**, with a bootstrap
95% confidence interval of **[+0.25, +3.10] points** (`p=0.022`). Recall@20
improves by **+2.81 points**, CI **[+0.73, +5.06]** (`p=0.010`). This is a
one-seed result, so replication remains important.

The complete saved result is
[here](results/rtj_prime_absa_task_listwise_test01_cap075_5pct/stark_prime_rtj_integrated_seed7.json).

## Experimental protocol

The experiment uses the public biomedical portion of
[STaRK](https://github.com/snap-stanford/stark):

- 129,375 candidate entities;
- 8,100,498 typed PrimeKG edges;
- 6,162 official training queries; and
- the official validation and `test-0.1` splits.

The protocol is:

1. Retrieve exactly 100 candidates per query using cosine similarity from
   `sentence-transformers/all-MiniLM-L12-v2`.
2. Freeze those candidates. Graph traversal cannot add, remove, or replace a
   candidate.
3. Build one relational RT-J record for each query-candidate pair.
4. Train only a small relevance head on **308 official training queries
   (5%)**. Gold answers absent from the frozen top 100 are never injected.
5. Select the context design and correction bound on a fixed 100-query
   validation subset.
6. Apply the selected model to all 280 `test-0.1` queries.

Test candidate Hit@100 is 43.21%, and mean answer Recall@100 is 35.43%. This
fixed candidate coverage is the shared ceiling for both rows in the result
table.

## RT-J context

Each candidate is represented as a small relational database neighborhood:

```text
relevance prediction (masked target)
├── query
└── candidate entity
    ├── candidate text and numeric features
    ├── relation fact 1 ── neighbor entity 1
    ├── relation fact 2 ── neighbor entity 2
    ├── relation fact 3 ── neighbor entity 3
    ├── relation fact 4 ── neighbor entity 4
    └── relation fact 5 ── neighbor entity 5
```

The prediction row contains query and candidate foreign-key cells plus a
masked `is relevant candidate` target. Every prediction cell structurally
links to the query and candidate rows. Each relation row links to both its
candidate and neighbor entity rows.

The context includes raw 384-dimensional embeddings for:

- the natural-language query;
- candidate name, type/source, and detail fields;
- five query-selected relation facts;
- the corresponding neighbor entity names; and
- schema and column names describing every cell.

It also includes numeric features for:

- initial L12 similarity and rank percentile;
- query similarity to candidate name, type/source, and detail fields;
- log incoming and outgoing graph degree; and
- query similarity to each fact, neighbor, relation type, and direction.

The frozen RT-J backbone produces the masked prediction-row representation. A
66,817-parameter head learns a listwise relevance correction from this
representation and the explicit features. The final direct score is:

```text
score(candidate) = L12_similarity + 0.075 * tanh(RT-J_feature_correction)
```

The bound was selected on validation. It allows local reranking while
preventing the small supervised head from replacing the frozen retrieval
ordering wholesale.

## Exact paper-compatible models

The experiment uses exactly:

- embedding model: `sentence-transformers/all-MiniLM-L12-v2`;
- RT-J checkpoint: `stanford-star/rt-j/regression`; and
- raw, unnormalized 384-dimensional vectors as RT-J text-cell inputs.

These embeddings are not interchangeable with other MiniLM variants.
Normalized copies are used only for cosine retrieval and similarity features;
RT-J receives the original raw vectors expected by the checkpoint.

## Real benchmark contexts

These are examples saved from the reported test run, not synthetic
illustrations.

### ABLIM1

> Which gene or protein is engaged in DCC-mediated attractive signaling, can
> bind to actin filaments, and belongs to the actin-binding LIM protein family?

Gold candidate: `ABLIM1`.

Selected graph facts:

- `incoming relation: DCC mediated attractive signaling interacts with this entity`
- `outgoing relation: this entity interacts with DCC mediated attractive signaling`
- `incoming relation: actin filament binding interacts with this entity`
- `incoming relation: actin cytoskeleton interacts with this entity`
- `outgoing relation: this entity interacts with actin filament binding`

The context preserves that the DCC-signaling and actin-binding evidence joins
at the same candidate.

### Cerebral lymphoma

> What subtype of primary central nervous system lymphoma arises primarily in
> the cerebral hemispheres as a distinct neuropathological condition?

Gold candidate: `cerebral lymphoma`.

Selected graph facts:

- `outgoing relation: this entity parent-child primary central nervous system lymphoma`
- `incoming relation: primary central nervous system lymphoma parent-child this entity`
- `outgoing relation: this entity parent-child cerebral hemisphere cancer`
- `incoming relation: cerebral hemisphere cancer parent-child this entity`

The candidate connects the disease hierarchy and anatomical constraint in one
relational record.

### Congenital syphilis

> What condition related to syphilis might necessitate treatment using
> Procaine benzylpenicillin for a patient?

Gold candidate: `congenital syphilis`.

Selected graph facts:

- `incoming relation: syphilis parent-child this entity`
- `incoming relation: Procaine benzylpenicillin indication this entity`
- `outgoing relation: this entity parent-child syphilis`
- `outgoing relation: this entity indication Procaine benzylpenicillin`
- `incoming relation: Benzylpenicillin indication this entity`

This context joins a disease-hierarchy constraint with drug-indication
evidence.

## Official leaderboard reference

The relevant official reference points on this split are:

| Rank if inserted by MRR | Method | Hit@1 | Hit@5 | Recall@20 | MRR |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-4 reranker | 18.28% | 37.28% | 34.05% | 26.55% |
| 2 | Claude 3 reranker | 17.79% | 36.90% | 35.57% | 26.27% |
| 3 | GritLM-7b | 16.79% | 34.29% | 41.11% | 24.99% |
| 4 | Multi-ada-002 | 15.36% | 32.86% | 40.99% | 23.70% |
| 5 | Ada-002 | 15.36% | 31.07% | 37.88% | 23.50% |
| 6 | BM25 | 13.93% | 31.07% | 32.84% | 21.68% |
| 7 | Voyage-L2-instruct | 12.14% | 31.42% | 37.34% | 21.23% |
| 8 | ColBERTv2 | 15.00% | 26.07% | 27.78% | 19.98% |
| 9 | QAGNN | 7.14% | 17.14% | 32.95% | 16.27% |
| **10** | **FK-linked RT-J feature ranker** | **10.36%** | **21.43%** | **25.81%** | **16.17%** |
| 11 | LLM2Vec | 9.29% | 20.70% | 25.54% | 15.00% |
| 12 | DPR | 5.00% | 23.57% | 30.50% | 13.50% |
| 13 | ANCE | 6.78% | 16.15% | 17.07% | 11.42% |

Official values come from the public
[STaRK leaderboard](https://huggingface.co/spaces/snap-stanford/stark-leaderboard).
This experiment is not an official submission, so rank 10 is an inserted
reference position. The leaderboard also mixes sparse, dense, graph, 7B, and
proprietary systems; it is not an architecture-controlled comparison.

## Reproduce

Create an environment and install the Python dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Clone the RT-J paper implementation at the revision used for this result. The
benchmark reads it from `vendor/relational-transformer` by default; set
`RT_SOURCE` to use another location.

```bash
mkdir -p vendor
git clone https://github.com/stanford-star/relational-transformer \
  vendor/relational-transformer
git -C vendor/relational-transformer checkout \
  e729b4dfd06375833f097340fa1604722d01496e
```

Download STaRK-PrimeKG:

```bash
python download_stark_prime.py
```

Train on the 5% slice and validate the selected task-row ranker:

```bash
python benchmark_rtj_stark.py \
  --dataset prime \
  --candidate-mode l12 \
  --context-shape star \
  --prediction-row task \
  --context-expression base \
  --eval-split val \
  --test-queries 100 \
  --train-fraction 0.05 \
  --conditions linked \
  --facts 5 \
  --rerank-k 100 \
  --listwise-negatives 8 \
  --listwise-batch-groups 4 \
  --train-scope rank_head \
  --rank-objective listwise \
  --epochs 5 \
  --lr 0.0003 \
  --residual-cap 0.05 \
  --model-dir artifacts/rtj_prime_absa_task_listwise_val_5pct \
  --results results/rtj_prime_absa_task_listwise_val100_5pct \
  --save-scores
```

Evaluate the saved model using the validation-selected `0.075` bound:

```bash
python benchmark_rtj_stark.py \
  --dataset prime \
  --candidate-mode l12 \
  --context-shape star \
  --prediction-row task \
  --context-expression base \
  --eval-split test-0.1 \
  --test-queries 100000 \
  --train-fraction 0.05 \
  --conditions linked \
  --facts 5 \
  --rerank-k 100 \
  --listwise-negatives 8 \
  --listwise-batch-groups 4 \
  --train-scope rank_head \
  --rank-objective listwise \
  --epochs 5 \
  --lr 0.0003 \
  --residual-cap 0.075 \
  --eval-batch 64 \
  --model-dir artifacts/rtj_prime_absa_task_listwise_val_5pct \
  --results results/rtj_prime_absa_task_listwise_test01_cap075_5pct \
  --load-models \
  --save-scores
```

The implementation is [benchmark_rtj_stark.py](benchmark_rtj_stark.py). On
macOS, where PyTorch lacks FlexAttention backward support on CPU/MPS, the
script uses mathematically equivalent dense masked attention with the same
RT-J weights and masks.

## Scope of the claim

This result establishes that an RT-J feature ranker can improve a completely
fixed L12 candidate ordering without hybrid retrieval or post-hoc fusion. It
does not establish a new state of the art, and one training seed is not enough
to settle the size of the gain. Candidate coverage is also the largest
remaining ceiling: improving retrieval may raise absolute scores, but that
would be a separate experiment and cannot be credited to RT-J reranking.
