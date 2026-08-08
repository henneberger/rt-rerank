# RT-J as a feature reranker

This repository tests one claim:

> With retrieval and candidate coverage fixed, can RT-J use text, numeric
> features, and relational structure to produce a better ranking?

On all 280 queries in the STaRK-PrimeKG `test-0.1` split, the direct RT-J
feature ranker improves frozen MiniLM-L12 retrieval from **14.51% to 16.17%
MRR**, from **8.21% to 10.36% Hit@1**, and from **23.00% to 25.81%
Recall@20**.

On a separate closed-world STaRK-Amazon pilot, the validation-selected ranker
improves held-out MRR from **53.12% to 54.64%** and Hit@1 from **42.06% to
44.39%** over 214 test queries. This Amazon result uses a fixed random sample
of 25,000 products and is therefore evidence about reranking, not an official
leaderboard submission.

There is no hybrid search or result-list fusion. Every reported condition uses
the same frozen top-100 candidates. RT-J assigns one direct score to each
query-candidate record using the paper-compatible embeddings and checkpoint.

## PrimeKG result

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

## BM25 as an RT-J context feature

`--bm25-context` adds lexical relevance without changing retrieval. The
candidate set remains the exact frozen L12 top 100: BM25 cannot add, remove,
or reorder candidates directly. Each RT-J record receives one corpus-normalized
BM25 score for the candidate document and one score for each selected linked
entity (at most five in the reported PrimeKG star context). These are numeric
cells attached to the candidate and graph-neighbor rows, not a second result
list or hybrid-search score.

In a controlled 100-query PrimeKG validation run, adding only these BM25 cells
to the 5%-training RT-J configuration changed MRR from **12.56% to 13.12%**,
Hit@5 from **22% to 25%**, and Recall@20 from **25.95% to 28.83%**. This is a
validation result, not the reported held-out PrimeKG score; a test run is still
required before replacing the main result.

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

## Amazon held-out pilot

The Amazon experiment tests the same direct-reranking claim at a tractable
scale. A seed-7 random sample fixes 25,000 candidate products before query
filtering. Their one-hop `also_buy` and `also_view` neighborhoods expand the
context graph to 88,626 nodes and 149,257 real directed edges. Context-only
neighbors can provide features but can never enter the ranked candidate list.

The retained benchmark slices contain 2,202 training, 190 validation, and 214
test queries with at least one answer in the fixed universe. The model trains
on 550 queries (25%), selects the correction bound on validation, and is
reported once on all 214 separate test queries.

| Direct ranking | Hit@1 | Hit@5 | Hit@10 | Recall@20 | MRR | MRR@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen MiniLM-L12 | 42.06% | **66.82%** | **74.77%** | **81.62%** | 53.12% | 52.23% | 56.16% |
| **FK-linked RT-J feature ranker** | **44.39%** | 66.36% | 74.30% | 81.39% | **54.64%** | **53.71%** | **57.12%** |

The paired MRR improvement is **+1.53 percentage points**, bootstrap 95%
confidence interval **[+0.20, +3.00] points** (`p=0.029`). MRR@10 improves by
**+1.49 points**, CI **[+0.15, +3.00]** (`p=0.035`). Hit@10 and Recall@20 are
slightly lower, so this is specifically an improvement in top-ranking quality,
not every retrieval metric.

The selected context uses hierarchical query-clause rows, candidate text and
numeric features, up to eight query-selected relation facts, four textual
fields from linked neighbor products, and explicit relation/direction cells.
A balanced binary relevance objective prevents the near-constant correction
observed with listwise training on this slice. The final direct score is:

```text
score(product) = L12_similarity + 0.0375 * tanh(RT-J_feature_correction)
```

The complete held-out result and per-candidate scores are saved in
[results/rtj_amazon_closed25k_star_hrel_bce_test214_25pct_cap0375](results/rtj_amazon_closed25k_star_hrel_bce_test214_25pct_cap0375).

### Amazon spot checks

These examples come from the held-out run. Every displayed relation was
checked against the processed edge list; none was generated from text.

#### Direct relational win: ski goggles

> What are some high-quality ski goggles that would complement my recently
> purchased Dragon Alliance Goggle DX_Violet_Purple Ion?

Gold candidate: `Dragon Alliance Rouge Ski Goggles`, moved from frozen L12
rank **2** to RT-J rank **1**.

Selected facts include:

- `also_buy -> Dragon Alliance Goggle DX_Violet_Purple Ion`
- `also_buy -> Dragon Alliance D1 OTG Structure Ski Goggles`
- `also_buy -> Dragon Alliance Rogue Petal Ski Goggles`
- `also_view -> Dragon Alliance Rogue Petal Ski Goggles`

The graph contains a direct `also_buy` edge from the gold candidate to the
exact product named in the query. This is the clearest qualitative example of
relational evidence correcting the text-only order.

#### Graph-rich knife versus graph-empty knife

> What's a good neck knife for outdoor activities such as camping and fishing?
> It needs to have a sharp blade, come with a protective case, and I'm okay if
> it has a thicker handle.

Gold candidate `Schrade SCHF46 Full Tang Neck Knife` moved from rank **13** to
**8**. Its text describes a high-carbon blade, wrapped handle, sheath,
camping, and outdoor survival. Its verified context includes:

- `incoming also_view <- Schrade SCH406 Full Tang Fixed Blade Neck Knife`
- `incoming also_view <- Rothco Neck Knife with Sheath`
- `outgoing also_view -> Schrade SCHF55 Outdoor Survival/Camping Knife`
- `outgoing also_view -> Schrade SCHF5SM Mini Neck Knife`

A second gold answer, `Valor Neck Knife Tarpon Bay 6.5 in w/case`, moved from
rank **15** to **40**. It has no graph facts and almost no stored metadata.
RT-J therefore prefers the well-described, relationally supported gold answer;
for the query as a whole, the first relevant result moves into the top 10.

#### Semantically useful snorkel neighborhood

> I'm looking for a swim training snorkel that has a noticeable difference in
> fit with and without a swimming cap. The one I currently have always needs
> tape to keep it steady. Any suggestions?

Gold candidate `MP Michael Phelps Focus Restrictor, Neon` moved from rank
**17** to **13**. Its verified context includes:

- `incoming also_view <- Aqua Sphere Michael Phelps Race Swim Cap`
- `incoming also_view <- MP Michael Phelps Focus Swim Snorkel`
- `outgoing also_buy -> MP Michael Phelps Focus Swim Snorkel`
- `outgoing also_view -> FINIS Snorkel Dry Top`
- `outgoing also_buy -> Kraken Aquatics Swimmer's Snorkel`

The neighborhood covers both unusual parts of the query: swim caps and
training snorkels. The direction is sensible, although the answer remains
outside the top 10.

#### Edge-free control

> Can you suggest a digital compass with dual alarms available on Amazon?

Gold candidate `Digital Compass Clip-blue` remains rank **4 -> 4** and has no
selected graph facts. Its product text already contains an electronic compass,
four alarms, dual-time mode, timer, and chronograph, so the ranker leaves a
strong textual result alone.

#### Genuine failure: precise dimensions get overridden

> Looking for a carabiner clip around 9.1cm x 4cm x 0.8cm in size that opens
> and closes with ease. It should also be suitable for outdoor activities like
> hiking and camping.

Frozen L12 ranks the gold `Climbing Hook Lock Carabiner Clip` first. Its stored
size is `10 x 4 x 0.8cm`, and its description explicitly mentions smooth
opening, hiking, and camping. RT-J moves it to rank **2** and instead ranks
`Large Clip Hook Aluminum Carabiner` first, despite its `13.8 x 8.3 x 1cm`
size and `NON LOAD BEARING` warning. Neither candidate has selected graph
facts. This is a real case where the learned feature correction hurts a
precise textual match.

#### Context-selection limitation found by the audit

The graph edges and FK links are valid, but the spot check exposed one
implementation limitation. With candidate-only embedding enabled,
context-only neighbor products are encoded after fact selection. Their titles
therefore do not participate in the query-conditioned selection score, even
though RT-J receives the selected fact text afterward.

The water-purifier example illustrates the effect. Its gold `SteriPEN Ultra
Portable Water Purifier` moves from rank **46** to **27** and receives useful
facts involving `SteriPen Aqua UV Water Purifier`, `SteriPen Ultra`, and
`Potable Aqua Water Purification Treatment`, but also weak facts involving
insect repellent, a spoon, and trekking poles. Encoding neighbor titles before
fact selection is the most direct next improvement.

### Amazon leaderboard reference

Inserted by raw MRR beside the official full synthesized-test baselines, the
pilot would appear third:

| Visual rank | Method | Hit@1 | Hit@5 | Recall@20 | MRR |
|---:|---|---:|---:|---:|---:|
| 1 | ColBERTv2 | 46.10% | 66.02% | 53.44% | 55.51% |
| 2 | BM25 | 44.94% | 67.42% | 53.77% | 55.30% |
| **3†** | **RT-J feature reranker pilot** | **44.39%** | **66.36%** | **81.39%** | **54.64%** |
| 4 | GritLM-7b | 42.08% | 66.87% | 56.52% | 53.46% |
| 5 | Voyage-L2-instruct | 40.93% | 64.37% | 54.28% | 51.60% |
| 6 | Multi-ada-002 | 40.07% | 64.98% | 55.12% | 51.55% |
| 7 | Ada-002 | 39.16% | 62.73% | 53.29% | 50.35% |
| 8 | ANCE | 30.96% | 51.06% | 41.95% | 40.66% |
| 9 | QAGNN | 26.56% | 50.01% | 52.05% | 37.75% |
| 10 | LLM2Vec | 21.74% | 41.65% | 33.22% | 31.47% |
| 11 | DPR | 15.29% | 47.93% | 44.49% | 30.20% |

**†This is a visual reference, not a valid leaderboard rank.** The official
systems rank all 957,192 Amazon products over the complete query split. The
pilot ranks 25,000 products and evaluates only queries with an answer in that
fixed universe; its unusually high Recall@20 reflects that conditional
protocol. A full-corpus run is required before claiming an official position.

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

For the Amazon pilot, first place the complete STaRK-Amazon files under
`data/stark-amazon`, then construct the fixed candidate universe and its
one-hop context graph:

```bash
python prepare_amazon_pilot.py \
  --source data/stark-amazon \
  --output data/stark-amazon-pilot25k \
  --candidates 25000 \
  --seed 7
```

Train the validation-selected Amazon ranker by replacing `--eval-split test`
with `--eval-split val`, omitting `--load-models`, and using a validation
results directory. Evaluate the frozen selection on the held-out pilot test:

```bash
python benchmark_rtj_stark.py \
  --dataset amazon \
  --data-root data/stark-amazon-pilot25k \
  --artifacts artifacts/amazon_pilot25k \
  --single-field-doc \
  --encode-candidates-only \
  --candidate-mode l12 \
  --context-shape star \
  --prediction-row task \
  --context-expression hierarchical_relational \
  --facts 8 \
  --neighbor-fields 4 \
  --eval-split test \
  --test-queries 214 \
  --train-fraction 0.25 \
  --conditions linked \
  --rerank-k 50 \
  --listwise-negatives 12 \
  --train-scope rank_head \
  --rank-objective balanced_bce \
  --epochs 12 \
  --lr 0.0003 \
  --residual-cap 0.0375 \
  --model-dir artifacts/amazon_pilot25k/rtj_amazon_star_hrel_bce_val_25pct \
  --load-models \
  --results results/rtj_amazon_closed25k_star_hrel_bce_test214_25pct_cap0375 \
  --save-scores
```

The implementation is [benchmark_rtj_stark.py](benchmark_rtj_stark.py). On
macOS, where PyTorch lacks FlexAttention backward support on CPU/MPS, the
script uses mathematically equivalent dense masked attention with the same
RT-J weights and masks.

## Scope of the claim

These experiments establish that an RT-J feature ranker can improve a
completely fixed L12 candidate ordering without hybrid retrieval or post-hoc
fusion. PrimeKG provides the official-split result; Amazon provides additional
held-out evidence within a sampled universe. They do not establish a new state
of the art, and one training seed is not enough to settle the size of either
gain. Candidate coverage is also the largest remaining ceiling: improving
retrieval may raise absolute scores, but that would be a separate experiment
and cannot be credited to RT-J reranking.
