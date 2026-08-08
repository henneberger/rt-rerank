"""Controlled text-context vs relational reranking on STaRK-PrimeKG.

The experiment uses BGE retrieval to produce the same top-k candidate set for
every condition. It then compares:

* base: candidate's own text only;
* context: the candidate plus one-hop facts serialized as text, including a
  chunked late-interaction control;
* relational: exactly the same one-hop facts kept in typed relation slots.

All learned scorers use the same HistGradientBoostingClassifier and official
STaRK train/test splits. Gold answers are injected only into training pairs,
never into evaluation candidate sets.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pathlib
import pickle
import random
import re
import time
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import HistGradientBoostingClassifier


RELATIONS = [
    "ppi", "carrier", "enzyme", "target", "transporter", "contraindication",
    "indication", "off-label use", "synergistic interaction", "associated with",
    "parent-child", "phenotype absent", "phenotype present", "side effect",
    "interacts with", "linked to", "expression present", "expression absent",
]


def flatten(value: Any) -> str:
    if isinstance(value, dict):
        return "; ".join(f"{k}: {flatten(v)}" for k, v in value.items()
                         if not str(k).startswith("_") and str(v) not in {"", "nan", "None"})
    if isinstance(value, (list, tuple)):
        return ", ".join(flatten(v) for v in value[:20])
    return str(value)


def own_text(info: dict[str, Any], max_chars: int = 400) -> str:
    text = f"name: {info.get('name', '')}. type: {info.get('type', '')}. "
    details = flatten(info.get("details", {}))
    if details:
        text += f"details: {details}"
    return text[:max_chars]


def load_ids(path: pathlib.Path) -> list[int]:
    return [int(x) for x in path.read_text().splitlines() if x.strip()]


def batched(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def encode(model: SentenceTransformer, texts: list[str], batch_size: int = 256) -> np.ndarray:
    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype(np.float32)


def topk_candidates(query_emb: np.ndarray, node_emb: np.ndarray, k: int,
                    batch_size: int = 16) -> np.ndarray:
    result = np.empty((len(query_emb), k), dtype=np.int32)
    for start in range(0, len(query_emb), batch_size):
        scores = query_emb[start:start + batch_size] @ node_emb.T
        idx = np.argpartition(scores, -k, axis=1)[:, -k:]
        vals = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(-vals, axis=1)
        result[start:start + len(idx)] = np.take_along_axis(idx, order, axis=1)
    return result


def collect_relation_slots(
    selected: set[int], edge_index: np.ndarray, edge_types: np.ndarray,
    node_info: dict[int, dict[str, Any]], edge_type_dict: dict[int, str], cap: int,
) -> dict[int, list[str]]:
    """Build deterministic typed one-hop text slots, treating PrimeKG as undirected."""
    slots: dict[int, list[list[str]]] = {
        node: [[] for _ in RELATIONS] for node in selected
    }
    relation_to_col = {name: i for i, name in enumerate(RELATIONS)}
    selected_mask = np.zeros(len(node_info), dtype=bool)
    selected_mask[list(selected)] = True

    def add_rows(centers: np.ndarray, neighbors: np.ndarray, rels: np.ndarray) -> None:
        for center, neighbor, rel_id in zip(centers.tolist(), neighbors.tolist(), rels.tolist()):
            rel_name = edge_type_dict[int(rel_id)]
            values = slots[int(center)][relation_to_col[rel_name]]
            if len(values) < cap:
                name = str(node_info[int(neighbor)].get("name", ""))
                if name and name not in values:
                    values.append(name)

    src, dst = edge_index
    mask = selected_mask[src]
    add_rows(src[mask], dst[mask], edge_types[mask])
    mask = selected_mask[dst]
    add_rows(dst[mask], src[mask], edge_types[mask])

    rendered: dict[int, list[str]] = {}
    for node, by_relation in slots.items():
        rendered[node] = [
            (f"relation {RELATIONS[i]}: " + ", ".join(names)) if names else ""
            for i, names in enumerate(by_relation)
        ]
    return rendered


def build_feature_store(
    selected: list[int], slots: dict[int, list[str]], own_texts: list[str],
    own_emb: np.ndarray, model: SentenceTransformer, model_name: str,
    artifact_dir: pathlib.Path,
) -> dict[str, np.ndarray]:
    signature = hashlib.sha1(
        (model_name + "|" + ",".join(map(str, selected)) + f"|{len(selected)}").encode()
    ).hexdigest()[:12]
    cache = artifact_dir / f"context_features_{signature}.npz"
    if cache.exists():
        print(f"load cache: {cache}")
        loaded = np.load(cache)
        return {k: loaded[k] for k in loaded.files}

    flat_texts, segment_texts, segment_owner, segment_rel = [], [], [], []
    for row, node in enumerate(selected):
        rel_slots = [s for s in slots[node] if s]
        flat_texts.append((own_texts[node] + " " + " ".join(rel_slots))[:6000])
        segment_texts.append(own_texts[node])
        segment_owner.append(row)
        segment_rel.append(-1)
        for rel_idx, text in enumerate(slots[node]):
            if text:
                segment_texts.append(text)
                segment_owner.append(row)
                segment_rel.append(rel_idx)

    print(f"encoding {len(flat_texts):,} flat contexts and {len(segment_texts):,} matched segments")
    flat_emb = encode(model, flat_texts).astype(np.float16)
    segment_emb = encode(model, segment_texts).astype(np.float16)
    store = {
        "selected": np.asarray(selected, np.int32),
        "flat_emb": flat_emb,
        "segment_emb": segment_emb,
        "segment_owner": np.asarray(segment_owner, np.int32),
        "segment_rel": np.asarray(segment_rel, np.int8),
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **store)
    return store


def features_for_pairs(
    query_emb: np.ndarray, query_rows: np.ndarray, candidate_ids: np.ndarray,
    node_emb: np.ndarray, store: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return matched context features and nested relation-slot features."""
    selected = store["selected"]
    lookup = np.full(len(node_emb), -1, dtype=np.int32)
    lookup[selected] = np.arange(len(selected), dtype=np.int32)
    local = lookup[candidate_ids]
    q = query_emb[query_rows]
    base = np.einsum("ij,ij->i", q, node_emb[candidate_ids])
    flat = np.einsum("ij,ij->i", q, store["flat_emb"][local].astype(np.float32))

    owner = store["segment_owner"]
    rel = store["segment_rel"]
    seg_emb = store["segment_emb"].astype(np.float32)
    # Segment rows are emitted contiguously by owner. Offsets avoid an
    # accidental O(num_candidates * num_segments) scan here.
    counts = np.bincount(owner, minlength=len(selected))
    offsets = np.concatenate([[0], np.cumsum(counts)])

    chunk_stats = np.zeros((len(candidate_ids), 3), np.float32)
    rel_scores = np.full((len(candidate_ids), len(RELATIONS)), -1.0, np.float32)
    rel_present = np.zeros_like(rel_scores)
    for i, (qi, local_id) in enumerate(zip(q, local)):
        seg_idx = np.arange(offsets[int(local_id)], offsets[int(local_id) + 1])
        sims = seg_emb[seg_idx] @ qi
        relation_mask = rel[seg_idx] >= 0
        relation_sims = sims[relation_mask]
        if len(relation_sims):
            ordered = np.sort(relation_sims)[::-1]
            chunk_stats[i] = [ordered[0], ordered[:min(3, len(ordered))].mean(), ordered.mean()]
            rel_ids = rel[seg_idx][relation_mask].astype(int)
            rel_scores[i, rel_ids] = relation_sims
            rel_present[i, rel_ids] = 1.0
        else:
            chunk_stats[i] = -1.0

    context = np.column_stack([base, flat, chunk_stats])
    relational = np.column_stack([context, rel_scores, rel_present])
    return context, relational


def rank_metrics(scores: np.ndarray, candidates: np.ndarray,
                 answers: list[set[int]], k: int = 10) -> dict[str, np.ndarray]:
    metrics = {name: np.zeros(len(scores), np.float64)
               for name in ("mrr@10", "hit@10", "recall@10", "ndcg@10",
                            "hit@1", "hit@5", "recall@20", "mrr")}
    for i in range(len(scores)):
        order = np.argsort(-scores[i], kind="stable")
        ranked = candidates[i, order]
        hits = np.asarray([int(x) in answers[i] for x in ranked], dtype=float)
        hits_at_k = hits[:k]
        hit_pos = np.flatnonzero(hits)
        metrics["hit@10"][i] = float(bool(hits_at_k.any()))
        metrics["mrr@10"][i] = (1.0 / (hit_pos[0] + 1)
                                  if len(hit_pos) and hit_pos[0] < k else 0.0)
        metrics["recall@10"][i] = hits_at_k.sum() / max(1, len(answers[i]))
        dcg = sum(h / math.log2(j + 2) for j, h in enumerate(hits_at_k))
        ideal_n = min(k, len(answers[i]))
        idcg = sum(1.0 / math.log2(j + 2) for j in range(ideal_n))
        metrics["ndcg@10"][i] = dcg / idcg
        metrics["hit@1"][i] = hits[:1].max(initial=0.0)
        metrics["hit@5"][i] = hits[:5].max(initial=0.0)
        metrics["recall@20"][i] = hits[:20].sum() / max(1, len(answers[i]))
        metrics["mrr"][i] = 1.0 / (hit_pos[0] + 1) if len(hit_pos) else 0.0
    return metrics


def bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int = 7,
                    iterations: int = 5000) -> tuple[float, float, float, float]:
    delta = a - b
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(iterations, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Paired random-sign permutation test against a zero mean difference.
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(iterations, len(delta)))
    null = (signs * delta).mean(axis=1)
    p = (np.count_nonzero(np.abs(null) >= abs(delta.mean())) + 1) / (iterations + 1)
    return float(delta.mean()), float(lo), float(hi), float(p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path("data/stark-prime"))
    parser.add_argument("--artifacts", type=pathlib.Path, default=pathlib.Path("artifacts"))
    parser.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L12-v2")
    parser.add_argument("--train-queries", type=int, default=1500)
    parser.add_argument("--test-queries", type=int, default=280)
    parser.add_argument("--eval-split", choices=("test-0.1", "human"), default="test-0.1")
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--train-negatives", type=int, default=20)
    parser.add_argument("--neighbors-per-relation", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()

    processed = args.data_root / "skb/processed"
    with (processed / "node_info.pkl").open("rb") as f:
        node_info = pickle.load(f)
    with (processed / "edge_type_dict.pkl").open("rb") as f:
        edge_type_dict = pickle.load(f)
    edge_index = torch.load(processed / "edge_index.pt", map_location="cpu").numpy()
    edge_types = torch.load(processed / "edge_types.pt", map_location="cpu").numpy()
    qa = pd.read_csv(args.data_root / "qa/stark_qa/stark_qa.csv").set_index("id")
    train_ids = load_ids(args.data_root / "qa/split/train.index")[:args.train_queries]
    if args.eval_split == "human":
        test_qa = pd.read_csv(
            args.data_root / "qa/stark_qa/stark_qa_human_generated_eval.csv"
        ).set_index("id")
        test_ids = test_qa.index.tolist()[:args.test_queries]
    else:
        test_qa = qa
        test_ids = load_ids(args.data_root / "qa/split/test-0.1.index")[:args.test_queries]
    queries = ([str(qa.loc[qid, "query"]) for qid in train_ids] +
               [str(test_qa.loc[qid, "query"]) for qid in test_ids])
    answers = ([set(map(int, ast.literal_eval(str(qa.loc[qid, "answer_ids"]))))
                for qid in train_ids] +
               [set(map(int, ast.literal_eval(str(test_qa.loc[qid, "answer_ids"]))))
                for qid in test_ids])

    model = SentenceTransformer(args.model, local_files_only=True)
    print(f"model={args.model} device={model.device}; nodes={len(node_info):,}; edges={len(edge_types):,}")
    model_slug = re.sub(r"[^a-z0-9]+", "_", args.model.lower()).strip("_")
    node_cache = args.artifacts / f"node_embeddings_{model_slug}_fp16.npy"
    own_texts = [own_text(node_info[i]) for i in range(len(node_info))]
    if node_cache.exists():
        print(f"load cache: {node_cache}")
        node_emb = np.load(node_cache).astype(np.float32)
    else:
        print(f"encoding {len(own_texts):,} node documents")
        node_emb = encode(model, own_texts).astype(np.float16)
        np.save(node_cache, node_emb)
        node_emb = node_emb.astype(np.float32)
    query_emb = encode(model, queries, batch_size=128)

    print(f"retrieving top {args.candidate_k} candidates for {len(queries):,} queries")
    candidates = topk_candidates(query_emb, node_emb, args.candidate_k)
    n_train = len(train_ids)
    train_candidates: list[list[int]] = []
    for i in range(n_train):
        gold = sorted(answers[i])
        negatives = [int(x) for x in candidates[i] if int(x) not in answers[i]][:args.train_negatives]
        train_candidates.append(gold + negatives)
    selected = sorted(set(candidates[n_train:].ravel().tolist()) |
                      {x for rows in train_candidates for x in rows})
    print(f"building matched contexts for {len(selected):,} unique rerank candidates")
    slots = collect_relation_slots(set(selected), edge_index, edge_types, node_info,
                                   edge_type_dict, args.neighbors_per_relation)
    store = build_feature_store(
        selected, slots, own_texts, node_emb, model, args.model, args.artifacts
    )

    train_q_rows, train_cands, labels = [], [], []
    for qrow, cand_list in enumerate(train_candidates):
        for cand in cand_list:
            train_q_rows.append(qrow)
            train_cands.append(cand)
            labels.append(int(cand in answers[qrow]))
    train_context, train_rel = features_for_pairs(
        query_emb, np.asarray(train_q_rows), np.asarray(train_cands), node_emb, store)
    labels_arr = np.asarray(labels)
    print(f"training pairs={len(labels):,}; positives={labels_arr.sum():,}")

    common = dict(max_iter=160, learning_rate=0.08, max_leaf_nodes=15,
                  l2_regularization=1.0, class_weight="balanced", random_state=args.seed)
    context_model = HistGradientBoostingClassifier(**common).fit(train_context, labels_arr)
    relation_model = HistGradientBoostingClassifier(**common).fit(train_rel, labels_arr)

    test_candidates = candidates[n_train:]
    qrows = np.repeat(np.arange(n_train, len(queries)), args.candidate_k)
    cand_flat = test_candidates.ravel()
    test_context, test_rel = features_for_pairs(query_emb, qrows, cand_flat, node_emb, store)
    base_scores = test_context[:, 0].reshape(len(test_ids), args.candidate_k)
    context_scores = context_model.predict_proba(test_context)[:, 1].reshape(base_scores.shape)
    relation_scores = relation_model.predict_proba(test_rel)[:, 1].reshape(base_scores.shape)

    # Falsification: preserve values and flat context features, but attach typed
    # relation slots to the wrong candidate within each query.
    shuffled_rel = test_rel.copy().reshape(len(test_ids), args.candidate_k, -1)
    rng = np.random.default_rng(args.seed)
    relational_start = test_context.shape[1]
    for row in shuffled_rel:
        perm = rng.permutation(args.candidate_k)
        row[:, relational_start:] = row[perm, relational_start:]
    shuffled_scores = relation_model.predict_proba(
        shuffled_rel.reshape(-1, shuffled_rel.shape[-1]))[:, 1].reshape(base_scores.shape)

    test_answers = answers[n_train:]
    conditions = {
        "base_text": base_scores,
        "extra_context": context_scores,
        "typed_relations": relation_scores,
        "shuffled_relations": shuffled_scores,
    }
    per_query = {name: rank_metrics(score, test_candidates, test_answers)
                 for name, score in conditions.items()}
    candidate_recall = np.mean([
        len(set(row) & gold) / max(1, len(gold))
        for row, gold in zip(test_candidates, test_answers)
    ])
    candidate_hit = np.asarray([bool(set(row) & gold)
                                for row, gold in zip(test_candidates, test_answers)])

    summary: dict[str, Any] = {
        "config": vars(args) | {"data_root": str(args.data_root), "artifacts": str(args.artifacts)},
        "dataset": {"name": "STaRK-PrimeKG", "queries": len(test_ids),
                    "nodes": len(node_info), "edges": len(edge_types),
                    "eval_split": args.eval_split,
                    f"candidate_recall@{args.candidate_k}": candidate_recall,
                    f"candidate_hit@{args.candidate_k}": float(candidate_hit.mean())},
        "metrics": {}, "metrics_given_candidate_hit": {}, "paired_tests": {},
        "elapsed_seconds": time.time() - started,
    }
    for name, metrics in per_query.items():
        summary["metrics"][name] = {metric: float(values.mean())
                                    for metric, values in metrics.items()}
        summary["metrics_given_candidate_hit"][name] = {
            metric: float(values[candidate_hit].mean()) if candidate_hit.any() else float("nan")
            for metric, values in metrics.items()
        }
    for metric in ("mrr@10", "hit@10", "recall@10", "ndcg@10"):
        for left, right in (("typed_relations", "extra_context"),
                            ("typed_relations", "base_text"),
                            ("typed_relations", "shuffled_relations")):
            delta, lo, hi, p = bootstrap_delta(
                per_query[left][metric], per_query[right][metric], args.seed)
            summary["paired_tests"][f"{left}-{right}:{metric}"] = {
                "mean_delta": delta, "ci95": [lo, hi], "permutation_p": p,
            }

    out = args.results / f"stark_prime_{args.eval_split}_seed{args.seed}.json"
    out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
