"""Fixed-candidate RT-J feature reranking on STaRK knowledge bases.

Pure, exact MiniLM-L12 retrieval freezes the top-100 candidates. Matched flat
and FK-linked RT-J rankers receive identical text and numeric feature cells.
An ABSA-inspired variant places the masked relevance target on a task row
linked to separate query and candidate parents.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import pathlib
import pickle
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import bm25s
from sentence_transformers import SentenceTransformer

from benchmark_stark_prime import (
    bootstrap_delta,
    flatten,
    load_ids,
    rank_metrics,
)


RT_SOURCE = pathlib.Path(os.environ.get(
    "RT_SOURCE",
    pathlib.Path(__file__).resolve().parent / "vendor/relational-transformer",
))
if str(RT_SOURCE) not in sys.path:
    sys.path.insert(0, str(RT_SOURCE))

# The paper repository's macOS demo uses the eager flex-attention functions;
# compiled flex attention has no CPU/MPS lowering on this platform.
import torch.nn.attention.flex_attention as _fa  # noqa: E402
import rt.model as _rt_model  # noqa: E402

_rt_model.flex_attention = _fa.flex_attention


def _create_block_mask_eager(*args, **kwargs):
    kwargs["_compile"] = False
    return _fa.create_block_mask(*args, **kwargs)


_rt_model.create_block_mask = _create_block_mask_eager


def _dense_block_mask(mask, **kwargs):
    """Keep the already-materialized boolean mask instead of packing it."""
    return mask


def _dense_masked_attention(self, x, block_mask, kv_sizes):
    """Differentiable equivalent of RT-J MaskedAttention for CPU/MPS.

    PyTorch FlexAttention supports backward only on CUDA. These benchmark
    contexts are tiny, so dense masked attention is both exact and cheap.
    """
    batch, seq, _ = x.shape
    q = self.wq(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.wk(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
    v = self.wv(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
    q = self.q_norm(q); k = self.k_norm(k)
    q = q * self.scale * torch.log(kv_sizes.clamp_min(1.0).transpose(1, 2).unsqueeze(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) / self.head_dim
    mask = block_mask[:, None, :, :]
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    weights = torch.where(mask.any(dim=-1, keepdim=True), weights, torch.zeros_like(weights))
    attended = torch.matmul(weights, v.to(q.dtype)).transpose(1, 2).reshape(batch, seq, -1)
    attended = (2 * torch.sigmoid(self.wg(x))) * attended
    return self.wo(attended)


_rt_model._make_block_mask = _dense_block_mask
_rt_model.MaskedAttention.forward = _dense_masked_attention

from rt.checkpoints import load_rt_model  # noqa: E402


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
CHECKPOINT = "stanford-star/rt-j/regression"
MAX_F2P = 5
SEM_NUMBER, SEM_TEXT = 0, 1
SCHEMA_COLUMNS = [
    "relevance target", "text value", "initial embedding score",
    "initial embedding rank percentile", "query name similarity",
    "query type and source similarity", "query first detail similarity",
    "query second detail similarity", "log outgoing degree",
    "log incoming degree", "query fact similarity",
    "query neighbor similarity", "query relation type similarity",
    "query direction similarity",
    "query text", "entity name", "entity type and source",
    "entity first detail", "entity second detail", "relation fact",
    "graph hop distance",
    "query id of relevance predictions", "candidate id of relevance predictions",
    "is relevant candidate",
    "query clause", "complete entity document", "fine detail chunk",
    "medium detail chunk", "coarse detail chunk", "neighbor detail",
    "relation label", "relation direction",
    "query chunk similarity",
    "normalized BM25 candidate document relevance",
    "normalized BM25 linked entity relevance",
]


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def detail_chunks(info: dict[str, Any], chars: int = 400) -> list[str]:
    details = flatten(info.get("details", {}))
    return [details[i:i + chars] for i in range(0, min(len(details), chars * 2), chars)]


def entity_name(info: dict[str, Any]) -> str:
    return str(info.get("name") or info.get("DisplayName") or info.get("title") or
               info.get("OriginalTitle") or "")


def entity_fields(info: dict[str, Any]) -> list[str]:
    name = entity_name(info)
    if "asin" in info:
        categories = flatten(info.get("category", []))
        features = flatten(info.get("feature", []))
        description = flatten(info.get("description", []))
        fields = [
            f"title: {name}",
            f"brand: {info.get('brand', '')}; category: {categories}",
            f"features: {features[:400]}",
            f"description: {description[:400]}",
        ]
        return [field if field.split(":", 1)[-1].strip() else "" for field in fields]
    if info.get("details"):
        detail_text = flatten(info.get("details", {}))
    elif info.get("abstract"):
        detail_text = str(info["abstract"])
    else:
        detail_text = ""
    chunks = [detail_text[i:i + 400] for i in range(0, min(len(detail_text), 800), 400)]
    fields = [
        f"name: {name}",
        f"type: {info.get('type', '')}; source: {info.get('source', '')}",
    ] + [f"details: {chunk}" for chunk in chunks]
    return (fields + [""] * 4)[:4]


def entity_document(info: dict[str, Any]) -> str:
    """Compact entity document for scalable exact-L12 retrieval."""
    if "asin" in info:
        fields = entity_fields(info)
        # Keep the million-product cache tractable while retaining the query
        # attributes most often used by STaRK-Amazon: title, brand, category,
        # product features, and description.
        return "\n".join(field for field in fields if field)[:800]
    return "\n".join(field for field in entity_fields(info) if field)


def query_clauses(query: str) -> list[str]:
    """Deterministic semantic-ish query chunks beneath the full query row."""
    parts = re.split(r"(?<=[,;?])\s+|\s+(?:and|or|including|that|which)\s+", query)
    return [part.strip(" ,;?") for part in parts if len(part.strip(" ,;?")) >= 12][:6]


def entity_text_hierarchy(info: dict[str, Any]) -> list[tuple[int, str]]:
    """Multi-resolution chunks with schema IDs encoding their scale."""
    document = entity_document(info)
    detail = flatten(info.get("details", {}))
    rows: list[tuple[int, str]] = [(25, document[:1600])] if document else []
    for size, column, limit in ((96, 26, 4), (256, 27, 3), (512, 28, 2)):
        rows.extend((column, detail[start:start + size])
                    for start in range(0, min(len(detail), size * limit), size)
                    if detail[start:start + size].strip())
    # Repeated identical strings at different resolutions add no information.
    seen = set()
    return [(column, text) for column, text in rows
            if not (text in seen or seen.add(text))]


def load_bm25_index(node_info: dict[int, dict[str, Any]], cache: pathlib.Path):
    """Load or build a full-document BM25 index for retrieval or features."""
    docs = [entity_document(node_info[i]) for i in range(len(node_info))]
    retriever = bm25s.BM25()
    if cache.exists():
        print(f"load BM25 index: {cache}")
        retriever = bm25s.BM25.load(cache, load_corpus=False)
    else:
        print("indexing official-style PrimeKG documents with bm25s")
        retriever.index(bm25s.tokenize(docs))
        retriever.save(cache)
    return retriever


def retrieve_bm25(queries: list[str], node_info: dict[int, dict[str, Any]],
                  k: int, cache: pathlib.Path | None = None,
                  ) -> tuple[np.ndarray, np.ndarray]:
    cache = cache or pathlib.Path("artifacts/bm25_prime_positions")
    retriever = load_bm25_index(node_info, cache)
    ids, scores = retriever.retrieve(bm25s.tokenize(queries), k=k)
    return np.asarray(ids, np.int32), np.asarray(scores, np.float32)


def score_bm25_context(
    queries: list[str], node_info: dict[int, dict[str, Any]],
    needed_by_query: list[set[int]], cache: pathlib.Path,
) -> dict[tuple[int, int], float]:
    """Score only context nodes while retaining corpus-wide BM25 statistics.

    Each query is scored against the full index, but only nodes present in its
    frozen reranking records are retained. Log normalization by the query's
    corpus maximum maps non-negative BM25 scores into [0, 1].
    """
    retriever = load_bm25_index(node_info, cache)
    tokenized = bm25s.tokenize(
        queries, return_ids=False, show_progress=False, allow_empty=True,
    )
    result: dict[tuple[int, int], float] = {}
    print(f"scoring BM25 context features for {len(queries):,} queries")
    for qi, (tokens, needed) in enumerate(zip(tokenized, needed_by_query)):
        if not needed:
            continue
        if not tokens:
            result.update(((qi, node), 0.0) for node in needed)
            continue
        all_scores = np.asarray(retriever.get_scores(tokens), np.float32)
        denominator = float(np.log1p(max(0.0, float(all_scores.max()))))
        nodes = np.fromiter(sorted(needed), dtype=np.int32)
        values = np.maximum(all_scores[nodes], 0.0)
        values = (np.log1p(values) / denominator if denominator > 0 else
                  np.zeros_like(values))
        result.update(((qi, int(node)), float(value))
                      for node, value in zip(nodes, values))
    return result


def encode_raw(model: SentenceTransformer, texts: list[str], batch_size: int = 256) -> np.ndarray:
    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=False,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype(np.float32)


def load_or_encode_fields(
    model: SentenceTransformer, node_info: dict[int, dict[str, Any]], cache: pathlib.Path,
    single_field: bool = False, batch_size: int = 256,
    encode_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if cache.exists():
        print(f"load cache: {cache}")
        data = np.load(cache)
        return data["emb"].astype(np.float32), data["present"]
    field_count = 1 if single_field else 4
    texts, present = [], np.zeros((len(node_info), field_count), bool)
    encode_nodes = (np.flatnonzero(encode_mask) if encode_mask is not None else
                    np.arange(len(node_info)))
    for node in encode_nodes:
        fields = ([entity_document(node_info[node])] if single_field else
                  entity_fields(node_info[node]))
        for col, text in enumerate(fields):
            present[node, col] = bool(text)
            texts.append(text or "missing")
    if single_field:
        print(f"encoding {len(texts):,} compact entity documents with {EMBEDDING_MODEL}")
        encoded = encode_raw(model, texts, batch_size=batch_size).astype(np.float16)
        emb = np.zeros((len(node_info), 1, encoded.shape[-1]), np.float16)
        emb[encode_nodes, 0] = encoded
        np.savez_compressed(cache, emb=emb, present=present)
        return emb.astype(np.float32), present
    unique_texts = list(dict.fromkeys(texts))
    text_to_idx = {text: i for i, text in enumerate(unique_texts)}
    inverse = np.asarray([text_to_idx[text] for text in texts], np.int32)
    print(f"encoding {len(unique_texts):,} unique entity field cells "
          f"({len(texts):,} total) with {EMBEDDING_MODEL}")
    unique_emb = encode_raw(model, unique_texts)
    emb = unique_emb[inverse].reshape(len(node_info), field_count, -1).astype(np.float16)
    np.savez_compressed(cache, emb=emb, present=present)
    return emb.astype(np.float32), present


@dataclass
class DirectedGraph:
    out_offsets: np.ndarray
    out_neighbors: np.ndarray
    out_rel: np.ndarray
    in_offsets: np.ndarray
    in_neighbors: np.ndarray
    in_rel: np.ndarray

    def outgoing(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.out_offsets[node:node + 2]
        return self.out_neighbors[a:b], self.out_rel[a:b]

    def incoming(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.in_offsets[node:node + 2]
        return self.in_neighbors[a:b], self.in_rel[a:b]


def build_graph(edge_index: np.ndarray, edge_types: np.ndarray, n_nodes: int) -> DirectedGraph:
    src, dst = edge_index.astype(np.int32, copy=False)

    def index(centers: np.ndarray, neighbors: np.ndarray):
        order = np.argsort(centers, kind="stable")
        counts = np.bincount(centers, minlength=n_nodes)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return offsets, neighbors[order].astype(np.int32), edge_types[order].astype(np.int8)

    print("indexing directed graph adjacency")
    out = index(src, dst)
    inc = index(dst, src)
    return DirectedGraph(*out, *inc)


def retrieve_multivector(query_norm: np.ndarray, fields_norm: np.ndarray,
                         present: np.ndarray, k: int, batch_size: int = 128,
                         return_scores: bool = False,
                         candidate_mask: np.ndarray | None = None):
    # Large heterogeneous graphs (notably MAG) contain many nodes that are not
    # legal answer candidates.  Compact before the dense matmul instead of
    # scoring every node and masking afterward; map the top-k rows back to the
    # original graph IDs before returning them.
    candidate_ids = None
    if candidate_mask is not None and not np.all(candidate_mask):
        candidate_ids = np.flatnonzero(candidate_mask).astype(np.int32)
        fields_norm = fields_norm[candidate_ids]
        present = present[candidate_ids]
    result = np.empty((len(query_norm), k), np.int32)
    result_scores = np.empty((len(query_norm), k), np.float32)
    for start in range(0, len(query_norm), batch_size):
        q = query_norm[start:start + batch_size]
        best = np.full((len(q), len(fields_norm)), -1.0, np.float32)
        for field in range(fields_norm.shape[1]):
            scores = q @ fields_norm[:, field].T
            scores[:, ~present[:, field]] = -1.0
            best = np.maximum(best, scores)
        idx = np.argpartition(best, -k, axis=1)[:, -k:]
        vals = np.take_along_axis(best, idx, axis=1)
        order = np.argsort(-vals, axis=1)
        ranked = np.take_along_axis(idx, order, axis=1)
        result[start:start + len(q)] = (candidate_ids[ranked]
                                         if candidate_ids is not None else ranked)
        result_scores[start:start + len(q)] = np.take_along_axis(vals, order, axis=1)
    return (result, result_scores) if return_scores else result


def graph_aware_candidates(
    query_norm: np.ndarray, fields_norm: np.ndarray, raw_fields: np.ndarray,
    graph: DirectedGraph, rel_raw: np.ndarray, dir_raw: np.ndarray,
    present: np.ndarray, candidate_k: int, base_k: int, seed_k: int, graph_k: int,
    lexical: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """RRF union of multi-vector retrieval and directed expansion from name seeds."""
    base = retrieve_multivector(query_norm, fields_norm, present, base_k)
    name_norm = fields_norm[:, 0]
    seed_idx = np.empty((len(query_norm), seed_k), np.int32)
    for start in range(0, len(query_norm), 128):
        seed_scores = query_norm[start:start + 128] @ name_norm.T
        idx = np.argpartition(seed_scores, -seed_k, axis=1)[:, -seed_k:]
        vals = np.take_along_axis(seed_scores, idx, axis=1)
        seed_idx[start:start + len(seed_scores)] = np.take_along_axis(
            idx, np.argsort(-vals, axis=1), axis=1
        )

    result = np.empty((len(query_norm), candidate_k), np.int32)
    rrf_scores = np.empty((len(query_norm), candidate_k), np.float32)
    for qi, q in enumerate(query_norm):
        graph_score: dict[int, float] = {}
        for seed in seed_idx[qi]:
            seed = int(seed)
            nbrs, rels = graph.outgoing(seed)
            if len(nbrs):
                # Candidate has an incoming edge from the query-matched seed.
                vec = raw_fields[seed, 0][None] + rel_raw[rels] + dir_raw[1]
                scores = normalize(vec) @ q
                if len(scores) > graph_k:
                    keep = np.argpartition(scores, -graph_k)[-graph_k:]
                    nbrs, scores = nbrs[keep], scores[keep]
                for cand, score in zip(nbrs.tolist(), scores.tolist()):
                    graph_score[cand] = max(graph_score.get(cand, -1.0), score)
            nbrs, rels = graph.incoming(seed)
            if len(nbrs):
                # Candidate has an outgoing edge to the query-matched seed.
                vec = raw_fields[seed, 0][None] + rel_raw[rels] + dir_raw[0]
                scores = normalize(vec) @ q
                if len(scores) > graph_k:
                    keep = np.argpartition(scores, -graph_k)[-graph_k:]
                    nbrs, scores = nbrs[keep], scores[keep]
                for cand, score in zip(nbrs.tolist(), scores.tolist()):
                    graph_score[cand] = max(graph_score.get(cand, -1.0), score)

        graph_rank = sorted(graph_score, key=graph_score.get, reverse=True)[:graph_k]
        fused: dict[int, float] = {}
        for rank, cand in enumerate(base[qi], 1):
            fused[int(cand)] = fused.get(int(cand), 0.0) + 1.0 / (60 + rank)
        for rank, cand in enumerate(graph_rank, 1):
            fused[int(cand)] = fused.get(int(cand), 0.0) + 1.0 / (60 + rank)
        if lexical is not None:
            for rank, cand in enumerate(lexical[qi], 1):
                fused[int(cand)] = fused.get(int(cand), 0.0) + 1.0 / (60 + rank)
        ranked = sorted(fused, key=fused.get, reverse=True)[:candidate_k]
        if len(ranked) < candidate_k:
            ranked.extend(int(x) for x in base[qi] if int(x) not in fused)
            ranked = ranked[:candidate_k]
        result[qi] = ranked
        rrf_scores[qi] = [fused.get(x, 0.0) for x in ranked]
    return result, rrf_scores


def select_facts(
    q_norm: np.ndarray, candidate: int, graph: DirectedGraph,
    raw_fields: np.ndarray, rel_raw: np.ndarray, dir_raw: np.ndarray,
    edge_type_dict: dict[int, str], limit: int,
) -> list[tuple[str, int, int, str]]:
    """Top directed facts by query similarity: (direction, rel_id, neighbor, text)."""
    rows: list[tuple[float, str, int, int]] = []
    for direction, (neighbors, rels), d_idx in (
        ("outgoing", graph.outgoing(candidate), 0),
        ("incoming", graph.incoming(candidate), 1),
    ):
        if not len(neighbors):
            continue
        # Query-conditioned selection uses the same exact L12 component vectors.
        vec = raw_fields[neighbors, 0] + rel_raw[rels] + dir_raw[d_idx]
        scores = normalize(vec) @ q_norm
        if len(scores) > limit:
            keep = np.argpartition(scores, -limit)[-limit:]
        else:
            keep = np.arange(len(scores))
        for i in keep:
            rows.append((float(scores[i]), direction, int(rels[i]), int(neighbors[i])))
    rows.sort(reverse=True)
    out, seen = [], set()
    for _, direction, rel_id, neighbor in rows:
        key = (direction, rel_id, neighbor)
        if key in seen:
            continue
        seen.add(key)
        rel = edge_type_dict[rel_id]
        neighbor_name = entity_name(raw_node_info[neighbor])
        if direction == "outgoing":
            text = f"outgoing relation: this entity {rel} {neighbor_name}"
        else:
            text = f"incoming relation: {neighbor_name} {rel} this entity"
        out.append((direction, rel_id, neighbor, text))
        if len(out) == limit:
            break
    return out


@dataclass(frozen=True)
class GraphFact:
    """One real PrimeKG edge represented as a relational junction row."""

    source: int
    relation: int
    target: int
    hop: int
    score: float
    text: str


def select_subgraph_facts(
    q_norm: np.ndarray, candidate: int, graph: DirectedGraph,
    raw_fields: np.ndarray, rel_raw: np.ndarray,
    edge_type_dict: dict[int, str], first_hop: int,
    second_hop_per_node: int, max_edges: int, reverse_symmetric: bool,
) -> list[GraphFact]:
    """Query-ranked two-hop BFS, following the RT context-sampling pattern.

    Reverse-symmetrized graphs are traversed once. Directed graphs are expanded
    through both incoming and outgoing adjacency while retaining true source
    and target orientation in the relation text.
    """

    seen_edges: set[tuple[int, int, int]] = set()

    def incident(center: int, hop: int, limit: int) -> list[GraphFact]:
        candidates: list[tuple[int, int, int]] = []
        out_neighbors, out_relations = graph.outgoing(center)
        candidates.extend((center, int(relation), int(neighbor))
                          for neighbor, relation in zip(out_neighbors, out_relations))
        if not reverse_symmetric:
            in_neighbors, in_relations = graph.incoming(center)
            candidates.extend((int(neighbor), int(relation), center)
                              for neighbor, relation in zip(in_neighbors, in_relations))
        if not candidates:
            return []
        sources = np.asarray([row[0] for row in candidates], np.int32)
        relations = np.asarray([row[1] for row in candidates], np.int32)
        targets = np.asarray([row[2] for row in candidates], np.int32)
        other = np.where(sources == center, targets, sources)
        vectors = raw_fields[center, 0] + raw_fields[other, 0] + rel_raw[relations]
        scores = normalize(vectors) @ q_norm
        order = np.argsort(-scores, kind="stable")
        chosen: list[GraphFact] = []
        for index in order:
            source, relation, target = candidates[index]
            neighbor = target if source == center else source
            if source == target:
                continue
            edge_key = ((min(source, target), relation, max(source, target))
                        if reverse_symmetric else (source, relation, target))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            left = entity_name(raw_node_info[source])
            right = entity_name(raw_node_info[target])
            relation_name = edge_type_dict[relation]
            chosen.append(GraphFact(
                source=source, relation=relation, target=target, hop=hop,
                score=float(scores[index]),
                text=f"relation: {left} -- {relation_name} --> {right}",
            ))
            if len(chosen) == limit:
                break
        return chosen

    first = incident(candidate, 1, first_hop)
    if max_edges <= len(first) or second_hop_per_node <= 0:
        return first[:max_edges]

    # RT-J's released sampler uses a breadth cap at each BFS level. Here the
    # query similarity supplies the deterministic within-level priority.
    second: list[GraphFact] = []
    for node in dict.fromkeys(
        fact.target if fact.source == candidate else fact.source for fact in first
    ):
        second.extend(incident(node, 2, second_hop_per_node))
    second.sort(key=lambda fact: (-fact.score, fact.source, fact.relation, fact.target))
    return first + second[:max(0, max_edges - len(first))]


# Set in main; select_facts stays cheap without copying the large metadata dict.
raw_node_info: dict[int, dict[str, Any]] = {}


@dataclass
class Context:
    node: list[int]
    parents: list[list[int]]
    col: list[int]
    table: list[int]
    sem: list[int]
    target: list[bool]
    number: list[float]
    text: list[np.ndarray]
    colvec: list[np.ndarray]


def build_context(
    query_emb: np.ndarray, candidate: int, facts: list[tuple[str, int, int, str]],
    fact_emb: dict[str, np.ndarray], raw_fields: np.ndarray, present: np.ndarray,
    schema_emb: np.ndarray, linked: bool, link_mode: str = "join",
    candidate_features: list[float] | None = None,
    fact_features: list[list[float]] | None = None,
    prediction_row: str = "candidate",
    query_chunk_embs: list[np.ndarray] | None = None,
    candidate_chunk_embs: list[tuple[int, np.ndarray, float | None]] | None = None,
    neighbor_fields: int = 1,
    relation_embeddings: tuple[np.ndarray, np.ndarray] | None = None,
    candidate_bm25_score: float | None = None,
    fact_bm25_scores: list[float] | None = None,
) -> Context:
    c = Context([], [], [], [], [], [], [], [], [])

    def add(node: int, parents: list[int], col: int, sem: int, *, table=0,
            target=False, number=0.0, text=None):
        c.node.append(node); c.parents.append(parents); c.col.append(col); c.table.append(table)
        c.sem.append(sem); c.target.append(target); c.number.append(number)
        c.text.append(np.zeros(384, np.float32) if text is None else text)
        c.colvec.append(schema_emb[col])

    query_node, candidate_node, task_node = 0, 1, 2_000_001
    add(query_node, [], 14 if prediction_row == "task" else 1,
        SEM_TEXT, table=1 if prediction_row == "task" else 0, text=query_emb)
    if prediction_row == "task":
        task_parents = [query_node, candidate_node]
        add(task_node, task_parents, 21, SEM_TEXT, table=0, text=query_emb)
        add(task_node, task_parents, 22, SEM_TEXT, table=0,
            text=raw_fields[candidate, 0])
        add(task_node, task_parents, 23, SEM_NUMBER, table=0, target=True)
    else:
        add(candidate_node, [], 0, SEM_NUMBER, target=True)
    for index, chunk_emb in enumerate(query_chunk_embs or []):
        add(2_100_000 + index, [query_node], 24, SEM_TEXT, table=4,
            text=chunk_emb)
    for field in range(raw_fields.shape[1]):
        if present[candidate, field]:
            add(candidate_node, [], 1, SEM_TEXT,
                table=2 if prediction_row == "task" else 0,
                text=raw_fields[candidate, field])
    for offset, value in enumerate(candidate_features or []):
        add(candidate_node, [], 2 + offset, SEM_NUMBER,
            table=2 if prediction_row == "task" else 0, number=float(value))
    if candidate_bm25_score is not None:
        add(candidate_node, [], 33, SEM_NUMBER,
            table=2 if prediction_row == "task" else 0,
            number=float(candidate_bm25_score))
    for index, (column, chunk_emb, chunk_score) in enumerate(candidate_chunk_embs or []):
        chunk_node = 2_200_000 + index
        add(chunk_node, [candidate_node], column, SEM_TEXT, table=5,
            text=chunk_emb)
        if chunk_score is not None:
            add(chunk_node, [candidate_node], 32, SEM_NUMBER, table=5,
                number=float(chunk_score))
    for i, (direction, relation, neighbor, text) in enumerate(facts):
        edge_node, neighbor_node = 10 + i, 100 + i
        edge_parents: list[int] = []
        if linked and link_mode == "join":
            edge_parents = [candidate_node, neighbor_node]
        elif linked and direction == "outgoing":
            # The candidate row owns an FK pointing to the neighbor.
            edge_node, edge_parents = candidate_node, [neighbor_node]
        elif linked:
            # The neighbor row owns the reverse FK pointing to the candidate.
            edge_node, edge_parents = neighbor_node, [candidate_node]
        add(edge_node, edge_parents, 1, SEM_TEXT,
            table=3 if prediction_row == "task" else 0, text=fact_emb[text])
        if relation_embeddings is not None:
            relation_raw, direction_raw = relation_embeddings
            direction_id = 0 if direction == "outgoing" else 1
            add(edge_node, edge_parents, 30, SEM_TEXT, table=3,
                text=relation_raw[relation])
            add(edge_node, edge_parents, 31, SEM_TEXT, table=3,
                text=direction_raw[direction_id])
        if fact_features is not None:
            for offset, value in enumerate(fact_features[i]):
                add(edge_node, edge_parents, 10 + offset, SEM_NUMBER,
                    table=3 if prediction_row == "task" else 0,
                    number=float(value))
        if fact_bm25_scores is not None:
            add(neighbor_node, [], 34, SEM_NUMBER,
                table=2 if prediction_row == "task" else 0,
                number=float(fact_bm25_scores[i]))
        for field in range(min(neighbor_fields, raw_fields.shape[1])):
            if present[neighbor, field]:
                add(neighbor_node, [], 1 if field == 0 else 29, SEM_TEXT,
                    table=2 if prediction_row == "task" else 0,
                    text=raw_fields[neighbor, field])
    return c


def build_subgraph_context(
    query_emb: np.ndarray, candidate: int, facts: list[GraphFact],
    fact_emb: dict[str, np.ndarray], raw_fields: np.ndarray, present: np.ndarray,
    schema_emb: np.ndarray, linked: bool,
    candidate_features: list[float], fact_features: list[list[float]],
    neighbor_fields: int,
    prediction_row: str = "candidate",
    candidate_bm25_score: float | None = None,
    fact_bm25_scores: list[float] | None = None,
) -> Context:
    """Build entity rows plus edge-table rows with real endpoint foreign keys."""
    c = Context([], [], [], [], [], [], [], [], [])

    def add(node: int, parents: list[int], col: int, table: int, sem: int, *,
            target: bool = False, number: float = 0.0, text=None) -> None:
        c.node.append(node); c.parents.append(parents); c.col.append(col); c.table.append(table)
        c.sem.append(sem); c.target.append(target); c.number.append(number)
        c.text.append(np.zeros(384, np.float32) if text is None else text)
        c.colvec.append(schema_emb[col])

    entity_node = lambda entity: int(entity) + 1
    query_node = 2_000_000
    task_node = 2_000_001
    edge_node_base = 1_000_000

    add(query_node, [], 14, 0, SEM_TEXT, text=query_emb)
    if prediction_row == "task":
        task_parents = [query_node, entity_node(candidate)]
        add(task_node, task_parents, 21, 0, SEM_TEXT, text=query_emb)
        add(task_node, task_parents, 22, 0, SEM_TEXT, text=raw_fields[candidate, 0])
        add(task_node, task_parents, 23, 0, SEM_NUMBER, target=True)
    else:
        add(entity_node(candidate), [], 0, 1, SEM_NUMBER, target=True)
    for field in range(raw_fields.shape[1]):
        if present[candidate, field]:
            add(entity_node(candidate), [], 15 + field, 1, SEM_TEXT,
                text=raw_fields[candidate, field])
    for offset, value in enumerate(candidate_features):
        add(entity_node(candidate), [], 2 + offset, 1, SEM_NUMBER, number=float(value))
    if candidate_bm25_score is not None:
        add(entity_node(candidate), [], 33, 1, SEM_NUMBER,
            number=float(candidate_bm25_score))

    # One entity row per unique graph node. Repeated edges point to the same
    # row identity instead of duplicating a neighbor cell for every fact.
    graph_entities = sorted({fact.source for fact in facts} | {fact.target for fact in facts})
    for entity in graph_entities:
        if entity == candidate:
            continue
        for field in range(min(raw_fields.shape[1], neighbor_fields)):
            if present[entity, field]:
                add(entity_node(entity), [], 15 + field, 1, SEM_TEXT,
                    text=raw_fields[entity, field])

    for index, fact in enumerate(facts):
        edge_node = edge_node_base + index
        parents = ([entity_node(fact.source), entity_node(fact.target)] if linked else [])
        add(edge_node, parents, 19, 2, SEM_TEXT, text=fact_emb[fact.text])
        for offset, value in enumerate(fact_features[index]):
            add(edge_node, parents, 10 + offset, 2, SEM_NUMBER, number=float(value))
        add(edge_node, parents, 20, 2, SEM_NUMBER, number=fact.hop / 2.0)
        if fact_bm25_scores is not None:
            add(edge_node, parents, 34, 2, SEM_NUMBER,
                number=float(fact_bm25_scores[index]))
    return c


def collate(contexts: list[Context], device: str) -> dict[str, torch.Tensor]:
    # Fixed padding bounds MPS graph-shape caching during long listwise runs.
    # Three-fact feature contexts fit in 40 cells; padding is masked exactly.
    batch, seq = len(contexts), max(40, max(len(c.node) for c in contexts))
    node = torch.zeros(batch, seq, dtype=torch.long)
    parents = torch.full((batch, seq, MAX_F2P), -1, dtype=torch.long)
    col = torch.zeros(batch, seq, dtype=torch.long)
    table = torch.zeros(batch, seq, dtype=torch.long)
    sem = torch.zeros(batch, seq, dtype=torch.long)
    target = torch.zeros(batch, seq, dtype=torch.bool)
    padding = torch.ones(batch, seq, dtype=torch.bool)
    number = torch.zeros(batch, seq, 1)
    text = torch.zeros(batch, seq, 384)
    colvec = torch.zeros(batch, seq, 384)
    for b, c in enumerate(contexts):
        n = len(c.node)
        node[b, :n] = torch.tensor(c.node)
        col[b, :n] = torch.tensor(c.col); table[b, :n] = torch.tensor(c.table)
        sem[b, :n] = torch.tensor(c.sem); target[b, :n] = torch.tensor(c.target)
        padding[b, :n] = False
        number[b, :n, 0] = torch.tensor(c.number)
        text[b, :n] = torch.from_numpy(np.asarray(c.text, np.float32))
        colvec[b, :n] = torch.from_numpy(np.asarray(c.colvec, np.float32))
        for s, values in enumerate(c.parents):
            parents[b, s, :min(MAX_F2P, len(values))] = torch.tensor(values[:MAX_F2P])
    zeros = torch.zeros_like(number)
    return {k: v.to(device) for k, v in {
        "node_idxs": node, "f2p_nbr_idxs": parents, "col_name_idxs": col,
        "table_name_idxs": table, "is_padding": padding, "sem_types": sem,
        "is_targets": target, "number_values": number,
        "datetime_values": zeros.clone(), "boolean_values": zeros.clone(),
        "text_values": text, "col_name_values": colvec,
    }.items()}


def model_scores(model, contexts: list[Context], device: str) -> torch.Tensor:
    batch = collate(contexts, device)
    if isinstance(model, RTJRankingHead):
        return model(batch, contexts)
    _, output, _, sorted_targets = model(batch, return_embeddings=False)
    return (output["number"].squeeze(-1) * sorted_targets).sum(dim=1)


class RTJRankingHead(torch.nn.Module):
    """Residual relevance head over RT-J embeddings and explicit features.

    The exact L12 candidate similarity is the starting score.  The learned term
    is a single RT-J-based correction, so this remains a direct reranker rather
    than a post-hoc interpolation of separately ranked result lists.
    """

    def __init__(self, rt_model, residual_cap: float = 0.05,
                 bm25_context: bool = False):
        super().__init__()
        self.rt = rt_model
        self.residual_cap = residual_cap
        self.bm25_context = bm25_context
        for parameter in self.rt.parameters():
            parameter.requires_grad = False
        self.ranking_head = torch.nn.Sequential(
            torch.nn.Linear(512 + 8 + int(bm25_context), 128), torch.nn.GELU(),
            torch.nn.Linear(128, 1),
        )
        torch.nn.init.zeros_(self.ranking_head[-1].weight)
        torch.nn.init.zeros_(self.ranking_head[-1].bias)

    def encode_rank_features(self, batch, contexts: list[Context]) -> torch.Tensor:
        embeddings = self.rt(batch, return_embeddings=True)
        sort_keys = batch["col_name_idxs"].masked_fill(
            batch["is_padding"], torch.iinfo(batch["col_name_idxs"].dtype).max
        )
        sort_idxs = sort_keys.argsort(dim=-1, stable=True)
        sorted_targets = batch["is_targets"].gather(1, sort_idxs)
        target_embedding = (embeddings * sorted_targets[..., None]).sum(dim=1)
        explicit = torch.zeros(
            len(contexts), 8 + int(self.bm25_context),
            device=target_embedding.device,
        )
        for row, context in enumerate(contexts):
            for col, value in zip(context.col, context.number):
                if 2 <= col <= 9:
                    explicit[row, col - 2] = value
                elif self.bm25_context and col == 33:
                    explicit[row, 8] = value
        return torch.cat([target_embedding, explicit], dim=-1)

    def score_rank_features(self, features: torch.Tensor) -> torch.Tensor:
        correction = self.correction_logits(features)
        initial = features[:, 512]
        # Train the preference signal without shrinking its listwise gradient;
        # bound it at inference so 5% supervision can only make local changes
        # to the frozen retriever's score.
        if self.training:
            return initial + correction
        return initial + self.residual_cap * torch.tanh(correction)

    def correction_logits(self, features: torch.Tensor) -> torch.Tensor:
        """Uncalibrated binary relevance logit from frozen RT-J features."""
        return self.ranking_head(features).squeeze(-1)

    def forward(self, batch, contexts: list[Context]) -> torch.Tensor:
        return self.score_rank_features(self.encode_rank_features(batch, contexts))


def configure_train_scope(model, scope: str) -> None:
    if isinstance(model, RTJRankingHead):
        model.train()
        model.rt.eval()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"train scope=rank_head: {trainable:,} parameters")
        return
    for parameter in model.parameters():
        parameter.requires_grad = scope == "full"
    if scope == "head":
        for parameter in model.dec_dict["number"].parameters():
            parameter.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"train scope={scope}: {trainable:,} parameters")
    model.train()


def train_rtj(
    linked: bool, pairs: list[tuple[Context, Context]], device: str,
    epochs: int, batch_pairs: int, lr: float, train_scope: str = "full",
    residual_cap: float = 0.05, bm25_context: bool = False,
):
    model, config = load_rt_model(CHECKPOINT, device=device)
    assert config["embedding_model"] == "all-MiniLM-L12-v2"
    if train_scope == "rank_head":
        model = RTJRankingHead(model, residual_cap, bm25_context).to(device)
    configure_train_scope(model, train_scope)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    rng = np.random.default_rng(7)
    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        losses = []
        for start in range(0, len(order), batch_pairs):
            chosen = order[start:start + batch_pairs]
            contexts = []
            for idx in chosen:
                contexts.extend(pairs[int(idx)])  # positive, negative
            scores = model_scores(model, contexts, device).reshape(-1, 2)
            loss = F.softplus(-(scores[:, 0] - scores[:, 1])).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"{'linked' if linked else 'flat'} epoch {epoch + 1}: pairwise loss={np.mean(losses):.4f}")
    return model.eval()


def train_rtj_listwise(
    linked: bool, groups: list[tuple[list[tuple[int, int]], int]], context_fn,
    device: str, epochs: int, batch_groups: int, lr: float,
    train_scope: str = "full", residual_cap: float = 0.05,
    rank_objective: str = "listwise",
    bm25_context: bool = False,
):
    """Multi-positive listwise loss over every official answer for each query."""
    model, config = load_rt_model(CHECKPOINT, device=device)
    assert config["embedding_model"] == "all-MiniLM-L12-v2"
    if train_scope == "rank_head":
        model = RTJRankingHead(model, residual_cap, bm25_context).to(device)
    configure_train_scope(model, train_scope)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    cached_groups: list[tuple[torch.Tensor, int]] | None = None
    if isinstance(model, RTJRankingHead):
        print("encoding each frozen-backbone training context once")
        flat_contexts: list[Context] = []
        group_spans = []
        for keys, n_pos in groups:
            begin = len(flat_contexts)
            flat_contexts.extend(context_fn(key, linked) for key in keys)
            group_spans.append((begin, len(flat_contexts), n_pos))
        cached_parts = []
        with torch.no_grad():
            for start in range(0, len(flat_contexts), 8):
                chunk = flat_contexts[start:start + 8]
                cached_parts.append(
                    model.encode_rank_features(collate(chunk, device), chunk).cpu()
                )
        all_features = torch.cat(cached_parts)
        cached_groups = [
            (all_features[begin:end], n_pos) for begin, end, n_pos in group_spans
        ]
        print(f"cached {len(all_features):,} RT-J contextual feature vectors")
        del flat_contexts, all_features, cached_parts
        if device == "mps":
            torch.mps.empty_cache()
    rng = np.random.default_rng(7)
    for epoch in range(epochs):
        # Bucket by positive count so each optimizer step has a stable tensor
        # shape. This avoids unbounded MPS graph caching for 1–20 positives.
        batches = []
        for n_pos in sorted({n_pos for _, n_pos in groups}):
            bucket = np.asarray([i for i, (_, count) in enumerate(groups)
                                 if count == n_pos], np.int64)
            bucket = rng.permutation(bucket)
            batches.extend(bucket[start:start + batch_groups]
                           for start in range(0, len(bucket), batch_groups))
        rng.shuffle(batches)
        losses = []
        for batch_idx, chosen in enumerate(batches):
            selected = [groups[int(i)] for i in chosen]
            spans = []
            if cached_groups is not None:
                feature_rows = []
                feature_count = 0
                for index in chosen:
                    features, n_pos = cached_groups[int(index)]
                    begin = feature_count
                    feature_rows.append(features)
                    spans.append((begin, begin + len(features), n_pos))
                    feature_count += len(features)
                joined_features = torch.cat(feature_rows).to(device)
                scores = (model.correction_logits(joined_features)
                          if rank_objective == "balanced_bce"
                          else model.score_rank_features(joined_features))
            else:
                contexts = []
                for keys, n_pos in selected:
                    begin = len(contexts)
                    contexts.extend(context_fn(key, linked) for key in keys)
                    spans.append((begin, len(contexts), n_pos))
                scores = model_scores(model, contexts, device)
            group_losses = []
            for begin, end, n_pos in spans:
                group_scores = scores[begin:end]
                if rank_objective == "balanced_bce":
                    # ABSA-style binary feature-head fitting: give relevant and
                    # irrelevant examples equal mass within every query, while
                    # retaining every official positive in the 5% train slice.
                    positive_loss = F.binary_cross_entropy_with_logits(
                        group_scores[:n_pos], torch.ones_like(group_scores[:n_pos]))
                    negative_loss = F.binary_cross_entropy_with_logits(
                        group_scores[n_pos:], torch.zeros_like(group_scores[n_pos:]))
                    group_losses.append(0.5 * (positive_loss + negative_loss))
                else:
                    group_losses.append(torch.logsumexp(group_scores, dim=0) -
                                        torch.logsumexp(group_scores[:n_pos], dim=0))
            loss = torch.stack(group_losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            del scores, group_losses, loss
            if cached_groups is None:
                del contexts
            if device == "mps" and batch_idx % 20 == 19:
                torch.mps.empty_cache()
        print(f"{'linked' if linked else 'flat'} epoch {epoch + 1}: "
              f"{rank_objective} loss={np.mean(losses):.4f}")
    return model.eval()


@torch.no_grad()
def score_contexts(model, contexts: list[Context], device: str, batch_size: int) -> np.ndarray:
    out = []
    for start in range(0, len(contexts), batch_size):
        out.append(model_scores(model, contexts[start:start + batch_size], device).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def score_context_keys(model, keys: list[tuple[int, int]], context_fn, linked: bool,
                       device: str, batch_size: int) -> np.ndarray:
    out = []
    for batch_idx, start in enumerate(range(0, len(keys), batch_size)):
        contexts = [context_fn(key, linked) for key in keys[start:start + batch_size]]
        scores = model_scores(model, contexts, device).cpu().numpy()
        out.append(scores)
        del contexts, scores
        if device == "mps" and batch_idx % 50 == 49:
            torch.mps.empty_cache()
    return np.concatenate(out)


def ranking_scores(raw: np.ndarray, candidate_k: int, rerank_k: int) -> np.ndarray:
    rows = raw.reshape(-1, rerank_k)
    result = np.zeros((len(rows), candidate_k), np.float32)
    for i, scores in enumerate(rows):
        order = np.argsort(-scores, kind="stable")
        result[i, order] = np.arange(candidate_k, candidate_k - rerank_k, -1)
        result[i, rerank_k:] = np.arange(candidate_k - rerank_k, 0, -1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("prime", "amazon", "mag"), default="prime")
    parser.add_argument("--data-root", type=pathlib.Path)
    parser.add_argument("--artifacts", type=pathlib.Path, default=pathlib.Path("artifacts"))
    parser.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--train-fraction", type=float, default=0.05)
    parser.add_argument("--train-queries", type=int, default=None,
                        help="optional absolute override for smoke tests")
    parser.add_argument("--eval-split", choices=("val", "test", "test-0.1"),
                        default="test-0.1")
    parser.add_argument("--test-queries", type=int, default=280)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--candidate-mode", choices=("l12", "graph"), default="graph",
                        help="freeze pure L12 candidates or use graph expansion")
    parser.add_argument("--rerank-k", type=int, default=50)
    parser.add_argument("--base-k", type=int, default=200)
    parser.add_argument("--seed-k", type=int, default=12)
    parser.add_argument("--graph-k", type=int, default=200)
    parser.add_argument("--bm25-k", type=int, default=0,
                        help="add this many official BM25 candidates to the RRF union")
    parser.add_argument(
        "--bm25-context", action="store_true",
        help="add BM25 candidate/neighbor scores as RT-J features only",
    )
    parser.add_argument("--facts", type=int, default=5)
    parser.add_argument("--context-shape", choices=("star", "subgraph"), default="star",
                        help="one-hop fact star or RT-style query-ranked two-hop BFS")
    parser.add_argument("--prediction-row", choices=("candidate", "task"),
                        default="candidate",
                        help="place the masked target on the candidate or on an ABSA-style task row")
    parser.add_argument(
        "--context-expression",
        choices=("base", "hierarchical", "hierarchical_relational",
                 "selective_hierarchical"),
        default="base",
        help="add multi-scale text rows, optionally with richer relation/neighbor cells",
    )
    parser.add_argument("--first-hop-edges", type=int, default=8)
    parser.add_argument("--second-hop-per-node", type=int, default=2)
    parser.add_argument("--max-graph-edges", type=int, default=24)
    parser.add_argument("--neighbor-fields", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--single-field-doc", action="store_true",
                        help="embed one compact document per node for large SKBs")
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--encode-candidates-only", action="store_true")
    parser.add_argument("--candidate-limit", type=int, default=None,
                        help="fixed seeded candidate-universe sample for closed-world pilots")
    parser.add_argument("--eligible-query-only", action="store_true",
                        help="keep queries with a gold answer in the sampled candidate universe")
    parser.add_argument("--inspect-contexts", type=int, default=3,
                        help="print and save structural audits before training")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hard-negatives", type=int, default=1)
    parser.add_argument("--positives-per-query", type=int, default=1)
    parser.add_argument("--listwise-negatives", type=int, default=0,
                        help="enable multi-positive listwise training with N hard negatives")
    parser.add_argument("--listwise-batch-groups", type=int, default=4)
    parser.add_argument("--batch-pairs", type=int, default=12)
    parser.add_argument("--eval-batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--train-scope", choices=("full", "head", "rank_head"),
                        default="full")
    parser.add_argument("--rank-objective", choices=("listwise", "balanced_bce"),
                        default="listwise",
                        help="objective for the frozen-backbone RT-J feature ranker")
    parser.add_argument("--residual-cap", type=float, default=0.05,
                        help="maximum absolute RT-J correction to the frozen L12 score")
    parser.add_argument("--fusion-alpha", type=float, default=0.8,
                        help="weight on the graph-aware initial rank")
    parser.add_argument("--fusion-alphas", default="",
                        help="optional comma-separated validation sweep")
    parser.add_argument("--conditions", choices=("both", "flat", "linked"), default="both",
                        help="train both controls or one condition for tuning")
    parser.add_argument("--link-mode", choices=("join", "directional"), default="join")
    parser.add_argument("--model-dir", type=pathlib.Path, default=None,
                        help="save/load fine-tuned condition state dicts")
    parser.add_argument("--load-models", action="store_true")
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.rank_objective == "balanced_bce" and args.train_scope != "rank_head":
        parser.error("--rank-objective balanced_bce requires --train-scope rank_head")
    if args.data_root is None:
        args.data_root = pathlib.Path(f"data/stark-{args.dataset}")
    args.artifacts.mkdir(parents=True, exist_ok=True); args.results.mkdir(parents=True, exist_ok=True)
    if args.model_dir is not None:
        args.model_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    started = time.time()

    processed = args.data_root / "skb/processed"
    global raw_node_info
    with (processed / "node_info.pkl").open("rb") as f:
        raw_node_info = pickle.load(f)
    with (processed / "edge_type_dict.pkl").open("rb") as f:
        edge_type_dict = pickle.load(f)
    node_type_path = processed / "node_type_dict.pkl"
    if node_type_path.exists():
        with node_type_path.open("rb") as f:
            node_type_dict = pickle.load(f)
    else:
        node_type_dict = {0: "product"}
    edge_index = torch.load(processed / "edge_index.pt", map_location="cpu").numpy()
    edge_types = torch.load(processed / "edge_types.pt", map_location="cpu").numpy()
    node_types_path = processed / "node_types.pt"
    if node_types_path.exists():
        node_types = torch.load(node_types_path, map_location="cpu").numpy()
    else:
        node_types = np.zeros(len(raw_node_info), np.int8)
    graph = build_graph(edge_index, edge_types, len(raw_node_info))
    reverse_checks = []
    for index in np.linspace(0, len(edge_types) - 1, min(2000, len(edge_types)), dtype=np.int64):
        source, target, relation = (int(edge_index[0, index]), int(edge_index[1, index]),
                                    int(edge_types[index]))
        neighbors, relations = graph.outgoing(target)
        reverse_checks.append(bool(np.any((neighbors == source) & (relations == relation))))
    reverse_counterpart_rate = float(np.mean(reverse_checks))
    print(f"sampled reverse-edge counterpart rate={reverse_counterpart_rate:.3f}")

    candidate_type_names = ({"paper"} if args.dataset == "mag" else
                            {"product"} if args.dataset == "amazon" else
                            set(node_type_dict.values()))
    candidate_type_ids = sorted(index for index, name in node_type_dict.items()
                                if name in candidate_type_names)
    candidate_mask = np.isin(node_types, candidate_type_ids)
    if args.candidate_limit is not None:
        eligible_nodes = np.flatnonzero(candidate_mask)
        if not 0 < args.candidate_limit <= len(eligible_nodes):
            raise ValueError("--candidate-limit must be within the eligible universe")
        sampled = np.random.default_rng(args.seed).choice(
            eligible_nodes, size=args.candidate_limit, replace=False
        )
        candidate_mask[:] = False
        candidate_mask[sampled] = True
    print(f"eligible candidate node types={candidate_type_ids}: "
          f"{candidate_mask.sum():,}/{len(candidate_mask):,} graph nodes")

    qa = pd.read_csv(args.data_root / "qa/stark_qa/stark_qa.csv").set_index("id")
    official_train_ids = load_ids(args.data_root / "qa/split/train.index")
    eval_pool = load_ids(args.data_root / f"qa/split/{args.eval_split}.index")
    answer_for = lambda qid: set(map(
        int, ast.literal_eval(str(qa.loc[qid, "answer_ids"]))))
    if args.eligible_query_only:
        if args.candidate_limit is None:
            raise ValueError("--eligible-query-only requires --candidate-limit")
        universe = set(np.flatnonzero(candidate_mask).tolist())
        official_train_ids = [qid for qid in official_train_ids
                              if answer_for(qid) & universe]
        eval_pool = [qid for qid in eval_pool if answer_for(qid) & universe]
        print(f"closed-world eligible queries: train={len(official_train_ids):,}, "
              f"{args.eval_split}={len(eval_pool):,}")
    reference_train_count = len(load_ids(args.data_root / "qa/split/train.index"))
    train_count = (args.train_queries if args.train_queries is not None else
                   max(1, round(reference_train_count * args.train_fraction)))
    train_count = min(train_count, len(official_train_ids))
    train_rng = np.random.default_rng(args.seed)
    train_ids = train_rng.choice(official_train_ids, size=train_count, replace=False).tolist()
    print(f"training on {len(train_ids)}/{reference_train_count} official train queries "
          f"({len(train_ids) / reference_train_count:.1%})")
    test_ids = eval_pool[:args.test_queries]
    qids = train_ids + test_ids
    queries = [str(qa.loc[qid, "query"]) for qid in qids]
    answers = [answer_for(qid) for qid in qids]

    encoder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    field_cache = (args.artifacts / "rtj_entity_fields_l12_fp16.npz"
                   if args.dataset == "prime" and not args.single_field_doc else
                   args.artifacts / (f"rtj_{args.dataset}_candidate_doc_l12_fp16"
                                     f"{'_sample' + str(args.candidate_limit) + '_seed' + str(args.seed) if args.candidate_limit else ''}.npz"
                                     if args.encode_candidates_only else
                                     f"rtj_{args.dataset}_entity_doc_l12_fp16.npz"))
    raw_fields, present = load_or_encode_fields(
        encoder, raw_node_info, field_cache, args.single_field_doc,
        args.encode_batch_size,
        candidate_mask if args.encode_candidates_only else None,
    )
    fields_norm = normalize(raw_fields)
    query_raw = encode_raw(encoder, queries)
    query_norm = normalize(query_raw)
    relation_names = [edge_type_dict[index] for index in range(max(edge_type_dict) + 1)]
    rel_raw = encode_raw(encoder, [f"relation type: {name}" for name in relation_names])
    dir_raw = encode_raw(encoder, ["outgoing relation", "incoming relation"])
    schema_emb = encode_raw(encoder, SCHEMA_COLUMNS)

    lexical = None
    if args.bm25_k:
        lexical, _ = retrieve_bm25(
            queries, raw_node_info, args.bm25_k,
            args.artifacts / f"bm25_{args.dataset}_positions",
        )

    if args.candidate_mode == "l12":
        if lexical is not None:
            raise ValueError("BM25 is not allowed with frozen L12 candidates")
        candidates, initial_rrf = retrieve_multivector(
            query_norm, fields_norm, present, args.candidate_k, return_scores=True,
            candidate_mask=candidate_mask,
        )
    else:
        candidates, initial_rrf = graph_aware_candidates(
            query_norm, fields_norm, raw_fields, graph, rel_raw, dir_raw,
            present, args.candidate_k, args.base_k, args.seed_k, args.graph_k,
            lexical,
        )
    n_train = len(train_ids)
    test_candidates = candidates[n_train:]
    test_answers = answers[n_train:]
    candidate_hit = np.asarray([bool(set(row) & gold)
                                for row, gold in zip(test_candidates, test_answers)])
    candidate_recall = np.mean([len(set(row) & gold) / max(1, len(gold))
                                for row, gold in zip(test_candidates, test_answers)])
    print(f"{args.candidate_mode} candidate hit@{args.candidate_k}={candidate_hit.mean():.3f}, "
          f"answer recall={candidate_recall:.3f}")

    # Pairwise compatibility path plus a multi-positive listwise path that uses
    # every official answer without duplicating query groups.
    train_pair_keys: list[tuple[tuple[int, int], tuple[int, int]]] = []
    train_listwise_groups: list[tuple[list[tuple[int, int]], int]] = []
    for qi in range(n_train):
        retrieved = set(map(int, candidates[qi]))
        positives = sorted(answers[qi] & retrieved)[:args.positives_per_query]
        if not positives:
            continue
        negatives = [int(x) for x in candidates[qi] if int(x) not in answers[qi]][:args.hard_negatives]
        train_pair_keys.extend(((qi, positive), (qi, negative))
                               for positive in positives for negative in negatives)
        if args.listwise_negatives:
            positives = sorted(answers[qi] & retrieved)
            negatives = [int(x) for x in candidates[qi] if int(x) not in answers[qi]][
                :args.listwise_negatives
            ]
            keys = [(qi, value) for value in positives + negatives]
            train_listwise_groups.append((keys, len(positives)))
    if args.listwise_negatives:
        listwise_contexts = sum(len(keys) for keys, _ in train_listwise_groups)
        print(f"training with {len(train_listwise_groups):,} listwise query groups, "
              f"{listwise_contexts:,} contexts, and all official positives")
    else:
        print(f"training with {len(train_pair_keys):,} positive-hard-negative pairs")
    eval_keys = [(qi, int(cand)) for qi in range(n_train, len(qids))
                 for cand in candidates[qi, :args.rerank_k]]
    if args.listwise_negatives:
        train_keys = {key for keys, _ in train_listwise_groups for key in keys}
    else:
        train_keys = {key for pair in train_pair_keys for key in pair}
    all_keys = train_keys | set(eval_keys)

    query_chunk_embs: dict[int, list[np.ndarray]] = {}
    candidate_chunk_embs: dict[int, list[tuple[int, np.ndarray]]] = {}
    hierarchy_audit: dict[str, Any] = {}
    if args.context_expression != "base":
        query_chunk_text = {qi: query_clauses(queries[qi]) for qi, _ in all_keys}
        candidate_chunk_text = {
            cand: entity_text_hierarchy(raw_node_info[cand]) for _, cand in all_keys
        }
        hierarchy_texts = sorted({text for values in query_chunk_text.values() for text in values} |
                                 {text for values in candidate_chunk_text.values()
                                  for _, text in values})
        print(f"encoding {len(hierarchy_texts):,} unique hierarchical text chunks")
        hierarchy_vectors = encode_raw(encoder, hierarchy_texts)
        hierarchy_emb = dict(zip(hierarchy_texts, hierarchy_vectors))
        query_chunk_embs = {
            qi: [hierarchy_emb[text] for text in values]
            for qi, values in query_chunk_text.items()
        }
        candidate_chunk_embs = {
            cand: [(column, hierarchy_emb[text]) for column, text in values]
            for cand, values in candidate_chunk_text.items()
        }
        hierarchy_audit = {
            "queries": len(query_chunk_embs),
            "mean_query_clauses": float(np.mean([len(v) for v in query_chunk_embs.values()])),
            "candidates": len(candidate_chunk_embs),
            "mean_candidate_chunks": float(np.mean(
                [len(v) for v in candidate_chunk_embs.values()])),
            "chunk_schema_counts": {
                SCHEMA_COLUMNS[column]: sum(column == col for values in candidate_chunk_embs.values()
                                            for col, _ in values)
                for column in (25, 26, 27, 28)
            },
        }
        print("hierarchy audit: " + json.dumps(hierarchy_audit, indent=2))

    print(f"selecting query-conditioned {args.context_shape} contexts for "
          f"{len(all_keys):,} query-candidate pairs")
    if args.context_shape == "subgraph":
        selected_facts = {
            key: select_subgraph_facts(
                query_norm[key[0]], key[1], graph, raw_fields, rel_raw,
                edge_type_dict, args.first_hop_edges, args.second_hop_per_node,
                args.max_graph_edges, reverse_counterpart_rate >= 0.99,
            )
            for key in all_keys
        }
    else:
        selected_facts = {
            key: select_facts(query_norm[key[0]], key[1], graph, raw_fields, rel_raw,
                              dir_raw, edge_type_dict, args.facts)
            for key in all_keys
        }
    bm25_context_scores: dict[tuple[int, int], float] = {}
    if args.bm25_context:
        needed_by_query = [set() for _ in queries]
        for (qi, candidate), facts in selected_facts.items():
            needed_by_query[qi].add(candidate)
            for fact in facts:
                if isinstance(fact, GraphFact):
                    needed_by_query[qi].update((fact.source, fact.target))
                else:
                    needed_by_query[qi].add(fact[2])
        bm25_context_scores = score_bm25_context(
            queries, raw_node_info, needed_by_query,
            args.artifacts / f"bm25_{args.dataset}_positions",
        )
    if args.encode_candidates_only:
        context_entities = sorted({
            node
            for facts in selected_facts.values()
            for fact in facts
            for node in ((fact.source, fact.target)
                         if isinstance(fact, GraphFact) else (fact[2],))
            if not present[node, 0]
        })
        if context_entities:
            print(f"encoding {len(context_entities):,} additional selected graph entities")
            entity_vectors = encode_raw(
                encoder, [entity_document(raw_node_info[node]) for node in context_entities],
                batch_size=args.encode_batch_size,
            )
            raw_fields[context_entities, 0] = entity_vectors
            fields_norm[context_entities, 0] = normalize(entity_vectors)
            present[context_entities, 0] = True
    fact_texts = sorted({(fact.text if isinstance(fact, GraphFact) else fact[3])
                         for facts in selected_facts.values() for fact in facts})
    print(f"encoding {len(fact_texts):,} unique selected edge facts")
    fact_vectors = encode_raw(encoder, fact_texts)
    fact_emb = dict(zip(fact_texts, fact_vectors))
    fact_norm = dict(zip(fact_texts, normalize(fact_vectors)))
    rel_norm = normalize(rel_raw)
    dir_norm = normalize(dir_raw)

    def context(key: tuple[int, int], linked: bool) -> Context:
        qi, cand = key
        positions = np.flatnonzero(candidates[qi] == cand)
        if len(positions):
            rank = int(positions[0])
            initial_score = float(initial_rrf[qi, rank])
            rank_feature = 1.0 - rank / max(1, args.candidate_k - 1)
        else:
            initial_score = float(np.max(fields_norm[cand] @ query_norm[qi]))
            rank_feature = 0.0
        field_sim = fields_norm[cand] @ query_norm[qi]
        field_sim = np.where(present[cand], field_sim, 0.0)
        field_sim = np.pad(field_sim[:4], (0, max(0, 4 - len(field_sim))))
        out_degree = int(graph.out_offsets[cand + 1] - graph.out_offsets[cand])
        in_degree = int(graph.in_offsets[cand + 1] - graph.in_offsets[cand])
        candidate_features = [
            initial_score, rank_feature, *field_sim.tolist(),
            math.log1p(out_degree) / 20.0, math.log1p(in_degree) / 20.0,
        ]
        per_fact_features = []
        per_fact_bm25 = []
        for fact in selected_facts[key]:
            if isinstance(fact, GraphFact):
                endpoint_similarity = max(
                    float(fields_norm[fact.source, 0] @ query_norm[qi]),
                    float(fields_norm[fact.target, 0] @ query_norm[qi]),
                )
                per_fact_features.append([
                    float(fact_norm[fact.text] @ query_norm[qi]),
                    endpoint_similarity,
                    float(rel_norm[fact.relation] @ query_norm[qi]),
                    0.0,  # processed PrimeKG is reverse-symmetrized
                ])
                per_fact_bm25.append(max(
                    bm25_context_scores.get((qi, fact.source), 0.0),
                    bm25_context_scores.get((qi, fact.target), 0.0),
                ))
            else:
                direction, rel_id, neighbor, text_value = fact
                direction_id = 0 if direction == "outgoing" else 1
                per_fact_features.append([
                    float(fact_norm[text_value] @ query_norm[qi]),
                    float(fields_norm[neighbor, 0] @ query_norm[qi]),
                    float(rel_norm[rel_id] @ query_norm[qi]),
                    float(dir_norm[direction_id] @ query_norm[qi]),
                ])
                per_fact_bm25.append(
                    bm25_context_scores.get((qi, neighbor), 0.0)
                )
        candidate_bm25 = (bm25_context_scores.get((qi, cand), 0.0)
                          if args.bm25_context else None)
        fact_bm25 = per_fact_bm25 if args.bm25_context else None
        if args.context_shape == "subgraph":
            return build_subgraph_context(
                query_raw[qi], cand, selected_facts[key], fact_emb, raw_fields,
                present, schema_emb, linked, candidate_features,
                per_fact_features, args.neighbor_fields, args.prediction_row,
                candidate_bm25, fact_bm25,
            )
        hierarchy_rows: list[tuple[int, np.ndarray, float | None]] = [
            (column, vector, None)
            for column, vector in candidate_chunk_embs.get(cand, [])
        ]
        if args.context_expression == "selective_hierarchical":
            best_by_scale: dict[int, tuple[int, np.ndarray, float]] = {}
            for column, vector, _ in hierarchy_rows:
                similarity = float(normalize(vector[None])[0] @ query_norm[qi])
                if column not in best_by_scale or similarity > best_by_scale[column][2]:
                    best_by_scale[column] = (column, vector, similarity)
            hierarchy_rows = [best_by_scale[column] for column in sorted(best_by_scale)]
        return build_context(
            query_raw[qi], cand, selected_facts[key], fact_emb, raw_fields,
            present, schema_emb, linked, args.link_mode, candidate_features,
            per_fact_features, args.prediction_row,
            query_chunk_embs.get(qi), hierarchy_rows,
            4 if args.context_expression == "hierarchical_relational" else 1,
            ((rel_raw, dir_raw)
             if args.context_expression == "hierarchical_relational" else None),
            candidate_bm25, fact_bm25,
        )

    context_audit: dict[str, Any] = hierarchy_audit
    if args.context_shape == "subgraph":
        edge_counts = np.asarray([len(facts) for facts in selected_facts.values()])
        hop1_counts = np.asarray([
            sum(fact.hop == 1 for fact in facts) for facts in selected_facts.values()
        ])
        hop2_counts = edge_counts - hop1_counts
        entity_counts = np.asarray([
            len({node for fact in facts for node in (fact.source, fact.target)})
            for facts in selected_facts.values()
        ])
        audit_samples = []
        for key in eval_keys[:args.inspect_contexts]:
            qi, cand = key
            facts = selected_facts[key]
            if reverse_counterpart_rate >= 0.99:
                canonical = [(min(f.source, f.target), f.relation,
                              max(f.source, f.target)) for f in facts]
            else:
                canonical = [(f.source, f.relation, f.target) for f in facts]
            first_neighbors = {
                f.target if f.source == cand else f.source for f in facts if f.hop == 1
            }
            assert len(canonical) == len(set(canonical)), "duplicate subgraph edge"
            assert all(f.source != f.target for f in facts), "self-loop in subgraph"
            assert all(cand in (f.source, f.target) for f in facts if f.hop == 1)
            assert all(bool({f.source, f.target} & first_neighbors)
                       for f in facts if f.hop == 2)
            for fact in facts:
                neighbors, relations = graph.outgoing(fact.source)
                assert np.any((neighbors == fact.target) & (relations == fact.relation)), \
                    "selected fact is absent from PrimeKG"
            linked_context = context(key, True)
            entity_nodes = {cand + 1} | {
                node + 1 for fact in facts for node in (fact.source, fact.target)
            }
            edge_parent_rows = [
                parents for parents, table in zip(
                    linked_context.parents, linked_context.table
                )
                if table == 2 and parents
            ]
            assert all(len(parents) == 2 and set(parents) <= entity_nodes
                       for parents in edge_parent_rows)
            audit_samples.append({
                "query_id": int(qids[qi]), "query": queries[qi],
                "candidate_id": int(cand),
                "candidate": entity_name(raw_node_info[cand]),
                "cells": len(linked_context.node), "entities": len(entity_nodes),
                "edges": len(facts), "hop1_edges": int(sum(f.hop == 1 for f in facts)),
                "hop2_edges": int(sum(f.hop == 2 for f in facts)),
                "facts": [f.text for f in facts],
            })
        context_audit = {
            "contexts": int(len(edge_counts)),
            "mean_edges": float(edge_counts.mean()), "max_edges": int(edge_counts.max()),
            "mean_hop1_edges": float(hop1_counts.mean()),
            "mean_hop2_edges": float(hop2_counts.mean()),
            "mean_entities": float(entity_counts.mean()),
            "reverse_edge_counterpart_rate": reverse_counterpart_rate,
            "checks": [
                "no duplicate canonical edges", "no self-created edges",
                "every hop-1 edge touches the candidate",
                "every hop-2 edge expands a selected hop-1 neighbor",
                "every selected edge exists in processed PrimeKG",
                "every linked edge row has exactly its two endpoint parents",
            ],
            "samples": audit_samples,
        }
        print("subgraph context audit:\n" + json.dumps(context_audit, indent=2))

    baseline_name = "l12_initial" if args.candidate_mode == "l12" else "graph_initial"
    all_scores: dict[str, np.ndarray] = {
        baseline_name: np.tile(
            np.arange(args.candidate_k, 0, -1, dtype=np.float32), (len(test_ids), 1)
        )
    }
    raw_rt_scores: dict[str, np.ndarray] = {}
    conditions = ((False, "rtj_flat_context"), (True, "rtj_fk_relational"))
    if args.conditions == "flat":
        conditions = conditions[:1]
    elif args.conditions == "linked":
        conditions = conditions[1:]
    for linked, name in conditions:
        print(f"building and training {name}")
        state_path = (args.model_dir / f"{name}_seed{args.seed}.pt"
                      if args.model_dir is not None else None)
        if args.load_models:
            if state_path is None or not state_path.exists():
                raise FileNotFoundError(f"missing fine-tuned model: {state_path}")
            model, checkpoint_config = load_rt_model(CHECKPOINT, device=args.device)
            assert checkpoint_config["embedding_model"] == "all-MiniLM-L12-v2"
            if args.train_scope == "rank_head":
                model = RTJRankingHead(
                    model, args.residual_cap, args.bm25_context,
                ).to(args.device)
            model.load_state_dict(torch.load(state_path, map_location=args.device))
            model.eval()
            print(f"loaded fine-tuned model: {state_path}")
        elif args.listwise_negatives:
            model = train_rtj_listwise(
                linked, train_listwise_groups, context, args.device, args.epochs,
                args.listwise_batch_groups, args.lr, args.train_scope, args.residual_cap,
                args.rank_objective, args.bm25_context,
            )
        else:
            pairs = [(context(pos, linked), context(neg, linked)) for pos, neg in train_pair_keys]
            model = train_rtj(linked, pairs, args.device, args.epochs, args.batch_pairs,
                              args.lr, args.train_scope, args.residual_cap,
                              args.bm25_context)
            del pairs
        if state_path is not None and not args.load_models:
            torch.save(model.state_dict(), state_path)
            print(f"saved fine-tuned model: {state_path}")
        raw_score = score_context_keys(
            model, eval_keys, context, linked, args.device, args.eval_batch
        )
        raw_rt_scores[name] = raw_score.reshape(len(test_ids), args.rerank_k)
        all_scores[name] = ranking_scores(raw_score, args.candidate_k, args.rerank_k)
        if args.train_scope != "rank_head":
            all_scores[name + "_fused"] = (
                args.fusion_alpha * all_scores[baseline_name] +
                (1.0 - args.fusion_alpha) * all_scores[name]
            )
        if args.train_scope != "rank_head" and args.fusion_alphas:
            for alpha in map(float, args.fusion_alphas.split(",")):
                all_scores[f"{name}_fused_a{alpha:g}"] = (
                    alpha * all_scores[baseline_name] +
                    (1.0 - alpha) * all_scores[name]
                )
        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    per_query = {name: rank_metrics(score, test_candidates, test_answers)
                 for name, score in all_scores.items()}
    summary: dict[str, Any] = {
        "config": {**vars(args), "data_root": str(args.data_root),
                   "artifacts": str(args.artifacts), "results": str(args.results),
                   "model_dir": str(args.model_dir) if args.model_dir else None,
                   "embedding_model": EMBEDDING_MODEL, "checkpoint": CHECKPOINT},
        "dataset": {"name": f"STaRK-{args.dataset.upper()}", "queries": len(test_ids),
                    "nodes": len(raw_node_info), "edges": len(edge_types),
                    f"candidate_hit@{args.candidate_k}": float(candidate_hit.mean()),
                    f"candidate_recall@{args.candidate_k}": float(candidate_recall)},
        "metrics": {}, "metrics_given_candidate_hit": {}, "paired_tests": {},
        "context_examples": [], "context_audit": context_audit,
        "elapsed_seconds": time.time() - started,
    }
    for name, values in per_query.items():
        summary["metrics"][name] = {metric: float(rows.mean()) for metric, rows in values.items()}
        summary["metrics_given_candidate_hit"][name] = {
            metric: float(rows[candidate_hit].mean()) for metric, rows in values.items()
        }
    for metric in ("mrr@10", "hit@10", "recall@10", "ndcg@10"):
        for left, right in (("rtj_fk_relational", "rtj_flat_context"),
                            ("rtj_fk_relational_fused", "rtj_flat_context_fused"),
                            ("rtj_fk_relational_fused", baseline_name)):
            if left not in per_query or right not in per_query:
                continue
            delta, lo, hi, p = bootstrap_delta(per_query[left][metric], per_query[right][metric])
            summary["paired_tests"][f"{left}-{right}:{metric}"] = {
                "mean_delta": delta, "ci95": [lo, hi], "permutation_p": p,
            }
    for local_q, qid in enumerate(test_ids):
        gold_here = [int(c) for c in test_candidates[local_q, :args.rerank_k]
                     if int(c) in test_answers[local_q]]
        if not gold_here:
            continue
        cand = gold_here[0]
        key = (n_train + local_q, cand)
        summary["context_examples"].append({
            "query_id": int(qid), "query": queries[n_train + local_q],
            "candidate_id": cand, "candidate": entity_name(raw_node_info[cand]),
            "relevant": True,
            "selected_directed_facts": [
                fact.text if isinstance(fact, GraphFact) else fact[3]
                for fact in selected_facts[key]
            ],
            "flat_edge_parents": [],
            "relational_edge_parents": ["candidate node", "neighbor entity node"],
        })
        if len(summary["context_examples"]) == 3:
            break
    suffix = "" if args.eval_split == "test-0.1" else f"_{args.eval_split}"
    out = args.results / f"stark_{args.dataset}_rtj_integrated{suffix}_seed{args.seed}.json"
    if args.save_scores:
        score_path = args.results / f"stark_{args.dataset}_rtj_scores{suffix}_seed{args.seed}.npz"
        label_rows = np.asarray([[int(cand) in gold for cand in row]
                                 for row, gold in zip(test_candidates, test_answers)], bool)
        np.savez_compressed(
            score_path, query_ids=np.asarray(test_ids, np.int64),
            candidates=test_candidates, labels=label_rows,
            initial_rrf=initial_rrf[n_train:],
            initial_rank=all_scores[baseline_name],
            **raw_rt_scores,
        )
        summary["score_file"] = str(score_path)
    out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
