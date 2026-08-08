"""Create a compact, fixed-universe STaRK-Amazon pilot dataset."""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import pickle
import time

import numpy as np
import pandas as pd
import torch


def compact_product(info: dict) -> dict:
    """Retain retrieval/context fields, dropping large review and QA payloads."""
    return {
        "asin": info.get("asin", ""),
        "title": info.get("title", ""),
        "brand": info.get("brand", ""),
        "global_category": info.get("global_category", ""),
        "category": info.get("category", []),
        "feature": info.get("feature", [])[:8],
        "description": info.get("description", [])[:3],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path,
                        default=pathlib.Path("data/stark-amazon"))
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("data/stark-amazon-pilot25k"))
    parser.add_argument("--candidates", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    started = time.time()

    source_processed = args.source / "skb/processed"
    edge_index = torch.load(source_processed / "edge_index.pt", map_location="cpu")
    edge_types = torch.load(source_processed / "edge_types.pt", map_location="cpu")
    n_nodes = int(edge_index.max()) + 1
    candidates = np.sort(np.random.default_rng(args.seed).choice(
        n_nodes, size=args.candidates, replace=False
    ).astype(np.int64))
    candidate_mask = np.zeros(n_nodes, dtype=bool)
    candidate_mask[candidates] = True
    src, dst = edge_index.numpy()
    incident = candidate_mask[src] | candidate_mask[dst]
    kept_edges = edge_index[:, incident]
    kept_types = edge_types[incident]
    nodes = np.unique(np.concatenate((candidates, kept_edges.numpy().reshape(-1))))
    old_to_new = np.full(n_nodes, -1, np.int32)
    old_to_new[nodes] = np.arange(len(nodes), dtype=np.int32)
    remapped_edges = torch.from_numpy(old_to_new[kept_edges.numpy()]).long()

    print(f"fixed candidates={len(candidates):,}; context nodes={len(nodes):,}; "
          f"incident edges={kept_edges.shape[1]:,}", flush=True)
    with (source_processed / "node_info.pkl").open("rb") as handle:
        full_info = pickle.load(handle)
    compact_info = {
        new: compact_product(full_info[int(old)]) for new, old in enumerate(nodes)
    }
    del full_info

    candidate_new = old_to_new[candidates]
    node_types = np.ones(len(nodes), dtype=np.int8)
    node_types[candidate_new] = 0
    output_processed = args.output / "skb/processed"
    output_processed.mkdir(parents=True, exist_ok=True)
    with (output_processed / "node_info.pkl").open("wb") as handle:
        pickle.dump(compact_info, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (source_processed / "edge_type_dict.pkl").open("rb") as handle:
        edge_type_dict = pickle.load(handle)
    with (output_processed / "edge_type_dict.pkl").open("wb") as handle:
        pickle.dump(edge_type_dict, handle)
    with (output_processed / "node_type_dict.pkl").open("wb") as handle:
        pickle.dump({0: "product", 1: "context_product"}, handle)
    torch.save(remapped_edges, output_processed / "edge_index.pt")
    torch.save(kept_types, output_processed / "edge_types.pt")
    torch.save(torch.from_numpy(node_types), output_processed / "node_types.pt")

    qa = pd.read_csv(args.source / "qa/stark_qa/stark_qa.csv")
    universe = set(map(int, candidates))
    remapped_answers = []
    for value in qa["answer_ids"]:
        answers = [int(x) for x in ast.literal_eval(str(value)) if int(x) in universe]
        remapped_answers.append(json.dumps([int(old_to_new[x]) for x in answers]))
    qa["answer_ids"] = remapped_answers
    answers_by_query = dict(zip(qa["id"].astype(int), remapped_answers))
    qa_output = args.output / "qa/stark_qa"
    qa_output.mkdir(parents=True, exist_ok=True)
    qa.to_csv(qa_output / "stark_qa.csv", index=False)
    split_output = args.output / "qa/split"
    split_output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test", "test-0.1"):
        ids = [int(x) for x in (args.source / f"qa/split/{split}.index").read_text().split()]
        eligible = [qid for qid in ids if answers_by_query.get(qid, "[]") != "[]"]
        (split_output / f"{split}.index").write_text(
            "\n".join(map(str, eligible)) + "\n"
        )
        print(f"{split}: {len(eligible):,} eligible queries", flush=True)
    print(f"saved {args.output} in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
