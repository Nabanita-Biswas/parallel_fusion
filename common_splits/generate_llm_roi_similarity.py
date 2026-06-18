#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger("generate_llm_roi_similarity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use local Ollama LLM annotations to produce an ROI biological similarity matrix."
    )
    parser.add_argument("--roi_annotations", type=Path, required=True)
    parser.add_argument("--output_npy", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, required=True)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--candidate_mode", choices=["metadata", "all"], default="metadata")
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--default_similarity", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--log_path", type=Path, default=None)
    return parser.parse_args()


def configure_logger(log_path: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )


def load_annotations(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            if line.strip():
                row = json.loads(line)
                row = normalize_annotation(row, line_number)
                rows.append(row)
    rows.sort(key=lambda row: int(row["roi_index"]))
    return rows


def normalize_annotation(row: dict[str, Any], line_number: int) -> dict[str, Any]:
    source = row.get("source_roi_context") or {}
    if "roi_index" not in row and "roi_index" in source:
        row["roi_index"] = source["roi_index"]
        LOGGER.warning(
            "Recovered missing top-level roi_index from source_roi_context on line %d: ROI %s",
            line_number,
            row["roi_index"],
        )
    if "roi_index" not in row:
        raise KeyError(f"roi_index missing on line {line_number}")

    row.setdefault("short_label", source.get("best_anatomical_label", f"ROI {row['roi_index']}"))
    row.setdefault("dominant_anatomical_system", source.get("best_anatomical_label", "unknown"))
    row.setdefault("dominant_functional_network", source.get("yeo_7_network", "unknown"))
    row.setdefault("one_sentence_description", source.get("functional_description", ""))
    row.setdefault("cognitive_roles", split_terms(source.get("neuroquery_top_terms", "")))
    row.setdefault("cluster_keywords", split_terms(source.get("neuroquery_top_terms", "")))
    return row


def split_terms(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [term.strip() for term in str(value).split(";") if term.strip()]


def keywords(row: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("dominant_anatomical_system", "dominant_functional_network", "short_label"):
        value = str(row.get(key, "")).lower()
        if value and value != "nan":
            values.update(token.strip() for token in value.replace("/", " ").replace("-", " ").split())
    for item in row.get("cluster_keywords", []) or []:
        values.update(str(item).lower().replace("/", " ").replace("-", " ").split())
    for item in row.get("cognitive_roles", []) or []:
        values.update(str(item).lower().replace("/", " ").replace("-", " ").split())
    return {value for value in values if len(value) > 2}


def candidate_pairs(rows: list[dict[str, Any]], mode: str) -> list[tuple[int, int]]:
    if mode == "all":
        return list(itertools.combinations(range(len(rows)), 2))

    row_keywords = [keywords(row) for row in rows]
    pairs: list[tuple[int, int]] = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        same_network = (
            str(rows[i].get("dominant_functional_network", "")).lower()
            == str(rows[j].get("dominant_functional_network", "")).lower()
        )
        same_anatomy = (
            str(rows[i].get("dominant_anatomical_system", "")).lower()
            == str(rows[j].get("dominant_anatomical_system", "")).lower()
        )
        overlap = len(row_keywords[i] & row_keywords[j])
        if same_network or same_anatomy or overlap >= 2:
            pairs.append((i, j))
    return pairs


def compact_roi(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "roi_index": row.get("roi_index"),
        "short_label": row.get("short_label"),
        "dominant_anatomical_system": row.get("dominant_anatomical_system"),
        "dominant_functional_network": row.get("dominant_functional_network"),
        "cognitive_roles": row.get("cognitive_roles"),
        "cluster_keywords": row.get("cluster_keywords"),
        "one_sentence_description": row.get("one_sentence_description"),
    }


def build_prompt(row_a: dict[str, Any], row_b: dict[str, Any]) -> str:
    return (
        "You are scoring biological similarity between two fMRI ROIs for graph clustering.\n"
        "Use anatomy, functional network, cognitive roles, and keywords. Do not classify ASD/control. "
        "Return one valid JSON object only, with no markdown.\n\n"
        f"ROI A:\n{json.dumps(compact_roi(row_a), indent=2)}\n\n"
        f"ROI B:\n{json.dumps(compact_roi(row_b), indent=2)}\n\n"
        "Return schema:\n"
        "{\n"
        '  "roi_a": integer,\n'
        '  "roi_b": integer,\n'
        '  "biological_similarity": float between 0 and 1,\n'
        '  "same_functional_system": boolean,\n'
        '  "reason": "short string"\n'
        "}\n"
    )


def parse_json_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in response: {content[:200]}")
    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(text[start:])
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def clip_similarity(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    return float(np.clip(score, 0.0, 1.0))


def main() -> None:
    args = parse_args()
    configure_logger(args.log_path)
    try:
        from ollama import chat
    except ImportError as exc:
        raise ImportError("Install the ollama Python package in this environment.") from exc

    rows = load_annotations(args.roi_annotations)
    pairs = candidate_pairs(rows, args.candidate_mode)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]
    LOGGER.info("Scoring %d ROI pairs using model=%s", len(pairs), args.model)

    n = len(rows)
    matrix = np.full((n, n), args.default_similarity, dtype=np.float32)
    np.fill_diagonal(matrix, 1.0)
    details: list[dict[str, Any]] = []

    for pair_idx, (i, j) in enumerate(pairs, start=1):
        response = chat(
            model=args.model,
            messages=[
                {"role": "system", "content": "Return concise valid JSON only."},
                {"role": "user", "content": build_prompt(rows[i], rows[j])},
            ],
            options={"temperature": args.temperature},
        )
        parsed = parse_json_response(response.message.content)
        score = clip_similarity(parsed.get("biological_similarity"))
        matrix[i, j] = score
        matrix[j, i] = score
        details.append(
            {
                "roi_a": rows[i]["roi_index"],
                "roi_b": rows[j]["roi_index"],
                "biological_similarity": score,
                "same_functional_system": parsed.get("same_functional_system"),
                "reason": parsed.get("reason"),
            }
        )
        if pair_idx % 25 == 0 or pair_idx == len(pairs):
            LOGGER.info("Scored %d/%d pairs", pair_idx, len(pairs))

    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, matrix)

    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "roi_a",
                "roi_b",
                "biological_similarity",
                "same_functional_system",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(details)

    LOGGER.info("Saved LLM similarity matrix: %s", args.output_npy)
    LOGGER.info("Saved LLM pair details: %s", args.output_csv)
    print(args.output_npy)


if __name__ == "__main__":
    main()
