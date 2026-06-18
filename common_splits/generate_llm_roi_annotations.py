#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("generate_llm_roi_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a local Ollama LLM to convert ROI atlas text into structured biological annotations."
    )
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--log_path", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output instead of resuming existing completed ROI annotations.",
    )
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


def load_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def roi_context(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "roi_index": row.get("roi_index"),
        "craddock_label_assumed": row.get("craddock_label_assumed"),
        "centroid_mni": [
            row.get("centroid_x"),
            row.get("centroid_y"),
            row.get("centroid_z"),
        ],
        "best_anatomical_label": row.get("best_anatomical_label"),
        "best_anatomical_overlap_fraction": row.get("best_anatomical_overlap_fraction"),
        "harvard_oxford_cortical_top3": row.get("harvard_oxford_cortical_top3"),
        "harvard_oxford_subcortical_top3": row.get("harvard_oxford_subcortical_top3"),
        "yeo_7_network": row.get("yeo_7_network"),
        "yeo_7_overlap_fraction": row.get("yeo_7_overlap_fraction"),
        "yeo_7_top3": row.get("yeo_7_top3"),
        "neuroquery_top_terms": row.get("neuroquery_top_terms"),
        "neuroquery_top_term_scores": row.get("neuroquery_top_term_scores"),
        "functional_description": row.get("functional_description"),
    }


def build_prompt(context: dict[str, Any]) -> str:
    schema = {
        "roi_index": "integer",
        "short_label": "string",
        "dominant_anatomical_system": "string",
        "dominant_functional_network": "string",
        "cognitive_roles": ["string"],
        "possible_asd_relevance": "string",
        "bridge_roi_likelihood": "float between 0 and 1",
        "cluster_keywords": ["string"],
        "one_sentence_description": "string",
    }
    return (
        "You are a neuroimaging assistant creating ROI metadata for graph clustering.\n"
        "Use only the ROI metadata below. Do not diagnose ASD/control. Do not infer from model attention. "
        "Return one valid JSON object only, with no markdown.\n\n"
        f"ROI metadata:\n{json.dumps(context, indent=2)}\n\n"
        f"Required schema:\n{json.dumps(schema, indent=2)}"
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


def load_completed_annotations(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                roi_index = int(row["roi_index"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                LOGGER.warning("Ignoring malformed existing output line %d: %s", line_number, exc)
                continue
            completed[roi_index] = row
    return completed


def main() -> None:
    args = parse_args()
    configure_logger(args.log_path)
    try:
        from ollama import chat
    except ImportError as exc:
        raise ImportError("Install the ollama Python package in this environment.") from exc

    rows = load_rows(args.input_jsonl, args.limit)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Annotating %d ROIs with model=%s", len(rows), args.model)

    completed = {} if args.overwrite else load_completed_annotations(args.output_jsonl)
    if completed:
        LOGGER.info("Resuming from %d existing completed ROI annotations", len(completed))

    mode = "w" if args.overwrite else "a"
    with args.output_jsonl.open(mode) as out:
        for idx, row in enumerate(rows, start=1):
            context = roi_context(row)
            roi_index = int(context["roi_index"])
            if roi_index in completed:
                LOGGER.info("Skipping ROI %s (%d/%d), already completed", roi_index, idx, len(rows))
                continue
            response = chat(
                model=args.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return concise valid JSON only.",
                    },
                    {"role": "user", "content": build_prompt(context)},
                ],
                options={"temperature": args.temperature},
            )
            try:
                parsed = parse_json_response(response.message.content)
            except Exception:
                LOGGER.exception(
                    "Failed to parse JSON for ROI %s. Raw response saved in log.",
                    roi_index,
                )
                LOGGER.error("Raw response for ROI %s: %s", roi_index, response.message.content)
                raise
            parsed["source_roi_context"] = context
            out.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            out.flush()
            LOGGER.info("Annotated ROI %s (%d/%d)", context["roi_index"], idx, len(rows))

    LOGGER.info("Saved ROI annotations: %s", args.output_jsonl)
    print(args.output_jsonl)


if __name__ == "__main__":
    main()
