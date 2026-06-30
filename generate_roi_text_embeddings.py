#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer


LOGGER = logging.getLogger("generate_roi_text_embeddings")

MODEL_ALIASES = {
    "pubmedbert": "NeuML/pubmedbert-base-embeddings",
    "bge_m3": "BAAI/bge-m3@refs/pr/130",
    "specter2": "allenai/specter2_base@refs/pr/10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed ROI one_sentence_description text and downscale to node-feature dimension."
    )
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["pubmedbert", "bge_m3", "specter2"])
    parser.add_argument("--target_dim", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text_field", default="one_sentence_description")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--log_path", type=Path, default=None)
    return parser.parse_args()


def setup_logging(log_path: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=handlers,
    )


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_roi_text(path: Path, text_field: str) -> pd.DataFrame:
    rows = []
    with path.open() as f:
        for line_number, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            source_context = row.get("source_roi_context") or {}
            roi_index = row.get("roi_index", row.get("roi_id", source_context.get("roi_index", line_number)))
            roi_index = int(roi_index)
            cognitive_roles = row.get("cognitive_roles") or row.get("cluster_keywords") or []
            if isinstance(cognitive_roles, list):
                cognitive_roles = ", ".join(str(item) for item in cognitive_roles)
            text = (
                row.get(text_field)
                or row.get("roi_text_attribute")
                or source_context.get("functional_description")
                or " ".join(
                    str(item)
                    for item in [
                        f"ROI {roi_index}",
                        row.get("short_label", ""),
                        row.get("dominant_anatomical_system", row.get("dominant_anatomical_structure", "")),
                        row.get("dominant_functional_network", ""),
                        cognitive_roles,
                        row.get("possible_asd_relevance", ""),
                    ]
                    if item
                )
            )
            rows.append({"roi_index": roi_index, "one_sentence_description": str(text)})
    df = pd.DataFrame(rows).drop_duplicates("roi_index").sort_values("roi_index").reset_index(drop=True)
    expected = list(range(len(df)))
    if df["roi_index"].tolist() != expected:
        raise ValueError(
            "ROI indices must be contiguous and zero-based after sorting. "
            f"Found first indices: {df['roi_index'].tolist()[:10]}"
        )
    return df


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


@torch.no_grad()
def embed_texts(
    model_name: str,
    texts: list[str],
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> np.ndarray:
    LOGGER.info("Loading tokenizer/model: %s", model_name)
    repo_id, revision = model_name, None
    if "@" in model_name:
        repo_id, revision = model_name.split("@", 1)
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    model = AutoModel.from_pretrained(repo_id, revision=revision).to(device)
    model.eval()

    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        output = model(**encoded)
        pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
        embeddings.append(pooled.detach().cpu().numpy())
        LOGGER.info("Embedded %d/%d texts", min(start + batch_size, len(texts)), len(texts))
    return np.concatenate(embeddings, axis=0).astype(np.float32)


def downscale_embeddings(raw: np.ndarray, target_dim: int) -> np.ndarray:
    if target_dim > min(raw.shape):
        raise ValueError(f"target_dim={target_dim} exceeds min(raw.shape)={min(raw.shape)}")
    scaled = StandardScaler().fit_transform(raw)
    downscaled = PCA(n_components=target_dim, random_state=42).fit_transform(scaled)
    downscaled = StandardScaler().fit_transform(downscaled)
    return downscaled.astype(np.float32)


def save_embedding_csv(path: Path, df: pd.DataFrame, embeddings: np.ndarray, prefix: str) -> None:
    embedding_df = pd.DataFrame(
        embeddings,
        columns=[f"{prefix}_{col:04d}" for col in range(embeddings.shape[1])],
    )
    out = pd.concat([df.reset_index(drop=True), embedding_df], axis=1)
    out.to_csv(path, index=False)


def safe_name(model_name: str) -> str:
    return model_name.replace("/", "__").replace("-", "_").replace(":", "_")


def main() -> None:
    args = parse_args()
    setup_logging(args.log_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    LOGGER.info("Using device: %s", device)

    roi_df = load_roi_text(args.input_jsonl, args.text_field)
    roi_df.to_csv(args.output_dir / "roi_text_descriptions_used.csv", index=False)
    texts = roi_df["one_sentence_description"].tolist()

    manifest_rows = []
    for model_key in args.models:
        model_name = MODEL_ALIASES.get(model_key, model_key)
        name = safe_name(model_key)
        LOGGER.info("Generating embeddings for %s (%s)", model_key, model_name)
        raw = embed_texts(model_name, texts, args.batch_size, args.max_length, device)
        downscaled = downscale_embeddings(raw, args.target_dim)

        raw_npy = args.output_dir / f"{name}_raw.npy"
        raw_csv = args.output_dir / f"{name}_raw.csv"
        down_npy = args.output_dir / f"{name}_downscaled_d{args.target_dim}.npy"
        down_csv = args.output_dir / f"{name}_downscaled_d{args.target_dim}.csv"

        np.save(raw_npy, raw)
        np.save(down_npy, downscaled)
        save_embedding_csv(raw_csv, roi_df, raw, "emb")
        save_embedding_csv(down_csv, roi_df, downscaled, "text")
        manifest_rows.append(
            {
                "model_key": model_key,
                "model_name": model_name,
                "raw_dim": raw.shape[1],
                "downscaled_dim": downscaled.shape[1],
                "raw_npy": str(raw_npy),
                "raw_csv": str(raw_csv),
                "downscaled_npy": str(down_npy),
                "downscaled_csv": str(down_csv),
            }
        )
        LOGGER.info("Saved downscaled embeddings: %s", down_npy)

    pd.DataFrame(manifest_rows).to_csv(args.output_dir / "embedding_manifest.csv", index=False)
    LOGGER.info("Saved manifest: %s", args.output_dir / "embedding_manifest.csv")


if __name__ == "__main__":
    main()
