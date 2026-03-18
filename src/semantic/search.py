import argparse
import json
import os
from typing import List, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from src.models.bert_encoder import BertEncoder
from src.utils.config import config

hf_logging.set_verbosity_error()
if hasattr(hf_logging, "disable_progress_bar"):
    hf_logging.disable_progress_bar()


def _l2_normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return vector / np.maximum(np.linalg.norm(vector), eps)


class SemanticItemSearcher:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.device = torch.device(device) if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model_name = model_name or config.MODEL_NAME

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.encoder = BertEncoder(model_name=self.model_name, freeze=True).to(self.device)
        self.encoder.eval()

        self.item_ids, self.item_embeddings = self._load_item_cache()

    def _load_item_cache(self) -> Tuple[np.ndarray, np.ndarray]:
        item_unk_idx = None
        try:
            with open(os.path.join(config.DATA_DIR, 'item2id.json'), 'r', encoding='utf-8') as f:
                item2id = json.load(f)
                expected_num_items = len(item2id)
                if '__UNK__' in item2id:
                    item_unk_idx = int(item2id['__UNK__'])
        except FileNotFoundError:
            expected_num_items = None

        try:
            item_ids = np.load(config.ITEM_IDS_PATH).astype(np.int64)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing {config.ITEM_IDS_PATH}. Run `python -m src.data.cache_embeddings` first."
            ) from exc

        if len(item_ids) == 0:
            raise ValueError(f"{config.ITEM_IDS_PATH} is empty. Rebuild embedding cache.")

        if not np.all(np.diff(item_ids) >= 0):
            item_ids = np.sort(item_ids)

        try:
            all_item_embeddings = np.load(config.ITEM_TEXT_EMB_NORM_PATH).astype(np.float32)
        except FileNotFoundError:
            try:
                all_item_embeddings = np.load(config.ITEM_TEXT_EMB_PATH).astype(np.float32)
                norms = np.linalg.norm(all_item_embeddings, axis=1, keepdims=True)
                all_item_embeddings = all_item_embeddings / np.maximum(norms, 1e-12)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Missing {config.ITEM_TEXT_EMB_PATH}. Run `python -m src.data.cache_embeddings` first."
                ) from exc

        if all_item_embeddings.ndim != 2:
            raise ValueError(f"Expected 2D item embeddings, got shape={all_item_embeddings.shape}.")
        if expected_num_items is not None and all_item_embeddings.shape[0] != expected_num_items:
            raise ValueError(
                "Cached item embeddings are out-of-sync with item2id.json "
                f"(embeddings={all_item_embeddings.shape[0]}, item2id={expected_num_items}). "
                "Run preprocess and then rerun `python -m src.data.cache_embeddings`."
            )
        if np.max(item_ids) >= all_item_embeddings.shape[0]:
            raise ValueError(
                "item_ids.npy contains indices out of bounds for item embeddings. "
                "Rebuild cache via `python -m src.data.cache_embeddings`."
            )
        if item_unk_idx is not None:
            item_ids = item_ids[item_ids != item_unk_idx]

        searchable_embeddings = all_item_embeddings[item_ids]
        return item_ids, searchable_embeddings

    def encode_query(self, query_text: str) -> np.ndarray:
        query_text = (query_text or "").strip()
        if not query_text:
            raise ValueError("query_text must not be empty.")

        tokens = self.tokenizer(
            query_text,
            add_special_tokens=True,
            max_length=config.MAX_TEXT_LENGTH,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        with torch.no_grad():
            query_emb = self.encoder(
                tokens['input_ids'].to(self.device),
                tokens['attention_mask'].to(self.device),
            ).cpu().numpy().astype(np.float32)[0]

        return _l2_normalize(query_emb)

    def search(self, query_text: str, top_k: int = 10) -> List[int]:
        query_emb = self.encode_query(query_text)
        top_k = max(1, min(int(top_k), len(self.item_ids)))

        scores = self.item_embeddings @ query_emb
        candidate_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        sorted_idx = candidate_idx[np.argsort(-scores[candidate_idx])]
        return self.item_ids[sorted_idx].astype(int).tolist()

    def search_with_scores(self, query_text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        query_emb = self.encode_query(query_text)
        top_k = max(1, min(int(top_k), len(self.item_ids)))

        scores = self.item_embeddings @ query_emb
        candidate_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        sorted_idx = candidate_idx[np.argsort(-scores[candidate_idx])]

        item_idx = self.item_ids[sorted_idx].astype(int)
        top_scores = scores[sorted_idx].astype(float)
        return list(zip(item_idx.tolist(), top_scores.tolist()))


def _format_output(query: str, results: Sequence[int] | Sequence[Tuple[int, float]], with_scores: bool) -> str:
    payload = {
        "query": query,
        "top_k": len(results),
    }
    if with_scores:
        payload["results"] = [{"item_idx": item_idx, "score": score} for item_idx, score in results]
    else:
        payload["item_idx"] = list(results)
    return json.dumps(payload, ensure_ascii=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over cached item text embeddings.")
    parser.add_argument("--query", type=str, required=True, help="Input text query.")
    parser.add_argument("--top_k", type=int, default=10, help="Number of item_idx to return.")
    parser.add_argument(
        "--with_scores",
        action="store_true",
        help="Return cosine similarity scores with item_idx results.",
    )
    args = parser.parse_args()

    searcher = SemanticItemSearcher()
    if args.with_scores:
        results = searcher.search_with_scores(args.query, top_k=args.top_k)
    else:
        results = searcher.search(args.query, top_k=args.top_k)

    print(_format_output(args.query, results, with_scores=args.with_scores))


if __name__ == "__main__":
    main()