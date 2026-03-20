import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import MyDataset
from src.models.bert_encoder import BertEncoder
from src.utils.config import config

def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)

def aggregate_batch(indices, embeddings, target_sum, target_count):
    if len(indices) == 0:
        return

    order = np.argsort(indices)
    sorted_idx = indices[order]
    sorted_emb = embeddings[order]
    diff = np.concatenate(([True], sorted_idx[1:] != sorted_idx[:-1]))
    boundaries = np.where(diff)[0]
    
    unique_indices = sorted_idx[boundaries]
    sums = np.add.reduceat(sorted_emb, boundaries, axis=0)
    counts = np.add.reduceat(np.ones(len(sorted_idx), dtype=np.float32), boundaries)

    target_sum[unique_indices] += sums
    target_count[unique_indices] += counts.reshape(-1, 1)

def cache_embeddings() -> None:
    csv_path = os.path.join(config.PROCESSED_DATA_DIR, 'train.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")

    dataset = MyDataset(csv_path, max_length=config.MAX_TEXT_LENGTH)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    with open(os.path.join(config.DATA_DIR, 'user2id.json'), 'r', encoding='utf-8') as f:
        user2id = json.load(f)
    with open(os.path.join(config.DATA_DIR, 'item2id.json'), 'r', encoding='utf-8') as f:
        item2id = json.load(f)

    num_users, num_items = len(user2id), len(item2id)
    item_unk_idx = int(item2id.get('__UNK__', -1))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BertEncoder(freeze=True).to(device)
    model.eval()
    embedding_dim = model.config.hidden_size

    user_emb_sum = np.zeros((num_users, embedding_dim), dtype=np.float32)
    user_emb_count = np.zeros((num_users, 1), dtype=np.float32)
    item_emb_sum = np.zeros((num_items, embedding_dim), dtype=np.float32)
    item_emb_count = np.zeros((num_items, 1), dtype=np.float32)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Encoding+Aggregating'):
            batch_emb = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
            ).cpu().numpy().astype(np.float32)

            u_idx = batch['user_idx'].cpu().numpy()
            i_idx = batch['item_idx'].cpu().numpy()

            aggregate_batch(u_idx, batch_emb, user_emb_sum, user_emb_count)
            aggregate_batch(i_idx, batch_emb, item_emb_sum, item_emb_count)

    user_final = user_emb_sum / np.maximum(user_emb_count, 1.0)
    item_final = item_emb_sum / np.maximum(item_emb_count, 1.0)

    valid_item_mask = item_emb_count.squeeze(-1) > 0
    if 0 <= item_unk_idx < num_items:
        valid_item_mask[item_unk_idx] = False
    item_ids = np.flatnonzero(valid_item_mask).astype(np.int64)

    os.makedirs(config.CACHE_DIR, exist_ok=True)
    np.save(config.USER_TEXT_EMB_PATH, user_final)
    np.save(config.ITEM_TEXT_EMB_PATH, item_final)
    np.save(config.ITEM_TEXT_EMB_NORM_PATH, _l2_normalize(item_final))
    np.save(config.ITEM_IDS_PATH, item_ids)

if __name__ == "__main__":
    cache_embeddings()
