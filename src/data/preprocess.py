import pandas as pd
import numpy as np
import os
from src.utils.config import config
import json

def load_and_filter_data(filepath=None, sample_size=None):

    filepath = filepath or config.RAW_DATA_PATH

    print(f"Reading from {filepath}...")
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if sample_size is not None and len(data) >= sample_size:
                print(f"Stopped after reading sample_size={sample_size} rows.")
                break
                
    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError(f"No valid records were loaded from {filepath}.")

    if 'parent_asin' in df.columns:
        if 'asin' not in df.columns:
            raise ValueError("Missing required column 'asin' while 'parent_asin' exists.")
        df['item_id'] = df['parent_asin'].fillna(df['asin'])
    elif 'asin' in df.columns:
        df['item_id'] = df['asin']
    else:
        raise ValueError("Missing both 'parent_asin' and 'asin'; cannot build 'item_id'.")
        
    if 'sort_timestamp' in df.columns:
        df['timestamp'] = df['sort_timestamp']
    elif 'timestamp' not in df.columns:
        raise ValueError("Missing both 'sort_timestamp' and 'timestamp'.")
    
    required_cols = ['user_id', 'item_id', 'rating', 'timestamp', 'title', 'text']
    missing_required = [col for col in required_cols if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Missing required columns: {missing_required}. "
            "Please verify the raw Amazon JSONL schema."
        )

    if 'verified_purchase' not in df.columns:
        print("Column 'verified_purchase' not found; filling with False.")
        df['verified_purchase'] = False

    keep_cols = required_cols + ['verified_purchase']
    df = df[keep_cols]
    
    return process_dataframe(df)

def process_dataframe(df):
    """
    Applies filtering and 5-core logic.
    """
    print(f"Initial shape: {df.shape}")
    
    # (Optional) Filter verified purchases only
    # df = df[df['verified_purchase'] == True]
    
    
    # (Optional) K-core filtering
    # user_counts = df['user_id'].value_counts()
    # item_counts = df['item_id'].value_counts()
    
    # valid_users = user_counts[user_counts >= config.MIN_USER_INTERACTIONS].index
    # valid_items = item_counts[item_counts >= config.MIN_ITEM_INTERACTIONS].index

    # df = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
    
    df = df.dropna(subset=['user_id', 'item_id', 'rating', 'timestamp'])
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')
    df['verified_purchase'] = df['verified_purchase'].fillna(False).astype(bool)
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['rating', 'timestamp'])
    df['timestamp'] = df['timestamp'].astype(np.int64)
    df['rating'] = df['rating'].astype(np.float32)
    print(f"Post-filtering shape: {df.shape}")
    
    return df

def temporal_split(df):

    df = df.sort_values('timestamp')
    n = len(df)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test

def apply_train_only_id_mapping(train, val, test):
    train_user_ids = train['user_id'].unique()
    train_item_ids = train['item_id'].unique()

    user2id = {u: i for i, u in enumerate(train_user_ids)}
    item2id = {i: j for j, i in enumerate(train_item_ids)}
    user_unk_idx = len(user2id)
    item_unk_idx = len(item2id)

    user2id['__UNK__'] = user_unk_idx
    item2id['__UNK__'] = item_unk_idx

    def attach_indices(split_df):
        split_df = split_df.copy()
        split_df['user_idx'] = split_df['user_id'].map(user2id).fillna(user_unk_idx).astype(np.int64)
        split_df['item_idx'] = split_df['item_id'].map(item2id).fillna(item_unk_idx).astype(np.int64)
        return split_df

    train = attach_indices(train)
    val = attach_indices(val)
    test = attach_indices(test)

    with open(os.path.join(config.DATA_DIR, 'user2id.json'), 'w', encoding='utf-8') as f:
        json.dump({str(k): int(v) for k, v in user2id.items()}, f)
    with open(os.path.join(config.DATA_DIR, 'item2id.json'), 'w', encoding='utf-8') as f:
        json.dump({str(k): int(v) for k, v in item2id.items()}, f)
    with open(os.path.join(config.DATA_DIR, 'id2user.json'), 'w', encoding='utf-8') as f:
        json.dump({int(v): str(k) for k, v in user2id.items()}, f)
    with open(os.path.join(config.DATA_DIR, 'id2item.json'), 'w', encoding='utf-8') as f:
        json.dump({int(v): str(k) for k, v in item2id.items()}, f)
    # with open(config.ID2USER_PATH, 'w', encoding='utf-8') as f:
    #     json.dump({str(v): str(k) for k, v in user2id.items()}, f)
    # with open(config.ID2ITEM_PATH, 'w', encoding='utf-8') as f:
    #     json.dump({str(v): str(k) for k, v in item2id.items()}, f)

    return train, val, test, user_unk_idx, item_unk_idx

def report_split_stats(val, test, user_unk_idx, item_unk_idx):
    def summarize(name, split_df):
        unseen_user_mask = split_df['user_idx'] == user_unk_idx
        unseen_item_mask = split_df['item_idx'] == item_unk_idx
        warm_mask = (~unseen_user_mask) & (~unseen_item_mask)
        cold_mask = ~warm_mask
        n = len(split_df)

        unseen_users = int(unseen_user_mask.sum())
        unseen_items = int(unseen_item_mask.sum())
        warm_count = int(warm_mask.sum())
        cold_count = int(cold_mask.sum())

        unseen_users_pct = (100.0 * unseen_users / n) if n else 0.0
        unseen_items_pct = (100.0 * unseen_items / n) if n else 0.0
        warm_pct = (100.0 * warm_count / n) if n else 0.0
        cold_pct = (100.0 * cold_count / n) if n else 0.0

        print(
            f"{name}: rows={n}, unseen_users={unseen_users} ({unseen_users_pct:.2f}%), "
            f"unseen_items={unseen_items} ({unseen_items_pct:.2f}%), "
            f"warm={warm_count} ({warm_pct:.2f}%), cold={cold_count} ({cold_pct:.2f}%)"
        )

        return warm_mask, cold_mask

    print("Evaluation split stats against train-only identities:")
    val_warm_mask, val_cold_mask = summarize("Val", val)
    test_warm_mask, test_cold_mask = summarize("Test", test)
    return val_warm_mask, val_cold_mask, test_warm_mask, test_cold_mask

def save_splits(train, val, test, val_warm_mask=None, val_cold_mask=None, test_warm_mask=None, test_cold_mask=None):
    train.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'), index=False)
    val.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val.csv'), index=False)
    test.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test.csv'), index=False)
    # Warm/cold split exports are intentionally disabled.
    # if val_warm_mask is not None:
    #     val[val_warm_mask].to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val_warm.csv'), index=False)
    # if val_cold_mask is not None:
    #     val[val_cold_mask].to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val_cold.csv'), index=False)
    # if test_warm_mask is not None:
    #     test[test_warm_mask].to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test_warm.csv'), index=False)
    # if test_cold_mask is not None:
    #     test[test_cold_mask].to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test_cold.csv'), index=False)
    print("Splits saved.")

if __name__ == "__main__":
    df = load_and_filter_data(None, sample_size=config.SAMPLE_SIZE)
    
    if df is not None:
        train, val, test = temporal_split(df)
        train, val, test, user_unk_idx, item_unk_idx = apply_train_only_id_mapping(train, val, test)
        val_warm_mask, val_cold_mask, test_warm_mask, test_cold_mask = report_split_stats(
            val, test, user_unk_idx, item_unk_idx
        )
        save_splits(
            train,
            val,
            test,
            val_warm_mask=val_warm_mask,
            val_cold_mask=val_cold_mask,
            test_warm_mask=test_warm_mask,
            test_cold_mask=test_cold_mask
        )
