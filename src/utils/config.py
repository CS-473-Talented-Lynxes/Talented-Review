import os

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'All_Beauty.jsonl') # Your dataset name
    META_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'meta_All_Beauty.jsonl') # Your metadataset name
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    CACHE_DIR = os.path.join(DATA_DIR, 'cache')
    
    PRODUCT_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, 'product_embeddings.pt')
    PRODUCT_INDEX_PATH = os.path.join(CACHE_DIR, 'product_index.faiss')
    ITEM_IDS_PATH = os.path.join(CACHE_DIR, 'item_ids.npy')
    USER_TEXT_EMB_PATH = os.path.join(CACHE_DIR, 'user_text_emb.npy')
    ITEM_TEXT_EMB_PATH = os.path.join(CACHE_DIR, 'item_text_emb.npy')
    ITEM_TEXT_EMB_NORM_PATH = os.path.join(CACHE_DIR, 'item_text_emb_norm.npy')
    ID2USER_PATH = os.path.join(DATA_DIR, 'id2user.json')
    ID2ITEM_PATH = os.path.join(DATA_DIR, 'id2item.json')
    
    MIN_USER_INTERACTIONS = 5
    MIN_ITEM_INTERACTIONS = 5
    MAX_TEXT_LENGTH = 256
    SAMPLE_SIZE = 5000000
    
    MODEL_NAME = 'bert-base-uncased'
    EMBEDDING_DIM = 768
    
    BATCH_SIZE = 32
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 5
    SEED = 42

    def __init__(self):
        os.makedirs(self.PROCESSED_DATA_DIR, exist_ok=True)
        os.makedirs(self.CACHE_DIR, exist_ok=True)

config = Config()
