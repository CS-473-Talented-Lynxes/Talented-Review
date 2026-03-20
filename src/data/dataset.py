import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import AutoTokenizer
from src.utils.config import config

class MyDataset(Dataset):
    def __init__(self, data_path, tokenizer=None, max_length=128):

        dtype_dict = {
            'user_idx': 'int32',
            'item_idx': 'int32',
            'rating': 'float32',
            'title': 'str',
            'text': 'str'
        }
        
        df = pd.read_csv(data_path, dtype=dtype_dict)
        
        texts = (df['title'].fillna('') + " [SEP] " + df['text'].fillna('')).tolist()
        
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.MODEL_NAME)
        self.max_length = max_length

        self.encodings = self.tokenizer(
            texts,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        self.user_indices = torch.tensor(df['user_idx'].values, dtype=torch.long)
        self.item_indices = torch.tensor(df['item_idx'].values, dtype=torch.long)
        self.ratings = torch.tensor(df['rating'].values, dtype=torch.float)
        
        self._len = len(df)
        
        del df
        del texts

    def __len__(self):
        return self._len
    
    def __getitem__(self, idx):
        return {
            'user_idx': self.user_indices[idx],
            'item_idx': self.item_indices[idx],
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'rating': self.ratings[idx]
        }
