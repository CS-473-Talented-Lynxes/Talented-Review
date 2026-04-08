# Talented Review

**Talented Review** is a semantic search engine for product.

Note: It's HIGHLY RECOMMENDED to run the project on GPUs. 

## 1. Installation

1. Clone the repository:

```bash
cd Talented-Review
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Data Preparation

### 2.1 Download Data
Download any arbitary category dataset and its metadata from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).
Place the `.jsonl` file in `data/raw/`.

### 2.2 Preprocess
Modify RAW_DATA_PATH and META_DATA_PATH in src/utils/config.py. Then, run the preprocessing script.

```bash
python -m src.data.preprocess
```

*Outputs:* `data/processed/{train,val,test}.csv`, `data/user2id.json`, `data/item2id.json`, `data/id2user.json`, `data/id2item.json`.

## 3. Embedding Caching

This script runs BERT inference on all reviews and aggregates them into **User Profiles** and **Item Profiles** (mean).

```bash
python -m src.data.cache_embeddings
```

*Outputs:* `data/cache/user_text_emb.npy`, `data/cache/item_text_emb.npy`, `data/cache/item_text_emb_norm.npy`, `data/cache/item_ids.npy`.

## 4. Usage

### 4.1 Run semantic retrieval directly from text input (Return item_ids)

```bash
python -m src.semantic.search --query "electric toothbrush for sensitive gums" --top_k 10
```

Optional (include cosine scores):

```bash
python -m src.semantic.search --query "electric toothbrush for sensitive gums" --top_k 10 --with_scores
```

### 4.2 Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## 5. Project Structure

```
Talented-Review/
├── .gitignore
├── LICENSE
├── README.md
├── app.py
├── data/
├── requirements.txt
└── src/
    ├── data/
    │   ├── preprocess.py
    │   ├── dataset.py
    │   └── cache_embeddings.py
    ├── models/
    │   └── bert_encoder.py
    ├── semantic/
    │   └── search.py
    └── utils/
        └── config.py
```
