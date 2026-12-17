# Armenian Word2Vec

Word embeddings for Armenian news articles using Gensim Word2Vec (Skip-gram with negative sampling).

## Installation

Use Python 3.10–3.12. From the project directory:

```bash
python -m pip install -r requirements.txt
```

Place the supplied `ilur-news-corpus.7z` archive next to `main.py`. It will be extracted automatically. Alternatively, extract it manually into `ilur-news-corpus/`.

## Run

```bash
python main.py
```

The first run trains the model and saves it under `models/`. Later runs load the saved model. Enter an Armenian word to see its ten closest vocabulary words by cosine similarity. Press Enter on an empty line to exit.

```bash
python main.py --word հայաստան ֆուտբոլ տնտեսություն
python main.py --retrain
python main.py --data ilur-news-corpus/train --retrain
```

## Dataset

The supplied archive contains separate `train` and `test` directories. The program uses the 9,943 UTF-8 news articles in `train` only, across accidents, culture, economy, politics, society, sport and weather. The test split is not used during training. The dataset and generated model files are excluded from Git; obtain the original archive separately.

## Preprocessing

- Unicode NFKC normalization and lowercase conversion.
- Removal of numbers, numeric dates/times and attached numeric suffixes.
- Handling Armenian punctuation and splitting sentences at terminal punctuation or line breaks.
- Armenian word tokenization (NFKC normalizes the ligature `և` to `եւ`).
- Words occurring fewer than five times are excluded from the training vocabulary by Gensim.

## Model configuration

| Parameter | Value |
|---|---|
| Architecture | Skip-gram (`sg=1`) |
| Vector size | 300 |
| Context window | 5 |
| Negative samples | 15 |
| Epochs | 20 |
| Minimum word frequency | 5 |
| Subsampling | 0.001 |
| Random seed | 42 |

The model learns to predict surrounding words from a center word. Negative sampling updates the observed context and sampled negative words rather than computing a full-vocabulary softmax. Multithreaded training may produce slightly different results between runs.

## Output

`models/armenian_word2vec.model` and any associated model arrays contain the trained embeddings. The program prints the corpus size, vocabulary size, training progress and cosine similarity results. Similarity is a qualitative demonstration, not an accuracy score.

## Project files

- `main.py` — preprocessing, training, saving/loading and word similarity.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes the dataset, model files, environments and caches.
