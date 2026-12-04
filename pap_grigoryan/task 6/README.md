# LDA — Automatic Topic Discovery

An unsupervised NLP project using the first 1,000 training documents of 20 Newsgroups, with headers, footers and quotes removed. The model learns ten latent topics without using category labels.

## Run (Python 3.10 or 3.11)

```bash
python -m pip install -r requirements.txt
python train_lda.py
python label_topics.py
python infer_topics.py
python infer_topics.py --text "Computer graphics and software development"
```

The first run requires internet access to download the dataset. Training creates `models/` and saves the model and dictionary. Label each topic using the displayed 20 words; pressing Enter keeps its current/default name. Inference prints the three strongest topics and five keywords for each, for all five assignment examples. Retraining clears old labels because topic IDs may change.

## Method

Lowercase tokenization, Gensim stopwords, minimum length 3, document frequency filtering (5 documents minimum, 50% maximum), Bag-of-Words, 10 topics, 15 corpus passes, automatic alpha and eta. Gensim LdaModel uses variational inference rather than the Gibbs sampling described in the theory lecture. Topic probabilities are mixture estimates, not classification accuracy. Unseen vocabulary may prevent meaningful inference; food is not a dedicated original Newsgroups category.

## Files

- `train_lda.py`: data preparation and model training
- `label_topics.py`: manual topic naming and JSON storage
- `infer_topics.py`: example and custom document inference

No trained model is bundled; run training first.
