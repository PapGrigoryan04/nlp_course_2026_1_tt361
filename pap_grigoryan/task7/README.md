# GloVe vs Word2Vec vs FastText

NLP assignment: training and comparison of word embeddings using the Brown corpus.

## Dataset and assignment requirements

All three models are trained from scratch on the same preprocessed sentences: all Brown corpus sentences plus six groups of manually added sentences. The pipeline lowercases text and keeps alphabetic English tokens. No pretrained embeddings are used.

**Important:** The provided assignment PDF refers to Groups 1–6 from a previous assignment but does not contain their sentences or previous model settings. `data/groups.example.json` contains newly written demonstration sentences, not the original groups. Before submitting, copy it to `data/groups.json` and replace the six lists with the original sentences. Use the same preprocessing and Word2Vec/FastText settings as the previous assignment if they differ. The default code retrains the two baselines instead of loading unavailable previous models. Do not describe example-group results as an exact reproduction of the previous assignment.

| Parameter | Value |
|---|---|
| Vector size | 100 |
| Window | 5 |
| Epochs | 10 |
| Minimum count | 1 |
| GloVe learning rate | 0.05 |
| Random seed | 42 |
| Word2Vec / FastText | Skip-gram |
| FastText character n-grams | 3–6 |
| FastText hash buckets | 200,000 (configurable; use `--bucket 2000000` to match Gensim's default) |

## Installation — assignment-required library

`glove-python-binary` 0.2.0 provides old CPython 3.6–3.8 wheels for x86-64 Windows and Linux. Use an isolated Python 3.8 environment for this legacy dependency. Python 3.8 is end-of-life; use this environment only for the assignment. See [PyPI](https://pypi.org/project/glove-python-binary/).

Windows PowerShell, from the project folder:

```powershell
py -3.8 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-legacy.txt
.venv\Scripts\python.exe -m nltk.downloader brown
.venv\Scripts\python.exe main.py --groups data/groups.json
```

Linux (x86-64 with Python 3.8 installed):

```bash
python3.8 -m venv .venv
.venv/bin/python -m pip install -r requirements-legacy.txt
.venv/bin/python -m nltk.downloader brown
.venv/bin/python main.py --groups data/groups.json
```

For a demonstration without the original groups, replace `data/groups.json` with `data/groups.example.json`. Running `main.py` without arguments also uses the example groups and prints a warning.

## Alternative for modern Python

The assignment specifically requests `glove_python_binary` or `glove_python`. If the legacy package cannot be installed, the project includes a separate GloVe implementation of the weighted log co-occurrence objective with distance-weighted counts and AdaGrad, using Numba. This is an alternative, **not** the required library. Use only with instructor approval for submission. It learns separate word and context vectors and returns their sum; the legacy library uses its own parameterization. Results can therefore differ.

Python 3.11–3.13, in a separate virtual environment:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader brown
python main.py --backend native --groups data/groups.json
```

The Brown corpus is downloaded automatically if missing. Initial installation/download requires internet access. Training may need substantial RAM and CPU time, depending on the selected backend and FastText bucket count.

## Experiments

1. **OOV:** `teachable`, `unteacher`, `supercomputer`, `miscomputation`, `unnaturally`. The report distinguishes vocabulary membership from vector availability and prints actual corpus counts. FastText can synthesize vectors for unseen words; Word2Vec and GloVe cannot. A supplied test word that occurs in Brown is not truly OOV.
2. **Rare words:** cosine similarity for `unteachable / teacher`, `recomputation / computation`, `unnaturalness / natural`. Missing vectors are reported as `N/A`, not zero.
3. **Morphological relationships:** top five neighbors for `teaching` and `computation`, excluding the query word, for all three models. Families: teach → teacher → teaching → teaches; compute → computer → computation → computed → computational.
4. **Analogies:** vector arithmetic `b - a + c` for `teacher : teaching = computer : ?` and `natural : naturally = quick : ?`. Top five candidates are ranked by cosine similarity; input words are excluded. Actual results are reported, not forced to match expectations.

The native GloVe objective is `sum f(Xij) * (wi·cj + bi + bj - log(Xij))²`, with `f(x) = min((x/100)^0.75, 1)`. All nonzero co-occurrences within the context window are used. For the theory, see [Stanford GloVe](https://nlp.stanford.edu/projects/glove/).

## Output

Running the project creates:

```text
output/
├── models/
│   ├── word2vec.kv
│   ├── fasttext.kv
│   └── glove.kv
├── counts.json
├── metadata.json
├── results.json
└── results.md
```

Gensim may create additional `.npy` files alongside its saved models; keep them together. The metadata records parameters, corpus fingerprint and backend. `results.md` contains comparison tables and interpretation; `results.json` contains the same numeric results for further analysis. Reload and evaluate without training:

```bash
python main.py --evaluate-only
```

Use the same environment and `--output` location as the training run. Only load trusted local model files (Gensim serialization uses pickle).

## Tests and verification

In the modern environment:

```bash
python -m unittest discover -s tests -v
```

Verified in Python 3.13 with Gensim 4.4.0: all three tests passed, including actual training of all three models on the example groups, saving/reloading vectors, OOV handling, cosine similarity, analogy arithmetic, and all four experiment outputs. This is a smoke test, not a full Brown corpus evaluation. The full Brown run and legacy GloVe backend were not executed in the preparation environment: Brown was unavailable, the download failed, and the legacy package is incompatible with the available Python version. No full-corpus scores are supplied or fabricated.

## GitHub

Commit source, README, dependency files and data JSON. Generated models and reports in `output/` are ignored to avoid committing large files. After running with the original groups, copy `output/results.md` to `RESULTS.md` if your instructor expects actual comparison results in the repository. Keep the dataset provenance and backend visible.
