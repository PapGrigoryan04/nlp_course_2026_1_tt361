"""Train and compare Word2Vec, FastText and GloVe on the same corpus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec

ROOT = Path(__file__).resolve().parent
VECTOR_SIZE = 100
WINDOW = 5
EPOCHS = 10
MIN_COUNT = 1
LEARNING_RATE = 0.05
SEED = 42
OOV_WORDS = ['teachable', 'unteacher', 'supercomputer', 'miscomputation', 'unnaturally']
RARE_PAIRS = [('unteachable', 'teacher'), ('recomputation', 'computation'),
              ('unnaturalness', 'natural')]
FAMILIES = [['teach', 'teacher', 'teaching', 'teaches'],
            ['compute', 'computer', 'computation', 'computed', 'computational']]
ANALOGIES = [('teacher', 'teaching', 'computer'), ('natural', 'naturally', 'quick')]


def tokenize(text):
    return re.findall(r'[a-z]+', text.lower())


def load_groups(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = {'group_' + str(i) for i in range(1, 7)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError('Groups JSON must contain group_1 through group_6.')
    sentences = []
    for name in sorted(data):
        group = data[name]
        if not isinstance(group, list) or not group or any(
                not isinstance(s, str) or not tokenize(s) for s in group):
            raise ValueError('Each group must contain nonempty sentences: ' + name)
        sentences.extend(tokenize(s) for s in group)
    return sentences


def load_corpus(groups_path):
    import nltk
    from nltk.corpus import brown
    try:
        brown.ensure_loaded()
    except LookupError:
        if not nltk.download('brown', quiet=True):
            raise RuntimeError('Brown download failed. Run python -m nltk.downloader brown with internet access.')
        brown.ensure_loaded()
    sentences = [tokenize(' '.join(s)) for s in brown.sents()]
    return [s for s in sentences if s] + load_groups(groups_path)


def train_glove(sentences, backend):
    if backend == 'library':
        try:
            from glove import Corpus, Glove
        except ImportError as exc:
            raise RuntimeError('Install requirements-legacy.txt on Python 3.8, or explicitly use --backend native.') from exc
        corpus = Corpus()
        # Corpus.fit keeps every observed word (min_count=1).
        corpus.fit(sentences, window=WINDOW)
        model = Glove(no_components=VECTOR_SIZE, learning_rate=LEARNING_RATE,
                      random_state=SEED)
        model.fit(corpus.matrix, epochs=EPOCHS, no_threads=1, verbose=True)
        model.add_dictionary(corpus.dictionary)
        words = sorted(model.dictionary, key=model.dictionary.get)
        vectors = model.word_vectors
    else:
        from native_glove import fit_glove
        words, vectors = fit_glove(sentences, VECTOR_SIZE, WINDOW,
                                   EPOCHS, LEARNING_RATE, SEED)
    kv = KeyedVectors(vector_size=VECTOR_SIZE)
    kv.add_vectors(words, np.asarray(vectors, dtype=np.float32))
    return kv


def train_models(sentences, backend, output, bucket):
    options = dict(vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
                   epochs=EPOCHS, sg=1, workers=1, seed=SEED)
    print('Training Word2Vec...', flush=True)
    w2v = Word2Vec(sentences=sentences, **options)
    print('Training FastText...', flush=True)
    ft = FastText(sentences=sentences, min_n=3, max_n=6, bucket=bucket, **options)
    print('Training GloVe...', flush=True)
    glove = train_glove(sentences, backend)
    models = output / 'models'
    models.mkdir(parents=True, exist_ok=True)
    w2v.wv.save(str(models / 'word2vec.kv'))
    ft.wv.save(str(models / 'fasttext.kv'))
    glove.save(str(models / 'glove.kv'))
    return load_models(output)


def load_models(output):
    return {label: KeyedVectors.load(str(output / 'models' / filename))
            for label, filename in [('Word2Vec', 'word2vec.kv'),
                                    ('FastText', 'fasttext.kv'), ('GloVe', 'glove.kv')]}


def vector(kv, word):
    # FastText can synthesize a vector even if the word is not in key_to_index.
    try:
        v = kv.get_vector(word)
    except KeyError:
        return None
    return v if np.isfinite(v).all() and np.linalg.norm(v) > 0 else None


def similarity(kv, a, b):
    x, y = vector(kv, a), vector(kv, b)
    if x is None or y is None:
        return None
    return float(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1))


def nearest(kv, query, exclude, topn=5):
    if query is None or not np.isfinite(query).all() or np.linalg.norm(query) == 0:
        return None
    kv.fill_norms()
    scores = kv.get_normed_vectors() @ (query / np.linalg.norm(query))
    # Exclude all input words, including those used in analogies.
    for word in exclude:
        if word in kv.key_to_index:
            scores[kv.key_to_index[word]] = -np.inf
    order = np.argsort(-scores, kind='stable')
    return [{'word': kv.index_to_key[i], 'score': float(np.clip(scores[i], -1, 1))}
            for i in order if np.isfinite(scores[i])][:topn]


def analogy(kv, a, b, c):
    va, vb, vc = (vector(kv, w) for w in (a, b, c))
    if any(v is None for v in (va, vb, vc)):
        return None
    return nearest(kv, vb - va + vc, {a, b, c})


def evaluate(models, counts):
    result = {'oov': [], 'rare_words': [], 'neighbors': [], 'analogies': []}
    for word in OOV_WORDS:
        for name, kv in models.items():
            result['oov'].append(dict(word=word, model=name, count=counts.get(word, 0),
                                      in_vocabulary=word in kv.key_to_index,
                                      vector_available=vector(kv, word) is not None))
    for a, b in RARE_PAIRS:
        for name, kv in models.items():
            result['rare_words'].append(dict(word=a, related=b, count=counts.get(a, 0),
                                             model=name, similarity=similarity(kv, a, b)))
    for word in ['teaching', 'computation']:
        for name, kv in models.items():
            result['neighbors'].append(dict(word=word, model=name,
                                            top5=nearest(kv, vector(kv, word), {word})))
    for a, b, c in ANALOGIES:
        for name, kv in models.items():
            result['analogies'].append(dict(analogy=f'{a} : {b} = {c} : ?', model=name,
                                            top5=analogy(kv, a, b, c)))
    return result


def write_report(result, metadata, output):
    (output / 'results.json').write_text(json.dumps(dict(metadata=metadata, **result),
                                                     indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# GloVe vs Word2Vec vs FastText', '',
             'Corpus: ' + metadata['corpus'],
             'GloVe backend: ' + metadata['backend'], '',
             '## Experiment 1 — OOV behavior', '',
             '| Word | Corpus count | Model | In vocabulary | Vector available |',
             '|---|---:|---|---|---|']
    for row in result['oov']:
        lines.append('| {word} | {count} | {model} | {in_vocabulary} | {vector_available} |'.format(**row))
    lines += ['', 'A listed test word is only truly OOV when absent from the training vocabulary.', '',
              '## Experiment 2 — Rare words', '',
              '| Pair | Rare-word count | Model | Cosine similarity |', '|---|---:|---|---:|']
    for row in result['rare_words']:
        score = 'N/A' if row['similarity'] is None else f"{row['similarity']:.4f}"
        lines.append(f"| {row['word']} / {row['related']} | {row['count']} | {row['model']} | {score} |")
    for key, title, label in [('neighbors', 'Experiment 3 — Morphological relationships', 'word'),
                               ('analogies', 'Experiment 4 — Morphological analogies', 'analogy')]:
        lines += ['', '## ' + title, '', '| Query | Model | Top 5 (cosine similarity) |', '|---|---|---|']
        for row in result[key]:
            items = row['top5']
            text = ', '.join(f"{x['word']} ({x['score']:.4f})" for x in items) if items else 'N/A'
            lines.append(f"| {row[label]} | {row['model']} | {text} |")
    lines += ['', '## Interpretation', '',
              'Word2Vec and GloVe cannot synthesize unseen word vectors. FastText uses character n-grams; availability does not prove semantic accuracy.',
              'Rare-word similarities and nearest neighbors should be interpreted alongside actual corpus frequencies. Higher similarity does not by itself prove a better model.',
              'Analogy results are empirical: the expected quick/quickly relationship may not be recovered by a small corpus or short training run.',
              'N/A means a required vector was unavailable; it is not a zero similarity.', '']
    report = '\n'.join(lines)
    (output / 'results.md').write_text(report, encoding='utf-8')
    print(report)


def run(sentences, output, backend, bucket, corpus_label):
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter(w for sentence in sentences for w in sentence)
    models = train_models(sentences, backend, output, bucket)
    metadata = dict(corpus=corpus_label, backend=backend, sentences=len(sentences),
                    tokens=sum(counts.values()), vocabulary=len(counts),
                    corpus_sha256=hashlib.sha256(json.dumps(sentences, separators=(',', ':')).encode()).hexdigest(),
                    vector_size=VECTOR_SIZE, window=WINDOW, epochs=EPOCHS, min_count=MIN_COUNT,
                    glove_learning_rate=LEARNING_RATE, seed=SEED, sg=1, fasttext_bucket=bucket,
                    morphological_families=FAMILIES)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (output / 'counts.json').write_text(json.dumps(counts), encoding='utf-8')
    write_report(evaluate(models, counts), metadata, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', type=Path, default=ROOT / 'data' / 'groups.example.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'output')
    parser.add_argument('--backend', choices=['library', 'native'], default='library')
    parser.add_argument('--bucket', type=int, default=200000, help='FastText n-gram hash buckets')
    parser.add_argument('--evaluate-only', action='store_true', help='Reload saved vectors; do not train')
    args = parser.parse_args()
    if args.evaluate_only:
        metadata = json.loads((args.output / 'metadata.json').read_text(encoding='utf-8'))
        counts = json.loads((args.output / 'counts.json').read_text(encoding='utf-8'))
        write_report(evaluate(load_models(args.output), counts), metadata, args.output)
    else:
        if args.bucket < 1:
            parser.error('--bucket must be positive')
        if args.groups.resolve() == (ROOT / 'data' / 'groups.example.json').resolve():
            print('WARNING: example Groups 1–6 are not the original assignment sentences.', flush=True)
        run(load_corpus(args.groups), args.output, args.backend, args.bucket,
            'Brown + ' + args.groups.name)


if __name__ == '__main__':
    main()
