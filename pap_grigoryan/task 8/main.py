import argparse
import os
import re
import unicodedata
from pathlib import Path

from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec


BASE = Path(__file__).resolve().parent
WORD = re.compile(r"[ա-ֆև]+")
NUMBER = re.compile(r"\d+(?:\s*[/.:,\-–]\s*\d+)*(?:\s*թ(?=\W|$)|[-‐‑–][ա-ֆև]+)?", re.UNICODE)
SENTENCE = re.compile(r"[։.!?…:]+|\r?\n+")
ARMENIAN_MARKS = re.compile(r"[՚՛՜՝՞՟]")
CATEGORIES = ("accidents", "culture", "economy", "politics", "society", "sport", "weather")


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = NUMBER.sub(" ", text)
    text = ARMENIAN_MARKS.sub("", text.replace("՝", " "))
    for sentence in SENTENCE.split(text):
        words = WORD.findall(sentence)
        if words:
            yield words


def resolve_corpus(path):
    if path.is_file() and path.suffix.lower() == ".7z":
        import py7zr

        destination = path.parent / (path.stem + "_extracted")
        if not (destination / path.stem / "train").is_dir():
            with py7zr.SevenZipFile(path, mode="r") as archive:
                archive.extractall(path=destination)
        path = destination
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if (path / "train").is_dir():
        path = path / "train"
    elif not any((path / category).is_dir() for category in CATEGORIES):
        candidates = sorted(p for p in path.rglob("train") if p.is_dir())
        if len(candidates) == 1:
            path = candidates[0]
        else:
            raise ValueError("Could not identify the training directory.")
    missing = [category for category in CATEGORIES if not (path / category).is_dir()]
    if missing:
        raise ValueError(f"Missing categories: {', '.join(missing)}")
    files = sorted(file for category in CATEGORIES for file in (path / category).rglob("*.txt"))
    if not files:
        raise ValueError("No training text files found.")
    return path, files


class ArmenianCorpus:
    def __init__(self, files):
        self.files = files

    def __iter__(self):
        for file in self.files:
            yield from tokenize(file.read_text(encoding="utf-8-sig"))


class EpochProgress(CallbackAny2Vec):
    def __init__(self, total):
        self.total = total
        self.epoch = 0

    def on_epoch_end(self, model):
        self.epoch += 1
        print(f"Epoch {self.epoch}/{self.total} complete", flush=True)


def train(data, output):
    root, files = resolve_corpus(data)
    sentences = ArmenianCorpus(files)
    model = Word2Vec(
        vector_size=300,
        window=5,
        min_count=5,
        sg=1,
        negative=15,
        hs=0,
        epochs=20,
        sample=1e-3,
        seed=42,
        workers=min(4, os.cpu_count() or 1),
    )
    print(f"Training directory: {root}", flush=True)
    print(f"Training articles: {len(files)}", flush=True)
    model.build_vocab(sentences)
    if not len(model.wv):
        raise ValueError("No words meet the minimum frequency of 5.")
    print(f"Sentences: {model.corpus_count:,}", flush=True)
    print(f"Tokens: {model.corpus_total_words:,}", flush=True)
    print(f"Vocabulary: {len(model.wv):,}", flush=True)
    model.train(
        sentences,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        callbacks=[EpochProgress(model.epochs)],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    print(f"Model saved: {output}", flush=True)
    return model


def show_similar(model, query, topn=10):
    words = list(tokenize(query))
    tokens = [word for sentence in words for word in sentence]
    if len(tokens) != 1:
        print("Enter one Armenian word.")
        return
    word = tokens[0]
    if word not in model.wv:
        print(f"Word not in vocabulary: {word}")
        return
    print(f"\nSimilar words for {word}:")
    for similar, score in model.wv.most_similar(word, topn=topn):
        print(f"{similar}: {score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Armenian Word2Vec Skip-gram")
    parser.add_argument("--data", type=Path, default=BASE / "ilur-news-corpus.7z")
    parser.add_argument("--model", type=Path, default=BASE / "models" / "armenian_word2vec.model")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--word", nargs="+")
    args = parser.parse_args()
    if args.model.is_file() and not args.retrain:
        model = Word2Vec.load(str(args.model))
        print(f"Model loaded: {args.model}")
    else:
        data = args.data
        if not data.exists() and data == BASE / "ilur-news-corpus.7z":
            data = BASE / "ilur-news-corpus"
        model = train(data, args.model)
    if args.word:
        for word in args.word:
            show_similar(model, word)
        return
    for word in ("հայաստան", "ֆուտբոլ", "տնտեսություն"):
        show_similar(model, word)
    while True:
        try:
            word = input("\nArmenian word (Enter to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not word:
            break
        show_similar(model, word)


if __name__ == "__main__":
    main()
