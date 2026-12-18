import argparse
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("ham", "spam")
UNK = "<UNK>"
DEFAULT_DATA = Path(__file__).resolve().parent / "spam.csv"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_csv(path):
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with path.open(encoding=encoding, newline="") as source:
                reader = csv.DictReader(source)
                headers = {header.strip().lower(): header for header in (reader.fieldnames or [])}
                label_key = headers.get("label", headers.get("v1"))
                message_key = headers.get("message", headers.get("v2"))
                if not label_key or not message_key:
                    raise ValueError("CSV must contain label,message (or v1,v2) columns.")
                records = []
                for row in reader:
                    label = (row.get(label_key) or "").strip().lower()
                    message = (row.get(message_key) or "").strip()
                    if not label and not message:
                        continue
                    if label not in LABELS:
                        raise ValueError(f"Invalid label at CSV line {reader.line_num}: {label!r}")
                    if tokenize(message):
                        records.append((label, message))
                return records
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the CSV file.")


def split_dataset(records, test_fraction=0.2, seed=42):
    if not 0 < test_fraction < 1:
        raise ValueError("Test fraction must be between 0 and 1.")
    rng = random.Random(seed)
    train, test = [], []
    for label in LABELS:
        group = [record for record in records if record[0] == label]
        if len(group) < 2:
            raise ValueError(f"At least two {label} records are required.")
        rng.shuffle(group)
        size = max(1, min(len(group) - 1, round(len(group) * test_fraction)))
        test.extend(group[:size])
        train.extend(group[size:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


class MarkovSpamClassifier:
    def __init__(self, epsilon=1.0):
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite.")
        self.epsilon = epsilon
        self.vocabulary = set()
        self.class_vocabulary = {label: set() for label in LABELS}
        self.class_counts = Counter()
        self.initial_counts = {label: Counter() for label in LABELS}
        self.transitions = {label: defaultdict(Counter) for label in LABELS}
        self.outgoing_counts = {label: Counter() for label in LABELS}
        self.log_prior = {}

    def fit(self, records):
        self.__init__(self.epsilon)
        for label, message in records:
            if label not in LABELS:
                raise ValueError(f"Invalid label: {label}")
            words = tokenize(message)
            if not words:
                continue
            self.class_counts[label] += 1
            self.class_vocabulary[label].update(words)
            self.vocabulary.update(words)
            self.initial_counts[label][words[0]] += 1
            for previous, current in zip(words, words[1:]):
                self.transitions[label][previous][current] += 1
                self.outgoing_counts[label][previous] += 1

        if any(self.class_counts[label] == 0 for label in LABELS):
            raise ValueError("Training needs nonempty messages from both classes.")
        self.vocabulary.add(UNK)
        total = sum(self.class_counts.values())
        self.log_prior = {label: math.log(self.class_counts[label] / total) for label in LABELS}
        return self

    def initial_probability(self, label, word):
        word = word if word in self.vocabulary else UNK
        return (self.initial_counts[label][word] + self.epsilon) / (
            self.class_counts[label] + self.epsilon * len(self.vocabulary)
        )

    def transition_probability(self, label, previous, current):
        previous = previous if previous in self.vocabulary else UNK
        current = current if current in self.vocabulary else UNK
        count = self.transitions[label].get(previous, {}).get(current, 0)
        return (count + self.epsilon) / (
            self.outgoing_counts[label][previous] + self.epsilon * len(self.vocabulary)
        )

    def scores(self, message):
        if not self.log_prior:
            raise ValueError("Train the classifier before prediction.")
        words = tokenize(message)
        result = {}
        for label in LABELS:
            score = self.log_prior[label]
            if words:
                score += math.log(self.initial_probability(label, words[0]))
                for previous, current in zip(words, words[1:]):
                    score += math.log(self.transition_probability(label, previous, current))
            result[label] = score
        return result

    def predict_proba(self, message):
        scores = self.scores(message)
        largest = max(scores.values())
        weights = {label: math.exp(score - largest) for label, score in scores.items()}
        total = sum(weights.values())
        return {label: weight / total for label, weight in weights.items()}

    def predict(self, message):
        scores = self.scores(message)
        return "spam" if scores["spam"] > scores["ham"] else "ham"


def evaluate(model, records):
    if not records:
        raise ValueError("Evaluation data is empty.")
    matrix = Counter((label, model.predict(message)) for label, message in records)
    accuracy = sum(matrix[label, label] for label in LABELS) / len(records)
    return accuracy, matrix


def main():
    parser = argparse.ArgumentParser(description="Markov/Bayes SMS spam classifier")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--message", action="append", default=[])
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    try:
        records = load_csv(args.data)
        train, test = split_dataset(records, seed=args.seed)
        model = MarkovSpamClassifier(args.epsilon).fit(train)
        accuracy, matrix = evaluate(model, test)
        print(f"Train: {len(train)} | Test: {len(test)}")
        print(f"Vocabulary: {len(model.vocabulary)} (including UNK)")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"True ham: {matrix['ham', 'ham']} | False spam: {matrix['ham', 'spam']}")
        print(f"True spam: {matrix['spam', 'spam']} | False ham: {matrix['spam', 'ham']}")

        def show(message):
            probabilities = model.predict_proba(message)
            print(f"{model.predict(message).upper()} | "
                  f"ham={probabilities['ham']:.2%} spam={probabilities['spam']:.2%}")

        for message in args.message:
            show(message)
        if args.interactive:
            while True:
                message = input("SMS (Enter to exit): ").strip()
                if not message:
                    break
                show(message)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
