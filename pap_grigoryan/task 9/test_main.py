import math
import tempfile
import unittest
from pathlib import Path
from main import LABELS, MarkovSpamClassifier, evaluate, load_csv, split_dataset, tokenize


class SpamTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            ("ham", "see you soon"), ("ham", "see you at home"),
            ("ham", "see you today"), ("ham", "call me at home"),
            ("ham", "call me soon"),
            ("spam", "win free prize"), ("spam", "win free cash"),
            ("spam", "win free rewards"), ("spam", "claim free prize"),
            ("spam", "claim free cash"),
        ]

    def test_normalized_probabilities(self):
        model = MarkovSpamClassifier().fit(self.records)
        for label in LABELS:
            self.assertAlmostEqual(sum(model.initial_probability(label, word)
                                       for word in model.vocabulary), 1)
            for previous in ["win", "free", "not-in-vocabulary"]:
                self.assertAlmostEqual(sum(model.transition_probability(label, previous, word)
                                           for word in model.vocabulary), 1)
        self.assertAlmostEqual(math.exp(model.log_prior["spam"]), 0.5)

    def test_predictions(self):
        model = MarkovSpamClassifier().fit(self.records)
        self.assertEqual(model.predict("win free cash"), "spam")
        self.assertEqual(model.predict("see you soon"), "ham")
        self.assertTrue(all(math.isfinite(x) for x in model.scores("unseen tokens").values()))
        self.assertAlmostEqual(sum(model.predict_proba("unseen tokens").values()), 1)
        self.assertEqual(evaluate(model, self.records)[0], 1)

    def test_split(self):
        train, test = split_dataset(self.records)
        self.assertEqual((len(train), len(test)), (8, 2))
        self.assertEqual(set(train).intersection(test), set())
        self.assertEqual(set(label for label, _ in test), set(LABELS))
        self.assertEqual((train, test), split_dataset(self.records))

    def test_csv_and_tokenization(self):
        self.assertEqual(tokenize("WIN, free! 123"), ["win", "free", "123"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spam.csv"
            for header in ["label,message", "v1,v2"]:
                path.write_text(header + '\nham,"Hello, friend"\nspam,Win free cash\n',
                                encoding="utf-8")
                self.assertEqual(load_csv(path),
                                 [("ham", "Hello, friend"), ("spam", "Win free cash")])


if __name__ == "__main__":
    unittest.main()
