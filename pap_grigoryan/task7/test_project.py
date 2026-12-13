import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from gensim.models import KeyedVectors
from main import (ROOT, analogy, evaluate, load_groups, load_models, nearest,
                  run, similarity, tokenize, vector)


class ProjectTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize('The TEACHER, 123.'), ['the', 'teacher'])

    def test_analogy_arithmetic(self):
        kv = KeyedVectors(2)
        kv.add_vectors(['a', 'b', 'c', 'd', 'e'], np.array([[1, 0], [2, 0], [0, 1], [1, 1], [-1, 1]], dtype=np.float32))
        self.assertEqual(analogy(kv, 'a', 'b', 'c')[0]['word'], 'd')
        self.assertIsNone(vector(kv, 'unknown'))
        self.assertIsNone(similarity(kv, 'a', 'unknown'))
        self.assertAlmostEqual(similarity(kv, 'a', 'b'), 1.0)
        self.assertNotIn('a', [r['word'] for r in nearest(kv, vector(kv, 'a'), {'a'})])

    def test_end_to_end_native(self):
        sentences = load_groups(ROOT / 'data' / 'groups.example.json')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run(sentences, output, 'native', 1000, 'SMOKE TEST ONLY; example groups, no Brown')
            models = load_models(output)
            for kv in models.values():
                self.assertEqual(kv.vector_size, 100)
            self.assertIsNone(vector(models['Word2Vec'], 'unteacher'))
            self.assertIsNone(vector(models['GloVe'], 'unteacher'))
            self.assertIsNotNone(vector(models['FastText'], 'unteacher'))
            result = json.loads((output / 'results.json').read_text())
            self.assertEqual([len(result[k]) for k in ['oov', 'rare_words', 'neighbors', 'analogies']], [15, 9, 6, 6])
            for row in result['neighbors'] + result['analogies']:
                self.assertEqual(len(row['top5']), 5)
            for row in result['rare_words']:
                self.assertTrue(-1 <= row['similarity'] <= 1)
            self.assertTrue((output / 'results.md').exists())


if __name__ == '__main__':
    unittest.main()
