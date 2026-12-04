from pathlib import Path
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import tokenize
from sklearn.datasets import fetch_20newsgroups

MODELS = Path(__file__).resolve().parent / 'models'

def preprocess(text):
    return [w for w in tokenize(text, lowercase=True, deacc=True)
            if len(w) >= 3 and w not in STOPWORDS]

def train():
    dataset = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'))
    documents = [preprocess(text) for text in dataset.data[:1000]]
    dictionary = Dictionary(documents)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
    corpus = [dictionary.doc2bow(doc) for doc in documents]
    if not len(dictionary):
        raise ValueError('No terms remain after filtering')
    print(f'Documents: {len(corpus)} | Vocabulary: {len(dictionary)}')
    model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=10,
                     passes=15, alpha='auto', eta='auto', random_state=42)
    MODELS.mkdir(exist_ok=True)
    model.save(str(MODELS / 'lda.model'))
    dictionary.save(str(MODELS / 'dictionary.dict'))
    (MODELS / 'topic_labels.json').unlink(missing_ok=True)
    for topic in range(model.num_topics):
        print(f'Topic {topic}: ' + ', '.join(w for w, _ in model.show_topic(topic, 15)))

if __name__ == '__main__':
    train()
