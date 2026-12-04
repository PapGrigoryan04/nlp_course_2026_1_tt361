import json
from gensim.models import LdaModel
from gensim.corpora import Dictionary
from train_lda import MODELS

def load_assets():
    return (LdaModel.load(str(MODELS / 'lda.model')),
            Dictionary.load(str(MODELS / 'dictionary.dict')))

def load_labels(model):
    path = MODELS / 'topic_labels.json'
    saved = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    return {str(i): saved.get(str(i), f'Topic {i}') for i in range(model.num_topics)}

def main():
    model, dictionary = load_assets()
    labels = load_labels(model)
    for i in range(model.num_topics):
        print(f'\nTopic {i}')
        for word, weight in model.show_topic(i, topn=20):
            print(f'{word:20s} {weight:.4f}')
        key = str(i)
        labels[key] = input(f'Name [{labels[key]}]: ').strip() or labels[key]
    (MODELS / 'topic_labels.json').write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nFinal labels:')
    for key, name in labels.items():
        print(f'{key}: {name}')

if __name__ == '__main__':
    main()
