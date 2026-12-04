import argparse
from train_lda import preprocess
from label_topics import load_assets, load_labels

SAMPLES = ['The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.', 'Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team published their findings in Nature journal. This discovery could provide insights into planetary formation.', "The basketball team won the championship after an incredible final game. The players celebrated with fans in the stadium. It was the team's first title in twenty years.", 'Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation next week. The policy will affect millions of citizens across the country.', 'I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.']

def classify(text, model, dictionary, labels):
    bow = dictionary.doc2bow(preprocess(text))
    if not bow:
        return []
    topics = model.get_document_topics(bow, minimum_probability=0)
    return [(labels[str(i)], float(p), [w for w, _ in model.show_topic(i, 5)])
            for i, p in sorted(topics, key=lambda x: x[1], reverse=True)[:3]]

def display(text, model, dictionary, labels):
    print('\nDocument:', ' '.join(text.split())[:220])
    results = classify(text, model, dictionary, labels)
    if not results:
        print('No known vocabulary in this document.')
    for rank, (name, probability, words) in enumerate(results, 1):
        print(f'{rank}. {name}: {probability:.2%} | Keywords: {", ".join(words)}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', help='Classify an additional document')
    args = parser.parse_args()
    model, dictionary = load_assets()
    labels = load_labels(model)
    print('Available topics:')
    for i, name in labels.items():
        print(f'{i}: {name}')
    for text in SAMPLES:
        display(text, model, dictionary, labels)
    if args.text:
        display(args.text, model, dictionary, labels)

if __name__ == '__main__':
    main()
