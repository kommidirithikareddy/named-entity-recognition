"""
Project 5: Named Entity Recognition (NER)

Extracts entities (person, location, corporation, product, creative-work,
group) from text by training a spaCy NER model from scratch.

Dataset: WNUT-17 (Emerging and Rare Entity Recognition) - a modern,
freely-licensed alternative to CoNLL-2003 (which has Reuters copyright
restrictions and isn't freely redistributable). WNUT-17 uses the same
CoNLL-style BIO tagging format and the same "train a sequence tagger,
evaluate with F1" workflow.
Source: github.com/leondz/emerging_entities_17

Pipeline: parse CoNLL BIO format -> convert to spaCy training examples ->
train a blank spaCy NER pipeline -> evaluate precision/recall/F1 on the
held-out test set -> try it on new sentences.
"""

import random
from pathlib import Path

import spacy
from spacy.scorer import Scorer
from spacy.training import Example, offsets_to_biluo_tags

DATA_DIR = Path(__file__).parent / ".." / "data" / "wnut17"
OUT_DIR = Path(__file__).parent
N_EPOCHS = 25


def parse_conll(path: Path):
    """Yields (tokens, tags) per sentence from a CoNLL-format BIO file."""
    tokens, tags = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            if tokens:
                yield tokens, tags
                tokens, tags = [], []
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        token, tag = parts
        tokens.append(token)
        tags.append(tag)
    if tokens:
        yield tokens, tags


def to_spacy_format(tokens, tags):
    """Rebuild raw text + character-offset entity spans from BIO-tagged tokens."""
    text = ""
    entities = []
    start = None
    label = None

    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        char_start = len(text)
        text += tok
        char_end = len(text)
        if i < len(tokens) - 1:
            text += " "

        if tag.startswith("B-"):
            if start is not None:
                entities.append((start, prev_end, label))
            start, label = char_start, tag[2:]
            prev_end = char_end
        elif tag.startswith("I-") and start is not None and tag[2:] == label:
            prev_end = char_end
        else:
            if start is not None:
                entities.append((start, prev_end, label))
                start, label = None, None

    if start is not None:
        entities.append((start, prev_end, label))

    return text, {"entities": entities}


def load_dataset(filename):
    return [to_spacy_format(tokens, tags) for tokens, tags in parse_conll(DATA_DIR / filename)]


def evaluate(nlp, data):
    scorer = Scorer()
    examples = []
    for text, annot in data:
        pred_doc = nlp(text)
        gold_doc = nlp.make_doc(text)
        example = Example.from_dict(gold_doc, annot)
        example.predicted = pred_doc
        examples.append(example)
    return scorer.score(examples)


def main():
    print("Loading and converting WNUT-17 data...")
    train_data = load_dataset("train.conll")
    dev_data = load_dataset("dev.conll")
    test_data = load_dataset("test.conll")
    print(f"train: {len(train_data)} sentences, dev: {len(dev_data)}, test: {len(test_data)}")

    labels = sorted({label for _, annot in train_data for *_ , label in annot["entities"]})
    print("Entity labels:", labels)

    print("\nExample training instance:")
    print(train_data[10])

    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    for label in labels:
        ner.add_label(label)

    train_examples = []
    for text, annot in train_data:
        doc = nlp.make_doc(text)
        # skip examples where BILOU alignment fails (rare tokenization mismatches)
        try:
            tags = offsets_to_biluo_tags(doc, annot["entities"])
            if "-" in tags:
                continue
        except Exception:
            continue
        train_examples.append(Example.from_dict(doc, annot))
    print(f"\n{len(train_examples)} / {len(train_data)} training sentences usable after alignment check")

    print(f"\nTraining for {N_EPOCHS} epochs...")
    optimizer = nlp.begin_training()
    for epoch in range(N_EPOCHS):
        random.shuffle(train_examples)
        losses = {}
        for batch in spacy.util.minibatch(train_examples, size=16):
            nlp.update(batch, sgd=optimizer, losses=losses, drop=0.3)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            dev_scores = evaluate(nlp, dev_data)
            print(f"epoch {epoch+1:2d}  loss={losses.get('ner', 0):.2f}  "
                  f"dev F1={dev_scores['ents_f']:.3f}")

    print("\n=== Final evaluation on TEST set ===")
    test_scores = evaluate(nlp, test_data)
    print(f"Precision: {test_scores['ents_p']:.3f}")
    print(f"Recall   : {test_scores['ents_r']:.3f}")
    print(f"F1       : {test_scores['ents_f']:.3f}")

    print("\nPer-entity-type F1:")
    for label, scores in sorted(test_scores["ents_per_type"].items()):
        print(f"  {label:15s} P={scores['p']:.3f}  R={scores['r']:.3f}  F1={scores['f']:.3f}")

    nlp.to_disk(OUT_DIR / "ner_model")
    print(f"\nSaved trained model to {OUT_DIR / 'ner_model'}")

    print("\nSanity check on new sentences:")
    samples = [
        "Barack Obama visited Microsoft headquarters in Seattle last week.",
        "I just switched from an iPhone to a Google Pixel and love it.",
        "Manchester United announced their new signing on Twitter today.",
    ]
    for sample in samples:
        doc = nlp(sample)
        ents = [(ent.text, ent.label_) for ent in doc.ents]
        print(f"  '{sample}'\n    -> {ents}")


if __name__ == "__main__":
    main()
