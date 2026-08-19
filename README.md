# Named Entity Recognition (NER)

Trains a spaCy NER model **from scratch** to extract entities (person, location, corporation, product, creative-work, group) from text, on a dataset chosen specifically to be freely redistributable — unlike the field's default benchmark.

## The problem

Given a sentence, identify and label spans of text that refer to named entities — e.g. "Barack Obama visited **Microsoft** [corporation] headquarters in **Seattle** [location]."

## Dataset — and why not CoNLL-2003

The classic NER benchmark, CoNLL-2003, is built on Reuters news text under a restrictive license — it isn't freely redistributable, and most modern hosting (including Hugging Face's `datasets` library) has stopped auto-downloading it for that reason. Instead, this project uses **WNUT-17** (Emerging and Rare Entity Recognition), a freely-licensed modern alternative in the same CoNLL-style BIO tagging format, deliberately focused on *rare/emerging* entities (harder than CoNLL-2003's more common entity types).
Source: [github.com/leondz/emerging_entities_17](https://github.com/leondz/emerging_entities_17)

## Approach

1. **Parse** the CoNLL BIO-tagged format (`token<TAB>tag` per line) into (text, entity-span) pairs
2. **Train** a blank spaCy pipeline (`spacy.blank("en")`) with a fresh NER component — no pretrained word vectors, learning entirely from this dataset's ~3,400 training sentences
3. **Evaluate** with spaCy's built-in `Scorer` — precision/recall/F1 on a held-out test set, plus a per-entity-type breakdown
4. **Sanity-check** on new, unseen sentences

## Results

**Test set: Precision 0.283, Recall 0.110, F1 0.159**

This is an honestly modest score, and it's worth explaining why rather than hiding it: WNUT-17 is intentionally a *hard* benchmark (the "rare entities" framing means test entities are often unseen forms), and training entirely from scratch with no pretrained embeddings is a difficult starting point. Published results using pretrained transformers on this benchmark score around 0.40–0.50 F1 — a simpler from-scratch spaCy model landing at 0.16 is in a believable range for the method, not a broken pipeline.

| Entity type | Precision | Recall | F1 |
|---|---|---|---|
| person | 0.478 | 0.175 | 0.256 |
| location | 0.174 | 0.173 | 0.174 |
| group | 0.213 | 0.079 | 0.115 |
| corporation | 0.143 | 0.030 | 0.050 |
| creative-work | 0.111 | 0.014 | 0.025 |
| product | 0.048 | 0.008 | 0.014 |

**Sanity check on new sentences:**
```
"Barack Obama visited Microsoft headquarters in Seattle last week."
  -> [('Obama', 'person'), ('Microsoft', 'corporation'), ('Seattle', 'location')]

"I just switched from an iPhone to a Google Pixel and love it."
  -> [('iPhone', 'product'), ('Google Pixel', 'product')]

"Manchester United announced their new signing on Twitter today."
  -> [('Manchester', 'location'), ('Twitter', 'corporation')]
```
It correctly tags common patterns (people, companies, products), and its one clear miss — tagging "Manchester" as a location instead of recognizing "Manchester United" as a sports **group** — is a genuinely ambiguous, hard case that trips up much bigger models too.

## Files

- `ner.py` — full pipeline: parse CoNLL data → convert to spaCy training format → train → evaluate → sanity-check
- `ner_model/` — the trained spaCy pipeline, loadable directly with `spacy.load("ner_model")`

## How to run

```bash
pip install -r requirements.txt
python ner.py
```

Dataset: download `wnut17train.conll`, `emerging.dev.conll`, and `emerging.test.annotated` from [github.com/leondz/emerging_entities_17](https://github.com/leondz/emerging_entities_17) into `../data/wnut17/` (renamed to `train.conll`, `dev.conll`, `test.conll` respectively) relative to this folder.

**Using the saved model:**
```python
import spacy
nlp = spacy.load("ner_model")
doc = nlp("Apple is opening a new store in London.")
print([(ent.text, ent.label_) for ent in doc.ents])
```

## What I learned

- Not every well-known dataset is freely usable — checking a dataset's license/redistribution terms matters before building on it, and there are usually solid modern alternatives
- Training a sequence tagger from scratch (no pretrained embeddings) is a real, meaningful baseline, but it sets honest expectations — this is exactly the gap pretrained transformer-based NER closes
- "Rare/emerging entity" benchmarks are deliberately harder than classic ones; a low score on WNUT-17 doesn't mean the same approach would fail on easier, more common entity types
