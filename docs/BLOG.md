# The photo was selling the wrong product

> **DRAFT for Mithuna to rewrite in her own voice.** Numbers in `[brackets]` don't exist yet: they come from the blind hand review (P16) and the Roboflow classifier (P17). Don't publish until they're filled in from `results/integrity_scores.json` and `results/usability_eval.json`.

I spent a few years working on product catalogs: taxonomies, attribute classifiers, and a lot of error analysis on why a model tagged a dress as a kurta. When I rebuilt that work as a portfolio project, Catalog Lens, I expected the interesting part to be the models. It turned out to be one CSV file I almost ignored.

## What I set out to build

Catalog Lens takes a fashion product's photo and title and predicts its attributes, finds similar products, compares a trained model against an LLM, and serves it all behind an API. I used a public dataset of about 44,000 fashion listings. The best model (CLIP image and text embeddings into a small fusion network) reached 0.767 macro-F1 on the held-out test set for predicting occasion. A TF-IDF baseline on titles alone got 0.747, and the gap wasn't statistically significant. That was useful to learn, but it isn't the story.

## The moment the duplicate check turned into something else

Early on I ran a standard leakage check: find near-identical images, so the same photo doesn't sit in both training and test data. It reported 222 pairs in the training set and I moved on.

Weeks later I asked a different question of the same pairs: **are any of these different products sold with the same photo?** A quick recount found 403 pairs, not 222. Before using either number I had to know which was right.

The 222 came from my own code. It kept only each item's single nearest neighbour, so when four listings shared a photo it counted at most four pairs instead of six. Worse, when two photos were pixel-identical, the search sometimes returned the twin before the item itself, and my code paired the item with itself and threw it away. I reproduced 222 exactly by re-running the old code. "The nearest neighbour of an item is itself" sounds safe, and it breaks on exact duplicates, which are exactly the cases this project is about.

Of the 403 pairs, 192 differ in at least one product field. One photo is listed as both a maroon saree and a grey Reebok T-shirt.

## How I built it

**Detector 1: same photo, different product.** CLIP embeddings find candidate pairs, but CLIP embeds meaning: two lipsticks in the same tube look identical to it even when the shades differ. So I added a perceptual hash, which compares the actual pixel layout. Of the 403 pairs, 377 are the same photo file and 26 are just similar-looking photos. Each flag gets a severity: different kind of product (high), different gender (medium), or colour only (low, because shade variants in identical packaging are often legitimate). That gives 184 suspected pairs.

**Detector 2: the photo contradicts its own description.** For each listing I score the photo against text prompts like "a photo of a black t-shirt" for every common colour, and do the same for article type and (on photos with a person) gender. A listing is flagged only when its stated value falls outside CLIP's top three *and* loses by a clear margin. CLIP misses all the time on correct listings, so "not the top pick" alone would flag thousands. I chose the threshold on the validation set to flag about 2%, froze it, and only then ran it on test: 1.99%. Some of the top flags: a "Puma Men Black T-shirt" whose photo shows briefs; a "Nike Men Printed Black T-shirt" whose photo shows a woman in a salwar suit.

**Stage 0, with Roboflow.** Some photos aren't product photos at all: size charts, label close-ups, collages, blanks. They cause false alarms in the colour check, because a size chart has no garment colour. I hand-labelled [602] images into five classes in Roboflow, trained a classifier there, and call it through the Roboflow Inference SDK before the detectors run. On my own labelled test split it reached [accuracy / per-class recall]. [One sentence on what it confused.]

## What I measured, and how

Every flag starts as "suspected". I reviewed [400] items blind: for each detector, 100 flagged and 100 random unflagged listings, shuffled together, with nothing on screen saying which was which. The random ones estimate what the detectors miss.

- Detector 1 precision: [x% (95% CI a–b)], weighted by severity because I reviewed every high-severity flag but only some of the low ones.
- Detector 2 precision: [x% (a–b)].
- Estimated share of test listings with a photo that can't be the listed product: [x% (a–b)].
- [Three examples of real errors, three convincing false alarms.]

## What didn't work

- **The colour check is weakest exactly where you'd expect:** light colours on white backgrounds, multi-colour items, and perfume, where "colour" describes the bottle.
- **The catalog's own taxonomy fights the detector.** Many sandals are filed under "Flats", so CLIP "disagrees" while actually being right. Some reused-photo pairs are the same product filed under two categories. That's a real catalog problem, just a different one, so my review had a separate verdict for it.
- **CLIP reads adult women as "girls".** About half the gender flags were this. It's a CLIP bias worth knowing about before using it on people.
- [Anything the review overturned.]

## What I'd do with real returns data

I don't have returns data, so I'm careful to call this a *risk*, not a cost. With it, the obvious test is whether flagged listings have higher "not as described" return rates than similar unflagged ones. That would turn a detector into a prioritised fix list: which photos to reshoot first. I'd also want photo upload dates, to catch the common cause, which is probably someone reusing a template photo when a new colour launches.

The code, the report and every number are in the repo: [github.com/murugeshmithuna/catalog-lens](https://github.com/murugeshmithuna/catalog-lens). The live report is at [murugeshmithuna.github.io/catalog-lens/report](https://murugeshmithuna.github.io/catalog-lens/report/).
