# Human checks (Mithuna's to do)

The integrity review and the usability labels were done by Claude vision models. These two checks measure how far
those AI judgments can be trusted. Both pages are blind: they never show the AI's answer or which items were flagged.

## Step 1: blind integrity review (about 1.5 hours for 150 items)

1. `cd ~/catalog-lens && source .venv/bin/activate`
2. `open artifacts/integrity_review.html` (if it's missing, ask Claude; don't re-run the review builder, it resets the review sheet)
3. Start at item 1 and go **in order**. The order is a random shuffle, so items 1–N are a random sample; skipping around
   would bias it. Keys: `1` real error, `2` legit, `3` unsure, `4` same product with conflicting labels (pairs only).
   Be strict: "real error" only when the photo clearly cannot be the listed product.
4. Stop at 150 or more (all 400 is best). Progress saves in the browser, so you can stop and come back.
5. Click **Download review_labels.csv**, then run `python scripts/compare_review.py ~/Downloads/review_labels.csv`
6. If you did all 400, also run `python scripts/score_review.py ~/Downloads/review_labels.csv --reviewer human`

Output: `results/review_agreement.json` (agreement, Cohen's kappa, your precision vs the AI's on the same items, and
every disagreement). A partial review never overwrites the AI sheet.

## Step 2: label 100 usability images (about 15 minutes)

1. `python scripts/make_usability_label_page.py` (opens `artifacts/usability_label.html`)
2. Label all 100 with keys `1`–`5`. Judge the image type, not the product.
3. Click **Download usability_labels_human.csv**, then run
   `python scripts/compare_usability_labels.py ~/Downloads/usability_labels_human.csv`

Output: `results/usability_agreement.json`. The 100 include all 7 images the AI called multi/collage, so the rare class
gets checked.

## Step 3: tell Claude "review done"

Claude then adds the agreement numbers to the README, report and blog, and pushes. Only after this can the resume say
"human-reviewed" (and then only for the items you reviewed).
