# Experiments

One-off studies that answer a question on the decisions board: "does eSSVI fit as well as SVI-JW?", "how many PCA
scores do we need?". They are not part of the pipeline and nothing imports them.

- One script per question: `experiments/YYYY-MM-DD_short_name.py`, importing models from `src/randr` (never copying them).
- Output goes to `reports/experiments/YYYY-MM-DD_short_name/`, never to a versioned name in `reports/` (no `_v7.png`).
- The script's docstring states the question, the card it feeds (e.g. `S1`), and the result in two or three lines once it has run.
- When the card is decided, the card's context quotes the result and links the script. The script stays as the record;
  the code that won moves into `src/randr` with a test.
