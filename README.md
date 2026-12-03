# Trump on Reddit

A project exploring how support for and opposition to Donald Trump changed on Reddit between his first and second presidential terms.

We compare January–June of 2017, 2018, 2025 and 2026 across six communities: r/politics, r/PoliticalDiscussion, r/democrats, r/Republican, r/Conservative and r/AskTrumpSupporters. Pew Research and YouGov approval data provide an external comparison.

Top-level comments are classified as **against**, **neutral** or **pro** using Claude labels and a trained text classifier.

## Main notebook

[Final EDA](notebooks/EDA/top_comments_final_eda_v2.ipynb) contains the analysis, visualizations and conclusions, including changes in stance, community differences, returning accounts, vocabulary and comparisons with public opinion surveys.

## Project structure

- `notebooks/preprocessing/` - data cleaning and preparation.
- `notebooks/EDA/` - exploratory analysis, model selection and comment classification.
- `notebooks/supporting_analysis/` - supplementary analysis and data checks.
- `scripts/` - data extraction, labelling and model inference.
- `data/` - local datasets, excluded from Git.
