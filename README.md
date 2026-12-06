# Trump on Reddit

A project exploring how support for and opposition to Donald Trump changed on Reddit between his first and second presidential terms.

We compare January–June of 2017, 2018, 2025 and 2026 across six communities: r/politics, r/PoliticalDiscussion, r/democrats, r/Republican, r/Conservative and r/AskTrumpSupporters. Pew Research and YouGov approval data provide an external comparison.

Top-level comments are classified as **against**, **neutral** or **pro** using Claude labels and a trained text classifier.

## Research questions

- Did comments about Trump become more critical between his two terms?
- Did the same users change their views, or did different people join the discussion?
- Did support decline in the second year of each term?
- How closely did Reddit opinions follow public approval surveys?

## Data and methods

The cleaned Reddit dataset contains about 4.5 million comments and 497,000 posts. Reddit records come from Academic Torrents, while public approval data come from Pew Research Center and YouGov.

We classify top-level comments as **against**, **neutral** or **pro**. Claude labels on a random sample of 2,656 comments are used to estimate overall stance. A trained text classifier provides predictions for about 1.33 million top-level comments, allowing more detailed comparisons across communities, accounts and dates. We check label quality against 500 manually labelled comments.

The [research datasets are available on Google Drive](https://drive.google.com/drive/folders/1flMDxP5v-D4o0eQ_tOnQgoe6fwJBOiRp?usp=sharing). Keep the downloaded files in `data/`, with the same subfolder structure. 

## Main findings

Comments about Trump became more critical over time. In the Claude-labelled sample, the share of comments against Trump increased from 69.9% in 2017 to 82.1% in 2026.

Returning users became more critical, while users who appeared only in the second term were more critical still. However, the pattern was not the same everywhere: users with supporter flairs in r/AskTrumpSupporters remained broadly supportive.

Reddit was much more critical of Trump than the public approval surveys suggested. These results describe the selected Reddit communities and should not be treated as representative of the US population.

## Main notebooks

- [Final EDA](notebooks/EDA/top_comments_final_eda_v2.ipynb) — the main analysis, visualizations and conclusions. It covers stance changes, community differences, returning users, vocabulary and comparisons with surveys.
- [Claude sample analysis](notebooks/EDA/top_comments_eda.ipynb) — manual label checks, Claude label validation and overall stance estimates from a random sample.
- [Top-level comment labelling](notebooks/EDA/top_comments_labeling.ipynb) — training and evaluating the classifier used for detailed comparisons.
- The initial [EDA](notebooks/EDA/eda.ipynb) and [model selection](notebooks/EDA/model_selection.ipynb) notebooks document earlier stages of the research and are retained for methodological transparency.

## How to run

The project uses Python and JupyterLab. Python dependencies are listed in `requirements.txt`.

1. Download or clone this repository.
2. Download the datasets and place them in the project's `data/` folder, keeping the expected subfolder structure.
3. Open a terminal in the project folder and run the following commands on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\jupyter.exe lab
```

4. Open `notebooks/EDA/top_comments_final_eda_v2.ipynb`.
5. Select the Python kernel from the created environment and run the cells from top to bottom.

## Project structure

- `notebooks/preprocessing/` - cleaning and preparing Reddit, Pew and YouGov data.
- `notebooks/EDA/` - exploratory analysis, model selection, comment labelling and final results.
- `notebooks/supporting_analysis/` - additional exploration and data validation.
- `scripts/` - supporting scripts grouped by purpose:
  - `combine_*.py`, `extract_direct_trump_mentions.py` - data extraction and preparation.
  - `label_stance_part*.py`, `infer_stance.py` - initial stance classification.
  - `label_top_comments_llm.py`, `top_comments_train_labels.py` - top-level comment labelling.
  - `report_*.py` - statistical calculations and figure generation for the submitted research report.
- `data/` - local datasets and saved labels, excluded from Git.
- `requirements.txt` - Python dependencies.
