# Trump on Reddit

A project exploring how support for and opposition to Donald Trump changed on Reddit between his first and second presidential terms.

We compare January–June of 2017, 2018, 2025 and 2026 across six communities: r/politics, r/PoliticalDiscussion, r/democrats, r/Republican, r/Conservative and r/AskTrumpSupporters. Pew Research and YouGov approval data provide an external comparison.

Top-level comments are classified as **against**, **neutral** or **pro** using Claude labels and a trained text classifier.

## Main notebook

[Final EDA](notebooks/EDA/top_comments_final_eda_v2.ipynb) contains the analysis, visualizations and conclusions, including changes in stance, community differences, returning accounts, vocabulary and comparisons with public opinion surveys.

[Claude sample analysis](notebooks/EDA/top_comments_eda.ipynb) checks the labels and estimates overall stance using a random sample of comments.

## Data

The [research datasets are available on Google Drive](https://drive.google.com/drive/folders/1flMDxP5v-D4o0eQ_tOnQgoe6fwJBOiRp?usp=sharing). Reddit data come from Academic Torrents; survey data come from Pew Research Center and YouGov.

Keep the downloaded files in `data/`, with the same subfolder structure. The analysis uses cleaned tables in `data/cleaned/`, saved sample labels in `data/top_comments/` and model predictions in `data/stance/student/top_comments_labels.parquet`. Data files are not included in Git because of their size.

## How to run

The project uses Python and JupyterLab. The final notebook was saved with Python 3.14.2. Dependencies are listed in `requirements.txt`.

From the project folder, create an environment and start JupyterLab (Windows):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\jupyter.exe lab
```

Open the final EDA notebook, select the environment's Python kernel and run the cells from top to bottom. Use the saved data and labels to reproduce the analysis without retraining the model.

To prepare the survey data from raw files, also install `pyreadstat` and `openpyxl`.

## Project structure

- `notebooks/preprocessing/` - data cleaning and preparation.
- `notebooks/EDA/` - exploratory analysis, model selection and comment classification.
- `notebooks/supporting_analysis/` - supplementary analysis and data checks.
- `scripts/` - data extraction, labelling and model inference.
- `data/` - local datasets, excluded from Git.
