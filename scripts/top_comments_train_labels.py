"""Training labels for the top-level comment student (`notebooks/EDA/top_comments_labeling.ipynb`).

The representative sample of `top_comments_eda_2.ipynb` (2,656 comments labelled by Claude) is 92% r/politics and has
185 `pro` comments, too few to train the student on. This script draws an extra sample that oversamples the five
smaller subreddits, and serves it to Claude in batches of 100 with the same label table, rules and post format as
section 4.1 of `top_comments_eda_2.ipynb`.

    .venv\\Scripts\\python.exe scripts\\top_comments_train_labels.py draw      # writes train_sample.csv and train_input.csv (once)
    .venv\\Scripts\\python.exe scripts\\top_comments_train_labels.py next      # number of the first batch without labels
    .venv\\Scripts\\python.exe scripts\\top_comments_train_labels.py show 7    # prints batch 7: the rules, then 100 posts and comments
    .venv\\Scripts\\python.exe scripts\\top_comments_train_labels.py show 7 --out batch.txt   # the same, written to a UTF-8 file
    .venv\\Scripts\\python.exe scripts\\top_comments_train_labels.py merge     # checks every batch file and writes train_labels.csv

Claude writes the labels of batch N to `data/top_comments/train_label_batches/batch_NN.csv`, one line `key,label` per
comment (label: against, neutral, pro or skip). `merge` checks that each file holds exactly the keys of its batch.

Files in `data/top_comments/`:
    train_sample.csv   the drawn comments with their metadata (subreddit, window, post fields)
    train_input.csv    what Claude reads: key, id, post as shown, comment (shuffled)
    train_labels.csv   id, label: Claude's labels of the comments of train_input.csv
"""

import argparse
import contextlib
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
while not (ROOT / "data").exists() and ROOT != ROOT.parent:      # works from a git worktree inside the project as well
    ROOT = ROOT.parent
DATA = ROOT / "data"
CLEAN = DATA / "cleaned"
COMMENTS_PATH = CLEAN / "comments_clean.parquet"
SUBMISSIONS_PATH = CLEAN / "submissions_clean.parquet"
LABEL_DIR = DATA / "top_comments"
TEST_SAMPLE_PATH = LABEL_DIR / "label_sample.csv"        # the 500 hand-labelled comments: the test set, never trained on
REP_SAMPLE_PATH = LABEL_DIR / "claude_sample.csv"        # the representative sample, already labelled by Claude
SAMPLE_PATH = LABEL_DIR / "train_sample.csv"
INPUT_PATH = LABEL_DIR / "train_input.csv"
LABELS_PATH = LABEL_DIR / "train_labels.csv"
BATCH_DIR = LABEL_DIR / "train_label_batches"

SEED = 42
PERIODS = ["T1_Y1", "T1_Y2", "T2_Y1", "T2_Y2"]
PER_WINDOW = {"AskTrumpSupporters": 250, "Conservative": 250, "Republican": 250, "PoliticalDiscussion": 125, "democrats": 125}
OVERSAMPLE = 1.6                 # candidates per stratum before the text is checked, as a multiple of the quota
MIN_WORDS, MAX_WORDS = 5, 250    # the rules of section 2.1 of top_comments_eda_2.ipynb
MAX_POST_CHARS = 1500            # section 2.2 of top_comments_eda_2.ipynb
BATCH_SIZE = 100
LABELS = ["against", "neutral", "pro", "skip"]

# the label table and the rules for hard cases of section 2.2 of top_comments_eda_2.ipynb, as Claude read them in section 4.1
RULES = """\
What to label: the attitude of the comment's author toward Trump or his decisions, as far as the comment shows it.

| Label   | When |
|---------|------|
| against | The author criticises, mocks or opposes Trump, his decisions or his administration |
| neutral | No clear attitude: a question, a fact, or a comment about something else that only mentions Trump |
| pro     | The author supports, defends or praises Trump or his decisions |
| skip    | The comment cannot be judged (not readable, not in English) |

Rules for the hard cases:

- The post is context only. Use it to understand what the comment answers (for example, sarcasm aimed at the headline), but label the attitude of the comment's author, not of the post.
- Sarcasm and irony are labelled by what the author means, not by the words.
- An attack on Trump's opponents or on the media is `pro` only when the defence of Trump is clear. Otherwise it is `neutral`.
- A comment that criticises one decision and supports Trump in general (or the opposite) gets the label of its main point.
- A quote of Trump with no comment from the author is `neutral`."""


def post_as_shown(row):
    """The post as section 2.2 of top_comments_eda_2.ipynb shows it: title, link domain, body cut at MAX_POST_CHARS."""
    parts = [html.unescape(row["post_title"])]
    if not row["post_domain"].startswith("self."):
        parts.append(f"(link to {row['post_domain']})")
    if row["post_body"]:
        body = html.unescape(row["post_body"])
        parts.append(body[:MAX_POST_CHARS] + (" [...]" if len(body) > MAX_POST_CHARS else ""))
    return "\n".join(parts)


def draw():
    if SAMPLE_PATH.exists():
        raise SystemExit(f"{SAMPLE_PATH} exists; delete it (and every label made from it) to draw again")
    test = pd.read_csv(TEST_SAMPLE_PATH, dtype=str, keep_default_na=False)
    rep = pd.read_csv(REP_SAMPLE_PATH, dtype=str, keep_default_na=False)

    meta = pd.read_parquet(COMMENTS_PATH, columns=["id", "submission_id", "subreddit", "period", "is_top_level", "trump_only_in_quote"])
    pool = meta.loc[meta["is_top_level"] & ~meta["trump_only_in_quote"] & meta["subreddit"].isin(PER_WINDOW)
                    & ~meta["id"].isin(test["id"]) & ~meta["id"].isin(rep["id"])
                    & ~meta["submission_id"].isin(test["submission_id"]),     # no thread of the test set in training
                    ["id", "submission_id", "subreddit", "period"]]
    del meta
    candidates = pd.concat(
        part.sample(n=min(len(part), int(np.ceil(PER_WINDOW[s] * OVERSAMPLE))), random_state=SEED)
        for (s, p), part in pool.groupby(["subreddit", "period"]))

    comments = pq.read_table(COMMENTS_PATH, columns=["id", "body_clean"],
                             filters=[("id", "in", candidates["id"].tolist())]).to_pandas()
    posts = pq.read_table(SUBMISSIONS_PATH, columns=["id", "title", "selftext", "domain"],
                          filters=[("id", "in", candidates["submission_id"].unique().tolist())]).to_pandas()
    posts.columns = ["submission_id", "post_title", "post_body", "post_domain"]
    rows = candidates.merge(comments.rename(columns={"body_clean": "comment"}), on="id", how="left", validate="one_to_one")
    rows = rows.merge(posts, on="submission_id", how="left", validate="many_to_one")
    words = rows["comment"].fillna("").str.count(r"\S+")
    passes = (rows["post_title"].notna() & rows["comment"].fillna("").str.contains("trump", case=False)
              & words.between(MIN_WORDS, MAX_WORDS))

    eligible = rows.loc[passes].sample(frac=1, random_state=SEED)
    out = pd.concat(part.head(PER_WINDOW[s]) for (s, p), part in eligible.groupby(["subreddit", "period"]))
    short = {k: n for k, n in out.groupby(["subreddit", "period"]).size().items() if n < PER_WINDOW[k[0]]}
    assert not short, f"too few eligible comments in {short}; raise OVERSAMPLE"
    assert out["id"].is_unique
    out = out.fillna({"post_body": "", "post_domain": ""})
    out = out[["id", "submission_id", "subreddit", "period", "post_title", "post_domain", "post_body", "comment"]]
    out.to_csv(SAMPLE_PATH, index=False, lineterminator="\n")

    shown = out.sample(frac=1, random_state=SEED).reset_index(drop=True)      # Claude sees no subreddit and no window
    shown["key"] = np.arange(1, len(shown) + 1)
    shown["post"] = shown.apply(post_as_shown, axis=1)
    shown["comment"] = shown["comment"].map(html.unescape)
    shown[["key", "id", "post", "comment"]].to_csv(INPUT_PATH, index=False, lineterminator="\n")

    print(f"{len(out)} comments written to {SAMPLE_PATH.name} and {INPUT_PATH.name} "
          f"({int(np.ceil(len(out) / BATCH_SIZE))} batches of {BATCH_SIZE})")
    print(pd.crosstab(out["subreddit"], out["period"], margins=True).to_string())


def load_input():
    if not INPUT_PATH.exists():
        raise SystemExit(f"{INPUT_PATH} was not found; run `draw` first")
    return pd.read_csv(INPUT_PATH, dtype={"id": str}, keep_default_na=False)


def batch_path(n):
    return BATCH_DIR / f"batch_{n:02d}.csv"


def batch_rows(data, n):
    return data.iloc[(n - 1) * BATCH_SIZE: n * BATCH_SIZE]


def n_batches(data):
    return int(np.ceil(len(data) / BATCH_SIZE))


def read_batch(data, n):
    """Labels of batch n as {key: label}, after checking that the file has exactly the keys of the batch."""
    text = batch_path(n).read_text(encoding="utf-8")
    labels = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("key"):
            continue
        m = re.fullmatch(r"(\d+)\s*,\s*([a-z]+)", line)
        assert m, f"batch {n}: line {line!r} is not `key,label`"
        key, label = int(m.group(1)), m.group(2)
        assert label in LABELS, f"batch {n}: key {key} has the unknown label {label!r}"
        assert key not in labels, f"batch {n}: key {key} appears twice"
        labels[key] = label
    expected = set(batch_rows(data, n)["key"])
    assert set(labels) == expected, (f"batch {n}: missing keys {sorted(expected - set(labels))[:10]}, "
                                     f"keys of other batches {sorted(set(labels) - expected)[:10]}")
    return labels


def next_batch(data):
    return next((n for n in range(1, n_batches(data) + 1) if not batch_path(n).exists()), None)


def show(data, n):
    print(f"BATCH {n} of {n_batches(data)}. Write the labels to {batch_path(n)}, one line `key,label` per comment.\n")
    print(RULES)
    for key, post, comment in batch_rows(data, n)[["key", "post", "comment"]].itertuples(index=False):
        print(f"\n{'=' * 100}\n[{key}]\nPOST:\n{post}\n\nCOMMENT:\n{comment}")
    print(f"\n{'=' * 100}\nEnd of batch {n}: keys {batch_rows(data, n)['key'].min()} to {batch_rows(data, n)['key'].max()}.")


def merge(data):
    done = [n for n in range(1, n_batches(data) + 1) if batch_path(n).exists()]
    rows = []
    for n in done:
        rows += [(k, v) for k, v in read_batch(data, n).items()]
    labels = pd.DataFrame(rows, columns=["key", "label"]).merge(data[["key", "id"]], on="key", validate="one_to_one")
    labels[["id", "label"]].to_csv(LABELS_PATH, index=False, lineterminator="\n")
    print(f"{len(done)} of {n_batches(data)} batches checked; {len(labels)} labels written to {LABELS_PATH.name}")
    print(labels["label"].value_counts().reindex(LABELS, fill_value=0).to_string())


def main():
    parser = argparse.ArgumentParser(description="Draw and serve the training sample of top-level comments for Claude to label.")
    parser.add_argument("command", choices=["draw", "next", "show", "merge"])
    parser.add_argument("batch", nargs="?", type=int, help="batch number for `show`")
    parser.add_argument("--out", type=Path, help="`show` writes the batch to this text file instead of the console")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")                   # comments hold characters the Windows console code page lacks
    if args.command == "draw":
        draw()
        return
    data = load_input()
    BATCH_DIR.mkdir(exist_ok=True)
    if args.command == "next":
        n = next_batch(data)
        print("all batches are labelled" if n is None else n)
    elif args.command == "show":
        assert args.batch and 1 <= args.batch <= n_batches(data), f"batch must be 1 to {n_batches(data)}"
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
                show(data, args.batch)
            print(f"batch {args.batch} written to {args.out}")
        else:
            show(data, args.batch)
    else:
        merge(data)


if __name__ == "__main__":
    main()
