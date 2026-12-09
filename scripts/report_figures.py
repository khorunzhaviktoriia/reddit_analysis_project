"""New report figures in the style of the notebook story figures.
All numbers come from outputs of top_comments_final_eda_v2.ipynb, from the
thread-bootstrap re-run on data/stance/student/top_comments_labels.parquet
(report_bootstrap.py) or from report_model_vs_claude.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.colors as mcolors

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "notebooks" / "EDA" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

AGAINST, NEUTRAL, PRO = "#2878B5", "#B9BEC6", "#D64550"
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
T1C, T2C = "#B5B5B5", "#31465A"           # first term grey, second term slate
SEQ = mcolors.LinearSegmentedColormap.from_list("m", ["#F7F7F7", "#31465A"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlecolor": INK_2,
    "axes.labelsize": 10.5, "axes.labelcolor": INK_2, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "xtick.labelsize": 10, "ytick.labelsize": 10.5,
    "legend.frameon": False, "legend.fontsize": 10,
})


def frame(fig, title, subtitle, note, title_y=.94):
    fig.text(.06, title_y, title, fontsize=17, fontweight="bold", color=INK)
    fig.text(.06, title_y - .055, subtitle, fontsize=11, color=INK_2)
    fig.text(.06, .035, note, fontsize=9, color=INK_2, linespacing=1.5)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean(ax, keep_bottom=True):
    ax.spines["left"].set_visible(False)
    if not keep_bottom:
        ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- participation
years = ["2017", "2018", "2025", "2026"]
comments = np.array([1_723_090, 1_366_732, 854_162, 570_796])
authors = np.array([166_876, 144_335, 180_079, 120_876])
cpa = [10.2, 9.4, 4.7, 4.7]
colors = [T1C, T1C, T2C, T2C]
fig, axes = plt.subplots(1, 3, figsize=(12, 5.4))
fig.subplots_adjust(left=.06, right=.98, top=.66, bottom=.20, wspace=.32)
panels = [(comments / 1e6, "Comments (millions)", lambda v: f"{v:.2f}M"),
          (authors / 1e3, "Unique comment authors (thousands)", lambda v: f"{v:.0f}K"),
          (np.array(cpa), "Comments per author", lambda v: f"{v:.1f}")]
for ax, (vals, title, fmt) in zip(axes, panels):
    bars = ax.bar(years, vals, color=colors, width=.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + vals.max() * .02, fmt(v), ha="center", va="bottom",
                fontsize=10.5, color=INK_2, fontweight="bold" if b.get_facecolor()[:3] == mcolors.to_rgb(T2C) else "normal")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylim(0, vals.max() * 1.18)
    ax.set_yticks([])
    ax.grid(False)
    clean(ax)
fig.legend(handles=[Patch(color=T1C, label="First term (2017–2018)"), Patch(color=T2C, label="Second term (2025–2026)")],
           loc="upper left", bbox_to_anchor=(.055, .815), ncols=2)
frame(fig, "Comments halved, authors did not: each account now writes half as much",
      "Records that mention Trump in six subreddits, January–June of each year.",
      "Source: 4,514,780 cleaned comments; authors exclude deleted accounts. Archive timing differs between terms (first term saved\n"
      "3–5 weeks after posting, second term within 1.5 days), so part of the change may reflect collection, not behaviour.")
save(fig, "fig_participation")

# ---------------------------------------------------------------- community change 2017 -> 2026
subs = ["r/politics", "r/PoliticalDiscussion", "r/democrats", "r/Republican", "r/Conservative", "r/AskTrumpSupporters"]
ag = {  # 2017 share, 2026 share, change, low, high, n2017, n2026
    "r/politics": (63.1, 75.9, 12.8, 12.4, 13.3, 381566, 220354),
    "r/AskTrumpSupporters": (16.8, 17.6, 0.8, -1.7, 3.2, 5646, 1365),
    "r/Conservative": (25.5, 31.2, 5.7, 3.8, 7.7, 6082, 5555),
    "r/PoliticalDiscussion": (33.5, 58.5, 25.0, 21.7, 28.4, 5651, 3897),
    "r/democrats": (53.7, 76.2, 22.5, 18.9, 25.8, 1169, 6553),
    "r/Republican": (30.9, 52.0, 21.2, 15.4, 27.3, 1416, 346),
}
pr = {
    "r/politics": (15.4, 9.2, -6.2, -6.5, -5.9),
    "r/AskTrumpSupporters": (47.4, 48.1, 0.6, -2.8, 4.1),
    "r/Conservative": (43.1, 45.2, 2.2, 0.1, 4.3),
    "r/PoliticalDiscussion": (14.6, 12.8, -1.8, -3.5, -0.0),
    "r/democrats": (14.4, 8.0, -6.4, -9.0, -3.7),
    "r/Republican": (29.9, 22.8, -7.1, -12.1, -1.8),
}
fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
fig.subplots_adjust(left=.22, right=.96, top=.70, bottom=.22, wspace=.10)
y = np.arange(len(subs))
ax = axes[0]
for i, s in enumerate(subs):
    a17, a26, *_ = ag[s]
    ax.plot([a17, a26], [i, i], color=GRID, linewidth=5, solid_capstyle="round", zorder=1)
    ax.scatter(a17, i, s=70, color=T1C, zorder=3)
    ax.scatter(a26, i, s=85, color=AGAINST, zorder=4)
    ax.text(a17 - 2, i, f"{a17:.1f}%", ha="right", va="center", fontsize=9.5, color=INK_2)
    ax.text(a26 + 2, i, f"{a26:.1f}%", ha="left", va="center", fontsize=9.5, color=AGAINST, fontweight="bold")
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Against share of labelled top-level comments", labelpad=10)
ax.set_title("Against share, 2017 → 2026", color=AGAINST, fontweight="bold", pad=12)
ax.grid(axis="y", visible=False); clean(ax)
ax.set_yticks(y, [f"{s}\n2017 n={ag[s][5]:,} | 2026 n={ag[s][6]:,}" for s in subs], fontsize=9.5)
ax.invert_yaxis()
ax = axes[1]
for i, s in enumerate(subs):
    _, _, c, lo, hi, *_ = ag[s]
    ax.hlines(i - .14, lo, hi, color=AGAINST, linewidth=2.2)
    ax.scatter(c, i - .14, s=55, color=AGAINST, zorder=3)
    ax.text(hi + 1, i - .14, f"{c:+.1f}", va="center", fontsize=9.5, color=AGAINST, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    _, _, c, lo, hi = pr[s]
    ax.hlines(i + .18, lo, hi, color=PRO, linewidth=2.2)
    ax.scatter(c, i + .18, s=45, color=PRO, zorder=3)
    ax.text(hi + 1, i + .18, f"{c:+.1f}", va="center", fontsize=9.5, color=PRO, bbox=dict(facecolor="white", edgecolor="none", pad=.5), zorder=5)
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_xlim(-15, 33)
ax.set_xlabel("2026 minus 2017 (pp), 95% thread-bootstrap interval", labelpad=10)
ax.set_title("Change in against and pro", color=INK_2, fontweight="bold", pad=12)
ax.grid(axis="y", visible=False); clean(ax)
fig.legend(handles=[Line2D([], [], color=T1C, marker="o", linestyle="", markersize=8, label="2017"),
                    Line2D([], [], color=AGAINST, marker="o", linestyle="", markersize=8, label="2026 / change in against"),
                    Line2D([], [], color=PRO, marker="o", linestyle="", markersize=8, label="Change in pro")],
           loc="upper left", bbox_to_anchor=(.055, .835), ncols=3)
frame(fig, "Criticism jumped in four communities; the two pro-Trump ones moved far less",
      "Against share of model-labelled top-level comments in January–June 2017 and 2026, by subreddit.",
      "Retrained model labels on all 1,326,014 labelled top-level comments. Intervals: 95%, 1,000 resamples of whole threads within each window.\n"
      "r/Republican rests on only 346 labelled comments in 2026. Neutral remains in the denominator.")
save(fig, "fig_community_change")

# ---------------------------------------------------------------- vocabulary
w1 = [("obama", 4.5), ("russia", 3.7), ("hillary", 3.6), ("clinton", 3.1), ("investigation", 2.9),
      ("supporters", 2.6), ("russian", 2.5), ("campaign", 2.4), ("comey", 2.3), ("mueller", 2.1)]
w2 = [("biden", 5.7), ("maga", 3.7), ("musk", 2.9), ("iran", 2.3), ("war", 2.2),
      ("term", 2.0), ("elon", 2.0), ("power", 1.9), ("vance", 1.9), ("epstein", 1.8)]
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
fig.subplots_adjust(left=.13, right=.97, top=.75, bottom=.22, wspace=.35)
for ax, words, color, title in [(axes[0], w1, T1C, "More frequent in the first term"),
                                (axes[1], w2, T2C, "More frequent in the second term")]:
    labels = [w for w, _ in words][::-1]
    vals = [v for _, v in words][::-1]
    ax.barh(labels, vals, color=color, height=.66)
    for i, v in enumerate(vals):
        ax.text(v + .08, i, f"+{v:.1f}", va="center", fontsize=10, color=INK_2)
    ax.set_xlim(0, 6.6)
    ax.set_xlabel("Extra share of comments containing the word (pp)", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.grid(axis="y", visible=False); clean(ax)
frame(fig, "From Russia and Clinton to Biden, Musk and Iran",
      "Words whose share of comments changed most between the terms (all comments, stop words removed).",
      "Source: 3,089,822 first-term and 1,424,958 second-term comments; a word counts once per comment; minimum 100 comments.\n"
      "Corpus-level shares: r/politics and frequent contributors weigh most.", title_y=.94)
save(fig, "fig_vocabulary")

# ---------------------------------------------------------------- cohorts (r/politics)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
fig.subplots_adjust(left=.25, right=.96, top=.64, bottom=.22, wspace=.12)
rows = ["Seen only in\nthe first term", "Returning accounts\n(n = 1,214)", "Seen only in\nthe second term"]
data = {"against": (62.3, (68.5, 72.5), 75.1), "pro": (16.4, (10.9, 10.7), 10.0)}
for ax, k, color, lim in [(axes[0], "against", AGAINST, (55, 80)), (axes[1], "pro", PRO, (5, 20))]:
    first, (r1, r2), second = data[k]
    ax.scatter(first, 0, s=110, color=T1C, zorder=3)
    ax.text(first, -.28, f"{first:.1f}%", ha="center", fontsize=10.5, color=INK_2)
    ax.annotate("", xy=(r2, 1), xytext=(r1, 1), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, shrinkA=6, shrinkB=6))
    ax.scatter(r1, 1, s=110, color=T1C, zorder=3)
    ax.scatter(r2, 1, s=120, color=color, zorder=3)
    ax.text(r1, 1.3, f"{r1:.1f}%", ha="center", fontsize=10.5, color=INK_2)
    ax.text(r2, .82, f"{r2:.1f}%", ha="center", fontsize=10.5, color=color, fontweight="bold")
    ax.scatter(second, 2, s=120, color=color, zorder=3)
    ax.text(second, 1.72, f"{second:.1f}%", ha="center", fontsize=10.5, color=color, fontweight="bold")
    ax.set_xlim(*lim)
    ax.set_title("Against share" if k == "against" else "Pro share", color=color, fontweight="bold", pad=12)
    ax.set_xlabel("Mean account-level share (%), equal weight per account", labelpad=8)
    ax.grid(axis="y", visible=False); clean(ax)
axes[0].set_yticks(range(3), rows)
axes[0].set_ylim(2.5, -.6)
fig.legend(handles=[Line2D([], [], color=T1C, marker="o", linestyle="", markersize=9, label="First term"),
                    Line2D([], [], color=AGAINST, marker="o", linestyle="", markersize=9, label="Second term: against"),
                    Line2D([], [], color=PRO, marker="o", linestyle="", markersize=9, label="Second term: pro")],
           loc="upper left", bbox_to_anchor=(.055, .815), ncols=3)
frame(fig, "Returning accounts grew more critical, but newcomers were more critical still",
      "r/politics accounts with at least five labelled top-level comments in the term(s) shown.",
      "Returning accounts: +4.0 pp against (95% interval +2.8 to +5.2) and -0.2 pp pro (-0.9 to +0.6). Other subreddits have fewer than\n"
      "30 returning accounts and are omitted. An account is not necessarily one person; stance is predicted from text.")
save(fig, "fig_cohorts")

# ---------------------------------------------------------------- AskTrumpSupporters supporters
shares = {"2017": (15.9, 35.6, 48.5, 4770), "2018": (18.0, 41.3, 40.7, 2235),
          "2025": (16.6, 33.8, 49.5, 1611), "2026": (17.6, 34.3, 48.1, 1361)}
fig, ax = plt.subplots(figsize=(12, 5.2))
fig.subplots_adjust(left=.13, right=.97, top=.70, bottom=.22)
for i, (yr, (a, n, p, cnt)) in enumerate(shares.items()):
    left = 0
    for v, c, lab in [(a, AGAINST, "against"), (n, NEUTRAL, "neutral"), (p, PRO, "pro")]:
        ax.barh(i, v, left=left, color=c, height=.6, edgecolor="white")
        ax.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=11.5,
                color=INK_2 if lab == "neutral" else "white", fontweight="bold" if lab == "pro" else "normal")
        left += v
ax.set_yticks(range(4), [f"{y}\nn={v[3]:,}" for y, v in shares.items()])
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of labelled top-level comments with supporter flair", labelpad=8)
ax.grid(False); clean(ax, keep_bottom=False)
fig.legend(handles=[Patch(color=AGAINST, label="Against"), Patch(color=NEUTRAL, label="Neutral"), Patch(color=PRO, label="Pro")],
           loc="upper left", bbox_to_anchor=(.055, .815), ncols=3)
frame(fig, "Declared supporters were as supportive in 2026 as in 2017",
      "r/AskTrumpSupporters: predicted stance of top-level comments written under supporter flair.",
      "Only supporters may answer questions directly there, so other flairs write almost no top-level comments (2 in 2026).\n"
      "Pro dips only in 2018. A neutral or critical text is not proof that the author stopped supporting Trump.")
save(fig, "fig_supporters")

# ---------------------------------------------------------------- robustness
CL, MO, MA = AGAINST, "#8C8C8C", T2C
groups = [
    ("2017 vs 2026 window", [
        ("Claude, representative sample", 12.2, 6.3, 18.4, CL),
        ("Claude, fixed 2017 community mix", 11.9, 6.1, 17.4, CL),
        ("Claude, r/politics only", 12.2, 6.3, 18.0, CL),
        ("Claude, equal weight per community", 13.3, 3.2, 22.9, CL),
        ("Model, same 2,656 sampled comments", 12.3, 6.3, 18.8, MO),
        ("Model, all 1.33M labelled comments", 12.9, 12.5, 13.4, MO),
        ("Model, only predictions with confidence ≥ 0.9", 7.2, None, None, MO),
    ]),
    ("First vs second term", [
        ("Claude, representative sample", 6.7, 2.4, 11.2, CL),
        ("Model, all 1.33M labelled comments", 8.2, 7.9, 8.6, MO),
        ("Model, same r/politics accounts (n = 1,214)", 4.0, 2.8, 5.2, MO),
        ("500 hand-labelled comments: manual labels", 13.6, 1.8, 24.9, MA),
        ("Same 500 comments: Claude labels", 16.0, 5.6, 26.8, CL),
    ]),
]
fig, ax = plt.subplots(figsize=(12, 8.2))
fig.subplots_adjust(left=.37, right=.95, top=.76, bottom=.14)
yt, yl, yy = [], [], 0
for gname, items in groups:
    ax.text(-0.52, yy - .75, gname, fontsize=11, fontweight="bold", color=INK_2, ha="left", transform=ax.get_yaxis_transform(), clip_on=False)
    for label, v, lo, hi, c in items:
        if lo is not None:
            ax.hlines(yy, lo, hi, color=c, linewidth=5, alpha=.35)
        ax.scatter(v, yy, s=75, color=c, zorder=3)
        ax.text((hi if hi is not None else v) + .5, yy, f"+{v:.1f}" + (f"  [{lo:+.1f}, {hi:+.1f}]" if lo is not None else ""),
                va="center", fontsize=9.5, color=c if c != MO else INK_2, fontweight="bold")
        yt.append(yy); yl.append(label); yy += 1
    yy += .9
ax.set_yticks(yt, yl, fontsize=10.5)
ax.invert_yaxis()
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_xlim(-1, 33)
ax.set_xlabel("Change in against share (pp)", labelpad=8)
ax.grid(axis="y", visible=False); clean(ax)
fig.legend(handles=[Line2D([], [], color=CL, marker="o", linestyle="", markersize=9, label="Claude labels (99% interval)"),
                    Line2D([], [], color=MO, marker="o", linestyle="", markersize=9, label="Model labels (95% / 99% interval)"),
                    Line2D([], [], color=MA, marker="o", linestyle="", markersize=9, label="Manual labels (99% interval)")],
           loc="upper left", bbox_to_anchor=(.055, .875), ncols=3)
frame(fig, "Every label source and weighting shows the same rise in criticism",
      "Change in the against share under different labellers, weightings, filters and account selections.",
      "Claude rows and the model on the same 2,656 comments: 99% bootstrap intervals over sampled comments. Model on all comments: 95% intervals\n"
      "from 1,000 thread resamples; same accounts: account resamples. Rows without brackets are re-weightings or subsets of the same data.",
      title_y=.95)
save(fig, "fig_robustness")

# ---------------------------------------------------------------- Claude composition
cw = {"2017": (69.9, 21.1, 9.0), "2018": (75.3, 17.0, 7.7), "2025": (77.0, 15.8, 7.2), "2026": (82.1, 14.0, 3.9)}
ci_a = {"2017": (65.4, 74.5), "2018": (71.1, 79.2), "2025": (72.4, 81.3), "2026": (78.5, 85.8)}
fig, ax = plt.subplots(figsize=(12, 5.8))
fig.subplots_adjust(left=.09, right=.97, top=.66, bottom=.20)
for i, (yr, vals) in enumerate(cw.items()):
    left = 0
    for v, c, lab in zip(vals, [AGAINST, NEUTRAL, PRO], ["against", "neutral", "pro"]):
        ax.barh(i, v, left=left, color=c, height=.58, edgecolor="white")
        ax.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=12 if v >= 6 else 9.5,
                color=INK_2 if lab == "neutral" else "white", fontweight="bold" if lab == "against" else "normal")
        left += v
    lo, hi = ci_a[yr]
    ax.plot([lo, hi], [i - .38, i - .38], color=INK_2, linewidth=1.2)
    ax.plot([lo, lo], [i - .42, i - .34], color=INK_2, linewidth=1.2); ax.plot([hi, hi], [i - .42, i - .34], color=INK_2, linewidth=1.2)
ax.set_yticks(range(4), [f"{y}\nn=664" for y in cw], fontsize=11)
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of Claude-labelled top-level comments | January–June of each year", labelpad=10)
ax.grid(False); clean(ax, keep_bottom=False)
fig.text(.09, .945, "Seven in ten comments opposed Trump in 2017; more than eight in ten in 2026", fontsize=17, fontweight="bold", color=INK)
fig.text(.09, .895, "Claude's labels on a random sample of top-level comments. The black bracket is the 99% interval of the against share.", fontsize=11, color=INK_2)
for x, (lab, txt, col) in zip([.09, .39, .69], [("Against", "+12.2 pp  [+6.3, +18.4]", AGAINST), ("Neutral", "-7.1 pp  [-12.3, -1.7]", INK_2), ("Pro", "-5.1 pp  [-8.6, -1.7]", PRO)]):
    fig.text(x, .79, f"{lab}  {txt.split('  ')[0]}", fontsize=16, color=col, fontweight="bold")
    fig.text(x, .745, "99% interval " + txt.split('  ')[1], fontsize=9.5, color=INK_2)
fig.text(.09, .055, "Source: 2,656 top-level comments drawn at random, 664 per window, from 1,278,916 comments that name Trump (5–250 words), labelled by Claude.\n"
         "About 92% come from r/politics, as in the population. Intervals: 99% bootstrap over sampled comments.", fontsize=9, color=INK_2, linespacing=1.5)
save(fig, "fig_claude_composition")

# ---------------------------------------------------------------- labellers compared
yrs = ["2017", "2018", "2025", "2026"]
lab = {
    "against": {"Claude, sample (99% interval)": [69.9, 75.3, 77.0, 82.1],
                "Retrained model, same sampled comments": [67.0, 69.4, 73.2, 79.4],
                "Retrained model, all labelled comments": [61.3, 66.1, 70.0, 74.2],
                "Original classifier, all comments of the frame": [38.1, 40.9, 46.8, 50.8]},
    "pro": {"Claude, sample (99% interval)": [9.0, 7.7, 7.2, 3.9],
            "Retrained model, same sampled comments": [13.7, 11.3, 9.0, 7.2],
            "Retrained model, all labelled comments": [16.3, 13.5, 13.0, 10.3],
            "Original classifier, all comments of the frame": [21.8, 20.6, 22.1, 19.1]},
}
ci = {"against": [(65.4, 74.5), (71.1, 79.2), (72.4, 81.3), (78.5, 85.8)], "pro": [(6.2, 12.0), (5.1, 10.2), (4.7, 9.9), (2.1, 6.0)]}
style = {"Claude, sample (99% interval)": dict(lw=3, ls="-", marker="o", ms=8),
         "Retrained model, same sampled comments": dict(lw=1.8, ls="--", marker="s", ms=6),
         "Retrained model, all labelled comments": dict(lw=1.8, ls="-", marker="s", ms=6),
         "Original classifier, all comments of the frame": dict(lw=1.4, ls=":", marker="^", ms=6)}
shade = {"Claude, sample (99% interval)": 1.0, "Retrained model, same sampled comments": .65,
         "Retrained model, all labelled comments": .65, "Original classifier, all comments of the frame": .4}
fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
fig.subplots_adjust(left=.07, right=.97, top=.66, bottom=.20, wspace=.18)
x = np.arange(4)
for ax, k, base, ylim in [(axes[0], "against", AGAINST, (30, 90)), (axes[1], "pro", PRO, (0, 25))]:
    lo, hi = zip(*ci[k])
    ax.fill_between(x, lo, hi, color=base, alpha=.13, linewidth=0)
    for name, vals in lab[k].items():
        col = mcolors.to_hex(np.array(mcolors.to_rgb(base)) * shade[name] + np.array([1, 1, 1]) * (1 - shade[name])) if name.startswith("Claude") is False else base
        if name.startswith("Original"):
            col = "#9A9A9A"
        ax.plot(x, vals, color=col, **style[name], label=name)
        ax.text(3.12, vals[-1], f"{vals[-1]:.1f}%", va="center", fontsize=9.5, color=col, fontweight="bold" if name.startswith("Claude") else "normal")
    ax.set_xticks(x, yrs); ax.set_xlim(-.2, 3.55); ax.set_ylim(*ylim)
    ax.set_ylabel("Share of labelled comments (%)")
    ax.set_title("Against share" if k == "against" else "Pro share", color=base, fontweight="bold", pad=10)
    ax.grid(axis="x", visible=False)
h, l = axes[0].get_legend_handles_labels()
fig.legend([Line2D([], [], color=INK_2, **style[n]) for n in l], l, loc="upper left", bbox_to_anchor=(.055, .83), ncols=2)
frame(fig, "The labellers disagree on the level of opposition but agree on its rise",
      "Against and pro shares by window from Claude and from two classifiers. Shaded band: 99% interval of Claude's share.",
      "Same sampled comments: 2,656 top-level comments (paired comparison). All labelled comments: 1,326,014 top-level comments.\n"
      "Original classifier: the first DistilRoBERTa model, on the 1,278,916 comments of the sampling frame (top_comments_eda.ipynb, 7.3).")
save(fig, "fig_labellers")

# ---------------------------------------------------------------- polls levels
TEAL, PEWC = "#267C78", "#555555"
claude_a = [69.9, 75.3, 77.0, 82.1]; claude_p = [9.0, 7.7, 7.2, 3.9]
pew_d = [54.9, 54.5, 55.1, 62.5]; yg_d = [50.8, 53.0, 50.8, 56.7]
pew_a = [38.9, 38.7, 43.4, 35.5]; yg_a = [43.5, 42.9, 46.1, 40.9]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
fig.subplots_adjust(left=.07, right=.97, top=.66, bottom=.20, wspace=.10)
for ax, (rv, rci, pw, yg, col, title) in zip(axes, [
        (claude_a, ci["against"], pew_d, yg_d, AGAINST, "Opposition: Reddit against vs disapproval"),
        (claude_p, ci["pro"], pew_a, yg_a, PRO, "Support: Reddit pro vs approval")]):
    lo, hi = zip(*rci)
    ax.vlines(x - .15, lo, hi, color=col, linewidth=2.2)
    ax.scatter(x - .15, rv, s=80, color=col, zorder=3, label="Reddit, Claude labels")
    ax.scatter(x + .05, yg, s=55, color=TEAL, zorder=3, label="YouGov (registered voters)")
    ax.scatter(x + .2, pw, s=55, color="white", edgecolors=PEWC, linewidths=1.5, marker="D", zorder=3, label="Pew (US adults)")
    for xi, v in zip(x, rv):
        ax.text(xi - .3, v, f"{v:.0f}%", ha="right", va="center", fontsize=9.5, color=col, fontweight="bold")
    ax.set_xticks(x, yrs); ax.set_xlim(-.6, 3.5); ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(title, color=col, fontweight="bold", pad=10)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share within each source (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.055, .83), ncols=3)
frame(fig, "Reddit is far more critical of Trump than any survey of the public",
      "Window means, January–June. Reddit: share of comments; surveys: share of respondents approving or disapproving.",
      "Reddit: 664 Claude-labelled top-level comments per window, 99% intervals. YouGov: mean of 21–26 published estimates per window.\n"
      "Pew: mean of 2–4 waves per window (2026 from published toplines). Different measures of different populations: compare directions, not levels.")
save(fig, "fig_polls_levels")

# ---------------------------------------------------------------- confusion matrices
cm = {"First term (2017–2018), 250 comments": (np.array([[70, 25, 4], [21, 67, 12], [19, 15, 66]]), [91, 91, 68]),
      "Second term (2025–2026), 250 comments": (np.array([[72, 20, 8], [26, 49, 25], [17, 20, 63]]), [125, 65, 60])}
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
fig.subplots_adjust(left=.14, right=.97, top=.72, bottom=.20, wspace=.45)
names = ["Against", "Neutral", "Pro"]
for ax, (title, (m, ns)) in zip(axes, cm.items()):
    ax.imshow(m, cmap=SEQ, vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v}%", ha="center", va="center", fontsize=12.5,
                color="white" if v > 45 else INK_2, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), names); ax.set_yticks(range(3), [f"{n}\n({k} comments)" for n, k in zip(names, ns)])
    ax.set_xlabel("Model label", labelpad=8); ax.set_ylabel("Manual label")
    ax.set_title(title, fontweight="bold", pad=10, fontsize=11.5)
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
frame(fig, "The model finds most critical comments, but mistakes neutral for pro",
      "Share of each manual label assigned to each model label (rows sum to 100%).",
      "Benchmark: 500 top-level comments labelled by two annotators and reviewed, about 83 per subreddit (small communities over-represented).\n"
      "Accuracy 0.68 vs 0.64, macro-F1 0.68 vs 0.61 (difference -0.07, 95% interval -0.16 to +0.02). None of these threads was used in training.")
save(fig, "fig_confusion")
print("done")
