"""Paper figures for the two-part study: Fig. 1 (overview with field mapping) and the per-mentee ranks on AITU data.

Uses only aggregate/per-mentee results (no AITU texts). Style follows v2_pipeline/step7_figures.py.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / 'results'
INK, MUTE, GREY = '#0b0b0b', '#52514e', '#b9b8b2'
BLUE, ORANGE, GREEN = '#eef4fc', '#fdf0ea', '#eef7ee'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'axes.edgecolor': MUTE, 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False})

def box(ax, x, y, w, h, head, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=0.8', fc=fc, ec=MUTE, lw=.6))
    ax.text(x + w / 2, y + h * .74, head, ha='center', va='center', fontweight='bold')
    ax.text(x + w / 2, y + h * .33, body, ha='center', va='center', linespacing=1.15, fontsize=7)

def arrow(ax, x0, x1, y):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='->', lw=.8, color=MUTE))

# ---------- Fig. 1: two-part overview ----------
fig, ax = plt.subplots(figsize=(6.9, 2.05)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
ax.text(0, 38.6, 'Part 1. Method comparison on UniSkill', fontweight='bold', fontsize=8, va='center')
top = [('1. Data', '1,096 UniSkill pairs,\n544 course groups'), ('2. Splits', '30 grouped splits +\n30 random controls'),
       ('3. Models', 'Lexical, hybrid and\nBERT models'), ('4. Comparison', 'Corrected t-tests,\nHolm correction'),
       ('5. Error tests', '880 pairs not used to\nform the hypotheses')]
for i, (h, s) in enumerate(top):
    x = .5 + i * 20.3; box(ax, x, 24.5, 17, 11.5, h, s, BLUE if i < 4 else ORANGE)
    if i < 4: arrow(ax, x + 17.5, x + 20, 30.2)
ax.text(0, 20.4, 'Part 2. Zero-shot check on AITU data (department assignments hidden until all scores were saved)', fontweight='bold', fontsize=8, va='center')
bot = [('6. Final models', 'LR and BERT trained\non UniSkill, frozen'), ('7. AITU data', '45 mentors,\n11 mentees'),
       ('8. Hard filters', 'School, capacity,\nmeeting format'), ('9. Ranking', '6–7 candidates per\nmentee, 6 methods'),
       ('10. Evaluation', 'P@1, HR@3, MRR\nvs. department')]
for i, (h, s) in enumerate(bot):
    x = .5 + i * 20.3; box(ax, x, 6.5, 17, 11.5, h, s, GREEN)
    if i < 4: arrow(ax, x + 17.5, x + 20, 12.2)
ax.text(0, 2.2, 'Field mapping (UniSkill → AITU):  competency label → topics selected by the mentee;  competency description → help request;  '
        'course title → expertise topics of the mentor;  course sentence → mentoring approach.', fontsize=7, va='center', color=INK)
fig.savefig(OUT / 'fig1_overview.png', dpi=400, bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---------- Fig. 3: rank of the department's mentor for each mentee ----------
R = pd.read_csv(OUT / 'aitu_per_mentee_all_filters.csv')
show = [('Topic overlap', 'Topic overlap', GREY, 'o'), ('MiniLM cosine', 'MiniLM', '#7a7a7a', 's'),
        ('Hybrid LR', 'Hybrid LR', '#2a78d6', 'D'), ('BERT', 'BERT', '#eb6834', '^')]
mentees = sorted(R.mentee_id.unique()); xs = np.arange(len(mentees))
fig, ax = plt.subplots(figsize=(3.35, 1.6))
ncand = R.drop_duplicates('mentee_id').set_index('mentee_id').n_candidates.reindex(mentees).to_numpy()
ax.scatter(xs, ncand + .35, marker='_', s=40, color=MUTE, lw=.8, zorder=2)
ax.axhspan(.5, 3.5, color='#eef4fc', zorder=0, lw=0)
for k, (meth, lab, col, mk) in enumerate(show):
    v = R[R.method == meth].set_index('mentee_id')['rank'].reindex(mentees).to_numpy()
    ax.scatter(xs + (k - 1.5) * .17, v, s=11, marker=mk, color=col, edgecolor=INK if col == GREY else col, lw=.4, label=lab, zorder=3)
ax.set_ylim(7.6, .4); ax.set_yticks(range(1, 8)); ax.set_ylabel('Rank of assigned mentor')
ax.set_xticks(xs, [m.split('_')[1] for m in mentees], fontsize=7); ax.set_xlabel('Mentee', labelpad=1)
ax.text(-.75, 3.35, 'top 3', fontsize=6.5, color=MUTE, ha='left', va='bottom')
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.2), ncol=4, frameon=False, fontsize=6.8, handletextpad=.2, columnspacing=.8)
fig.savefig(OUT / 'fig3_aitu_ranks.png', dpi=400, bbox_inches='tight', pad_inches=.02); plt.close(fig)
print('saved', OUT / 'fig1_overview.png', OUT / 'fig3_aitu_ranks.png')
