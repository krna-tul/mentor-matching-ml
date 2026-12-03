"""Paper figures (print size, 8 pt Times-like text)."""
from data_and_features import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
A = json.load(open(OUT / 'analysis.json')); R = pd.read_csv(OUT / 'classical.csv'); G = R[R['mode'] == 'grouped']
LEX, HYB, GREY, INK, MUTE = '#2a78d6', '#eb6834', '#b9b8b2', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'axes.edgecolor': MUTE, 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .6, 'ytick.major.width': .6})

# Fig. 1: workflow
fig, ax = plt.subplots(figsize=(6.9, 1.05)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 16)
steps = [('1. Data', '1,096 UniSkill pairs\n544 course groups'), ('2. Splits', '30 grouped splits +\n30 random controls'),
         ('3. Models', 'Lexical, hybrid and\nBERT models'), ('4. Comparison', 'Corrected t-tests,\nHolm correction'),
         ('5. Error tests', '880 pairs not used to\nform the hypotheses')]
for i, (h, s) in enumerate(steps):
    x = .5 + i * 20.3
    ax.add_patch(FancyBboxPatch((x, 1.2), 17, 13, boxstyle='round,pad=0.2,rounding_size=0.8', fc='#eef4fc' if i < 4 else '#fdf0ea', ec=MUTE, lw=.6))
    ax.text(x + 8.5, 11, h, ha='center', va='center', fontweight='bold'); ax.text(x + 8.5, 5.3, s, ha='center', va='center', linespacing=1.15, fontsize=7)
    if i < 4: ax.annotate('', xy=(x + 20, 7.7), xytext=(x + 17.5, 7.7), arrowprops=dict(arrowstyle='->', lw=.8, color=MUTE))
fig.savefig(OUT / 'fig1.png', dpi=400, bbox_inches='tight', pad_inches=.02); plt.close(fig)

# Fig. 2: (a) macro-F1 by split, (b) share of pairs accepted as a match
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw=dict(wspace=.22, width_ratios=[1.12, 1]))
order = [('TF-IDF\ncosine', 'TF-IDF cosine', GREY), ('MiniLM\ncosine', 'MiniLM cosine', GREY), ('LR', 'LR-lex', LEX), ('RF', 'RF-lex', LEX), ('GB', 'GB-lex', LEX),
         ('LR ', 'LR-hyb', HYB), ('RF ', 'RF-hyb', HYB), ('GB ', 'GB-hyb', HYB)]
for i, (lab, m, c) in enumerate(order):
    v = G[G.method == m].macro_f1.to_numpy()
    bp = a.boxplot([v], positions=[i], widths=.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1),
                   boxprops=dict(facecolor=c, edgecolor=MUTE, lw=.5), whiskerprops=dict(color=MUTE, lw=.6), capprops=dict(color=MUTE, lw=.6))
    a.scatter(np.random.default_rng(i).normal(i, .07, len(v)), v, s=3, color=INK, alpha=.45, lw=0, zorder=3)
    a.text(i, .872, f'{v.mean():.3f}', ha='center', va='bottom', fontsize=7)
a.set_xticks(range(len(order)), [o[0] for o in order], fontsize=6.5); a.set_ylim(.5, .87); a.set_ylabel('Macro-F1'); a.grid(axis='y', lw=.4, alpha=.4); a.set_axisbelow(True)
a.legend(handles=[Patch(fc=GREY, label='Single similarity'), Patch(fc=LEX, label='Lexical features'), Patch(fc=HYB, label='Hybrid features')],
         loc='upper center', bbox_to_anchor=(.5, 1.25), ncol=3, frameon=False, fontsize=7.5, handlelength=1, columnspacing=1.2)
a.set_xlabel('(a)')

c = pd.read_csv(OUT / 'confirm_oof.csv'); bars = []
for yy in (1, 0):
    for z in (True, False):
        q = c[(c.y == yy) & (c.zero_overlap == z)]; bars.append((len(q), q.lex.mean(), q.hyb.mean()))
x = np.array([0, 1, 2.3, 3.3]); w = .36
for k, (col, off) in enumerate([(LEX, -w / 2 - .015), (HYB, w / 2 + .015)]):
    v = [t[1 + k] * 100 for t in bars]; a2 = b.bar(x + off, v, w, color=col)
    for xx, vv in zip(x + off, v): b.text(xx, vv + 1.5, f'{vv:.0f}%', ha='center', va='bottom', fontsize=7)
b.set_xticks(x, [f'No shared\nwords\n(n = {bars[0][0]})', f'Shared\nwords\n(n = {bars[1][0]})', f'No shared\nwords\n(n = {bars[2][0]})', f'Shared\nwords\n(n = {bars[3][0]})'], fontsize=7.5)
b.set_ylim(0, 104); b.set_ylabel('Pairs accepted as a match (%)'); b.grid(axis='y', lw=.4, alpha=.4); b.set_axisbelow(True)
b.text(.5, 108, 'Relevant pairs\n(higher is better)', ha='center', va='bottom', fontsize=7.5); b.text(2.8, 108, 'Non-relevant pairs\n(lower is better)', ha='center', va='bottom', fontsize=7.5)
b.axvline(1.65, color=MUTE, lw=.5, ls=':'); b.set_xlabel('(b)')
fig.savefig(OUT / 'fig2.png', dpi=400, bbox_inches='tight', pad_inches=.02); plt.close(fig)
print(bars)
