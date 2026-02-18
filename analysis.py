"""
ConceptARC Reasoning Evaluation Analysis
For ICLR 2026 Workshop on Logical Reasoning of LLMs
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

Path('iclr2026/figures').mkdir(parents=True, exist_ok=True)

# Minimal style
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
})

# Simple palette
BLACK = '#000000'
GRAY = '#808080'
LIGHT_GRAY = '#D0D0D0'


def load_data():
    solver_data = []
    for f in Path('results/solves').glob('*.json'):
        with open(f) as fp:
            data = json.load(fp)
            solver_data.append({
                'task_id': data['task_id'],
                'pass_num': data['pass_num'],
                'concept': data['concept'],
                'all_correct': data['all_correct'],
                'reasoning_trace': data['reasoning_trace'],
            })

    scores_data = []
    for f in Path('results/scores').glob('*.json'):
        with open(f) as fp:
            data = json.load(fp)
            scores_data.append({
                'task_id': data['task_id'],
                'pass_num': data['pass_num'],
                'score': data['score'],
            })

    df = pd.DataFrame(solver_data).merge(pd.DataFrame(scores_data), on=['task_id', 'pass_num'])
    df['trace_length_k'] = df['reasoning_trace'].apply(len) / 1000
    return df


df = load_data()
n_total = len(df)
n_tasks = df['task_id'].nunique()
n_concepts = df['concept'].nunique()

print("="*60)
print("CONCEPTARC REASONING EVALUATION")
print("="*60)
print(f"Evaluations: {n_total} ({n_tasks} tasks × 3 passes)")
print(f"Concepts: {n_concepts}")

# Threshold for "high understanding"
THRESHOLD = 5

df['high_understanding'] = df['score'] >= THRESHOLD
df['correct'] = df['all_correct']

overall_accuracy = df['correct'].mean()
mean_score = df['score'].mean()
corr, pval = stats.pointbiserialr(df['correct'], df['score'])

print(f"\nAccuracy: {overall_accuracy:.1%}")
print(f"Mean understanding score: {mean_score:.2f}")
print(f"Correlation (score vs correct): r={corr:.2f}, p={pval:.1e}")


# =============================================================================
# FIGURE 1: Understanding vs Correctness
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 1: Understanding vs Correctness")
print("-"*60)

q1 = ((df['correct']) & (df['high_understanding'])).sum()
q2 = ((df['correct']) & (~df['high_understanding'])).sum()
q3 = ((~df['correct']) & (df['high_understanding'])).sum()
q4 = ((~df['correct']) & (~df['high_understanding'])).sum()

print(f"Correct + High Understanding:   {q1} ({q1/n_total:.1%})")
print(f"Correct + Low Understanding:   {q2} ({q2/n_total:.1%})")
print(f"Incorrect + High Understanding: {q3} ({q3/n_total:.1%})")
print(f"Incorrect + Low Understanding:  {q4} ({q4/n_total:.1%})")
print(f"\nMismatch rate: {(q2+q3)/n_total:.1%}")

fig, ax = plt.subplots(figsize=(5, 4))

data = [[q1, q2], [q3, q4]]
for i in range(2):
    for j in range(2):
        count = data[i][j]
        pct = count / n_total * 100
        color = LIGHT_GRAY if (i == 0 and j == 0) or (i == 1 and j == 1) else 'white'
        rect = plt.Rectangle((j, 1-i), 1, 1, facecolor=color, edgecolor=BLACK, linewidth=1)
        ax.add_patch(rect)
        ax.text(j+0.5, 1.5-i, f'{count}\n({pct:.0f}%)', ha='center', va='center', fontsize=10)

ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
ax.set_xticks([0.5, 1.5])
ax.set_xticklabels([f'Score ≥ {THRESHOLD}', f'Score < {THRESHOLD}'])
ax.set_yticks([0.5, 1.5])
ax.set_yticklabels(['Incorrect', 'Correct'])
ax.set_xlabel('Understanding')
ax.set_ylabel('Output')
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('iclr2026/figures/fig1_quadrant.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig1_quadrant.pdf")


# =============================================================================
# FIGURE 2: Score Distribution
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 2: Score Distribution")
print("-"*60)

score_counts = df['score'].value_counts().sort_index()
for s in range(1, 11):
    c = score_counts.get(s, 0)
    print(f"  {s}: {c:3d} ({c/n_total*100:4.1f}%)")

fig, ax = plt.subplots(figsize=(6, 3.5))

scores = list(range(1, 11))
counts = [score_counts.get(s, 0) for s in scores]
ax.bar(scores, counts, color=GRAY, edgecolor=BLACK, width=0.7)
ax.set_xlabel('Understanding Score')
ax.set_ylabel('Count')
ax.set_xticks(range(1, 11))

plt.tight_layout()
plt.savefig('iclr2026/figures/fig2_score_dist.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig2_score_dist.pdf")


# =============================================================================
# FIGURE 3: Concept Scatter (Accuracy vs Understanding)
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 3: Accuracy vs Understanding by Concept")
print("-"*60)

concept_stats = df.groupby('concept').agg({
    'score': 'mean',
    'correct': 'mean'
}).round(2)
concept_stats.columns = ['mean_score', 'accuracy']

print(concept_stats.sort_values('mean_score').to_string())

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(concept_stats['accuracy'], concept_stats['mean_score'],
           s=30, c=BLACK, edgecolor=BLACK)

# Manual label positions: (x_offset, y_offset, ha)
label_config = {
    'TopBottom3D': (4, 0, 'left'),
    'TopBottom2D': (4, 0, 'left'),
    'HorizontalVertical': (4, 0, 'left'),
    'FilledNotFilled': (4, 4, 'left'),
    'InsideOutside': (4, 0, 'left'),
    'CleanUp': (4, 0, 'left'),
    'SameDifferent': (-4, -4, 'right'),
    'Center': (4, 4, 'left'),
    'AboveBelow': (-4, 0, 'right'),
    'Order': (-4, -4, 'right'),
    'CompleteShape': (-4, 4, 'right'),
    'Count': (4, 0, 'left'),
    'MoveToBoundary': (4, 0, 'left'),
    'ExtractObjects': (4, 0, 'left'),
    'Copy': (-4, 0, 'right'),
    'ExtendToBoundary': (4, 0, 'left'),
}

for concept, row in concept_stats.iterrows():
    x_off, y_off, ha = label_config.get(concept, (4, 0, 'left'))
    ax.annotate(concept, (row['accuracy'], row['mean_score']),
                xytext=(x_off, y_off), textcoords='offset points',
                fontsize=7, ha=ha, va='center')

ax.set_xlabel('Accuracy')
ax.set_ylabel('Mean Understanding Score')
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(2, 9)

plt.tight_layout()
plt.savefig('iclr2026/figures/fig3_concept_scatter.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig3_concept_scatter.pdf")


# =============================================================================
# FIGURE 4: 3D/Depth Gap
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 4: 2D/3D Reasoning Gap")
print("-"*60)

depth_concepts = ['TopBottom2D', 'TopBottom3D']
df['is_2d3d'] = df['concept'].isin(depth_concepts)

depth_scores = df[df['is_2d3d']]['score']
other_scores = df[~df['is_2d3d']]['score']

print(f"Other concepts: mean={other_scores.mean():.2f}, n={len(other_scores)}")
print(f"2D/3D:          mean={depth_scores.mean():.2f}, n={len(depth_scores)}")

t_stat, p_val = stats.ttest_ind(other_scores, depth_scores)
d = (other_scores.mean() - depth_scores.mean()) / np.sqrt((other_scores.std()**2 + depth_scores.std()**2)/2)
print(f"t={t_stat:.1f}, p={p_val:.1e}, Cohen's d={d:.2f}")

fig, ax = plt.subplots(figsize=(4, 4))

bp = ax.boxplot([other_scores, depth_scores],
                labels=[f'Other\n(n={len(other_scores)})', f'2D/3D\n(n={len(depth_scores)})'],
                patch_artist=True, widths=0.5)
for patch in bp['boxes']:
    patch.set_facecolor(LIGHT_GRAY)
    patch.set_edgecolor(BLACK)

ax.set_ylabel('Understanding Score')
ax.set_ylim(0, 10)

plt.tight_layout()
plt.savefig('iclr2026/figures/fig4_depth_gap.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig4_depth_gap.pdf")


# =============================================================================
# FIGURE 5: Consistency Across Passes
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 5: Consistency Across Passes")
print("-"*60)

pivot = df.pivot(index='task_id', columns='pass_num', values='correct')
passes_correct = pivot.sum(axis=1).astype(int)

consistency_dist = passes_correct.value_counts().sort_index()
for i in range(4):
    c = consistency_dist.get(i, 0)
    print(f"  {i}/3 correct: {c} tasks ({c/n_tasks*100:.1f}%)")

consistent = ((passes_correct == 0) | (passes_correct == 3)).sum()
print(f"\nFully consistent: {consistent}/{n_tasks} ({consistent/n_tasks*100:.1f}%)")

fig, ax = plt.subplots(figsize=(5, 3.5))

x = [0, 1, 2, 3]
heights = [consistency_dist.get(i, 0) for i in x]
ax.bar(x, heights, color=GRAY, edgecolor=BLACK, width=0.6)
ax.set_xticks(x)
ax.set_xticklabels(['0/3', '1/3', '2/3', '3/3'])
ax.set_xlabel('Passes Correct')
ax.set_ylabel('Number of Tasks')

plt.tight_layout()
plt.savefig('iclr2026/figures/fig5_consistency.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig5_consistency.pdf")


# =============================================================================
# FIGURE 6: Trace Length vs Correctness
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 6: Trace Length")
print("-"*60)

correct_len = df[df['correct']]['trace_length_k']
incorrect_len = df[~df['correct']]['trace_length_k']

print(f"Correct:   mean={correct_len.mean():.1f}k chars, n={len(correct_len)}")
print(f"Incorrect: mean={incorrect_len.mean():.1f}k chars, n={len(incorrect_len)}")

t_stat, p_val = stats.ttest_ind(correct_len, incorrect_len)
print(f"t={t_stat:.1f}, p={p_val:.1e}")

fig, ax = plt.subplots(figsize=(4, 4))

bp = ax.boxplot([correct_len, incorrect_len],
                labels=[f'Correct\n(n={len(correct_len)})', f'Incorrect\n(n={len(incorrect_len)})'],
                patch_artist=True, widths=0.5)
for patch in bp['boxes']:
    patch.set_facecolor(LIGHT_GRAY)
    patch.set_edgecolor(BLACK)

ax.set_ylabel('Trace Length (k chars)')

plt.tight_layout()
plt.savefig('iclr2026/figures/fig6_trace_length.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig6_trace_length.pdf")


# =============================================================================
# FIGURE 7: Calibration
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 7: Calibration")
print("-"*60)

cal = df.groupby('score').agg({'correct': ['mean', 'count']}).reset_index()
cal.columns = ['score', 'accuracy', 'n']

for _, row in cal.iterrows():
    print(f"  Score {int(row['score'])}: accuracy={row['accuracy']:.1%}, n={int(row['n'])}")

fig, ax = plt.subplots(figsize=(6, 3.5))

ax.bar(cal['score'], cal['accuracy'], color=GRAY, edgecolor=BLACK, width=0.7)
ax.set_xlabel('Understanding Score')
ax.set_ylabel('Accuracy')
ax.set_xticks(cal['score'])
ax.set_ylim(0, 1)

# Add n labels
for _, row in cal.iterrows():
    ax.text(row['score'], row['accuracy'] + 0.03, f"n={int(row['n'])}",
            ha='center', fontsize=7)

plt.tight_layout()
plt.savefig('iclr2026/figures/fig7_calibration.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig7_calibration.pdf")


# =============================================================================
# FIGURE 8: Quadrant Breakdown by Concept Category
# =============================================================================

print("\n" + "-"*60)
print("FIGURE 8: Quadrant by Concept Type")
print("-"*60)

def get_category(c):
    if c in ['TopBottom2D', 'TopBottom3D']:
        return '2D/3D'
    elif c in ['AboveBelow', 'InsideOutside', 'Center']:
        return 'Spatial'
    elif c in ['FilledNotFilled', 'HorizontalVertical', 'SameDifferent']:
        return 'Comparison'
    elif c in ['Copy', 'ExtendToBoundary', 'MoveToBoundary', 'CompleteShape']:
        return 'Transform'
    else:  # ExtractObjects, CleanUp, Count, Order
        return 'Extraction'

df['category'] = df['concept'].apply(get_category)

# For each category, compute quadrant proportions
categories = ['2D/3D', 'Spatial', 'Comparison', 'Transform', 'Extraction']
quadrant_data = []

for cat in categories:
    subset = df[df['category'] == cat]
    n = len(subset)
    ch = ((subset['correct']) & (subset['high_understanding'])).sum() / n
    cl = ((subset['correct']) & (~subset['high_understanding'])).sum() / n
    wh = ((~subset['correct']) & (subset['high_understanding'])).sum() / n
    wl = ((~subset['correct']) & (~subset['high_understanding'])).sum() / n
    quadrant_data.append({
        'category': cat,
        'n': n,
        'correct_high': ch,
        'correct_low': cl,
        'wrong_high': wh,
        'wrong_low': wl,
    })
    print(f"{cat} (n={n}): correct+high={ch:.0%}, correct+low={cl:.0%}, incorrect+high={wh:.0%}, incorrect+low={wl:.0%}")

qdf = pd.DataFrame(quadrant_data)

fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(len(categories))
width = 0.2

ax.bar(x - 1.5*width, qdf['correct_high'], width, label='Correct + High', color='#404040', edgecolor=BLACK)
ax.bar(x - 0.5*width, qdf['correct_low'], width, label='Correct + Low', color='#808080', edgecolor=BLACK)
ax.bar(x + 0.5*width, qdf['wrong_high'], width, label='Incorrect + High', color='#B0B0B0', edgecolor=BLACK)
ax.bar(x + 1.5*width, qdf['wrong_low'], width, label='Incorrect + Low', color='#E0E0E0', edgecolor=BLACK)

ax.set_xticks(x)
ax.set_xticklabels([f"{row['category']}\n(n={row['n']})" for _, row in qdf.iterrows()])
ax.set_ylabel('Proportion')
ax.set_ylim(0, 0.7)
ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig('iclr2026/figures/fig8_quadrant_by_category.pdf', bbox_inches='tight')
print("Saved: iclr2026/figures/fig8_quadrant_by_category.pdf")


# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"""
Dataset: {n_total} evaluations ({n_tasks} tasks × 3 passes, {n_concepts} concepts)
Accuracy: {overall_accuracy:.1%}
Mean understanding score: {mean_score:.2f}
Correlation (score vs correct): r={corr:.2f}

Quadrant distribution:
  Correct + High Understanding:   {q1/n_total:.1%}
  Correct + Low Understanding:    {q2/n_total:.1%}
  Incorrect + High Understanding: {q3/n_total:.1%}
  Incorrect + Low Understanding:  {q4/n_total:.1%}

2D/3D gap: d={d:.2f}
Consistency: {consistent/n_tasks:.1%} of tasks fully consistent
Trace length: correct={correct_len.mean():.0f}k, incorrect={incorrect_len.mean():.0f}k
""")

print("Figures saved to iclr2026/figures/")
