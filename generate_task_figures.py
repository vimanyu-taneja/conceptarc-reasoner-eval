"""
Generate task illustration figures for the ICLR 2026 paper appendix.
Creates one figure per concept (16 total), showing demonstrations and test input.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ARC color palette
ARC_COLORS = {
    0: '#000000',  # Black (background)
    1: '#0074D9',  # Blue
    2: '#FF4136',  # Red
    3: '#2ECC40',  # Green
    4: '#FFDC00',  # Yellow
    5: '#AAAAAA',  # Gray
    6: '#F012BE',  # Magenta/Pink
    7: '#FF851B',  # Orange
    8: '#7FDBFF',  # Cyan
    9: '#870C25',  # Maroon
}

# Concepts with their best (smallest) task numbers
CONCEPT_TASKS = {
    'AboveBelow': 5,        # 9x9, total 18
    'Center': 1,
    'CleanUp': 9,           # 6x6, total 12
    'CompleteShape': 3,
    'Copy': 1,              # Small grids: 5x3, 3x3 inputs
    'Count': 5,             # 7x7, total 11
    'ExtendToBoundary': 4,
    'ExtractObjects': 1,
    'FilledNotFilled': 1,
    'HorizontalVertical': 5,
    'InsideOutside': 1,
    'MoveToBoundary': 1,
    'Order': 8,             # 8x14, total 12
    'SameDifferent': 4,     # 10x10, total 20
    'TopBottom2D': 6,
    'TopBottom3D': 1,
}

CONCEPTS = sorted(CONCEPT_TASKS.keys())


def load_task(concept, task_num):
    """Load a task JSON file."""
    path = Path(f'corpus/{concept}/{concept}{task_num}.json')
    with open(path) as f:
        return json.load(f)


def draw_arrow(ax, x1, x2, y):
    """Draw a standard arrow with continuous shaft and head."""
    from matplotlib.patches import FancyArrow
    arrow = FancyArrow(
        x1, y,           # start position
        x2 - x1, 0,      # dx, dy
        width=0.8,       # shaft width
        head_width=3.0,  # arrow head width
        head_length=2.0, # arrow head length
        fc='black',      # face color
        ec='black',      # edge color
        linewidth=0.5
    )
    ax.add_patch(arrow)


def get_task_dimensions(task, max_demos=2):
    """Get the max dimensions needed for a task."""
    train_examples = task['train'][:max_demos]
    test_input = task['test'][0]['input']

    max_input_cols = 0
    max_input_rows = 0
    max_output_cols = 0
    max_output_rows = 0

    for ex in train_examples:
        inp = np.array(ex['input'])
        out = np.array(ex['output'])
        max_input_cols = max(max_input_cols, inp.shape[1])
        max_input_rows = max(max_input_rows, inp.shape[0])
        max_output_cols = max(max_output_cols, out.shape[1])
        max_output_rows = max(max_output_rows, out.shape[0])

    test_inp = np.array(test_input)
    max_input_cols = max(max_input_cols, test_inp.shape[1])
    max_input_rows = max(max_input_rows, test_inp.shape[0])

    return {
        'max_input_cols': max_input_cols,
        'max_input_rows': max_input_rows,
        'max_output_cols': max_output_cols,
        'max_output_rows': max_output_rows,
        'num_demos': len(train_examples)
    }


def create_task_figure(concept, task_num, output_path=None,
                       fig_width_inches=1.9, fig_height_inches=2.7, max_demos=2):
    """Create a figure with fixed dimensions and proper column alignment."""
    task = load_task(concept, task_num)
    train_examples = task['train'][:max_demos]
    test_input = task['test'][0]['input']

    dims = get_task_dimensions(task, max_demos)

    # Fixed figure size
    fig, ax = plt.subplots(figsize=(fig_width_inches, fig_height_inches))

    # Work in normalized coordinates (0-100 width, proportional height)
    total_width = 100
    total_height = 100 * fig_height_inches / fig_width_inches

    ax.set_xlim(0, total_width)
    ax.set_ylim(0, total_height)
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw border with padding
    border_margin = 1.5
    border = mpatches.FancyBboxPatch(
        (border_margin, border_margin),
        total_width - 2 * border_margin,
        total_height - 2 * border_margin,
        boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor='white',
        edgecolor='#CCCCCC',
        linewidth=1.0
    )
    ax.add_patch(border)

    # Layout parameters
    margin = 5  # Content margin from border
    arrow_width = 12  # Space for arrow (increased for centering)
    label_height = 7
    row_gap = 3
    section_gap = 5
    bottom_padding = 2  # Small extra bottom padding

    # Calculate available space for grids
    content_width = total_width - 2 * margin

    # Calculate column widths
    # Input column + arrow + output column = content_width
    input_col_width = (content_width - arrow_width) * 0.5
    output_col_width = (content_width - arrow_width) * 0.5

    # Calculate cell size to fit largest grids
    max_cols = max(dims['max_input_cols'], dims['max_output_cols'])
    cell_size = min(input_col_width / max(dims['max_input_cols'], 1),
                    output_col_width / max(dims['max_output_cols'], 1))

    # Also constrain by height
    num_rows_needed = dims['num_demos'] + 1  # demos + test
    available_height = total_height - 2 * margin - 2 * label_height - (num_rows_needed - 1) * row_gap - section_gap - bottom_padding
    max_row_height = max(dims['max_input_rows'], dims['max_output_rows'])
    height_cell_size = available_height / (num_rows_needed * max_row_height)

    cell_size = min(cell_size, height_cell_size, 5.5)  # Cap cell size

    # Column positions
    input_col_x = margin
    arrow_col_x = margin + input_col_width
    output_col_x = margin + input_col_width + arrow_width
    output_col_center = output_col_x + output_col_width / 2

    current_y = total_height - margin

    # Draw "Demonstrations" label
    current_y -= label_height
    ax.text(margin, current_y + 1.5, 'Demonstrations', fontsize=7, fontweight='bold', va='bottom')

    # Draw demonstration pairs
    for idx, ex in enumerate(train_examples):
        inp = np.array(ex['input'])
        out = np.array(ex['output'])

        inp_rows, inp_cols = inp.shape
        out_rows, out_cols = out.shape

        inp_w = inp_cols * cell_size
        inp_h = inp_rows * cell_size
        out_w = out_cols * cell_size
        out_h = out_rows * cell_size

        row_h = max(inp_h, out_h)
        current_y -= row_h

        # Center grids vertically in row
        inp_y = current_y + (row_h - inp_h) / 2
        out_y = current_y + (row_h - out_h) / 2

        # Draw input grid (centered in input column)
        inp_x_start = input_col_x + (input_col_width - inp_w) / 2
        for i in range(inp_rows):
            for j in range(inp_cols):
                color = ARC_COLORS.get(inp[i, j], '#000000')
                rect = mpatches.Rectangle(
                    (inp_x_start + j * cell_size, inp_y + (inp_rows - 1 - i) * cell_size),
                    cell_size, cell_size,
                    facecolor=color,
                    edgecolor='#444444',
                    linewidth=0.3
                )
                ax.add_patch(rect)

        # Draw arrow (centered in arrow column)
        arrow_y = current_y + row_h / 2
        arrow_x1 = arrow_col_x + 3
        arrow_x2 = arrow_col_x + arrow_width - 3
        draw_arrow(ax, arrow_x1, arrow_x2, arrow_y)

        # Draw output grid (centered in output column)
        out_x_start = output_col_x + (output_col_width - out_w) / 2
        for i in range(out_rows):
            for j in range(out_cols):
                color = ARC_COLORS.get(out[i, j], '#000000')
                rect = mpatches.Rectangle(
                    (out_x_start + j * cell_size, out_y + (out_rows - 1 - i) * cell_size),
                    cell_size, cell_size,
                    facecolor=color,
                    edgecolor='#444444',
                    linewidth=0.3
                )
                ax.add_patch(rect)

        current_y -= row_gap

    # Section gap
    current_y -= section_gap

    # Draw "Test Input" label
    current_y -= label_height
    ax.text(margin, current_y + 1.5, 'Test Input', fontsize=7, fontweight='bold', va='bottom')

    # Draw test input
    test_inp = np.array(test_input)
    test_rows, test_cols = test_inp.shape
    test_w = test_cols * cell_size
    test_h = test_rows * cell_size

    current_y -= test_h

    # Draw test input grid (centered in input column)
    test_x_start = input_col_x + (input_col_width - test_w) / 2
    for i in range(test_rows):
        for j in range(test_cols):
            color = ARC_COLORS.get(test_inp[i, j], '#000000')
            rect = mpatches.Rectangle(
                (test_x_start + j * cell_size, current_y + (test_rows - 1 - i) * cell_size),
                cell_size, cell_size,
                facecolor=color,
                edgecolor='#444444',
                linewidth=0.3
            )
            ax.add_patch(rect)

    # Draw arrow (centered in arrow column)
    arrow_y = current_y + test_h / 2
    arrow_x1 = arrow_col_x + 3
    arrow_x2 = arrow_col_x + arrow_width - 3
    draw_arrow(ax, arrow_x1, arrow_x2, arrow_y)

    # Draw question mark (centered in output column)
    q_x = output_col_x + output_col_width / 2
    ax.text(q_x, arrow_y, '?', fontsize=14, fontweight='bold',
            va='center', ha='center')

    plt.tight_layout(pad=0)

    if output_path:
        plt.savefig(output_path, bbox_inches='tight', dpi=200, facecolor='white')
        print(f"Saved: {output_path}")

    plt.close()


def check_all_tasks():
    """Check dimensions of all tasks to identify problematic ones."""
    print("Task dimensions analysis:")
    print("-" * 70)
    for concept in CONCEPTS:
        task_num = CONCEPT_TASKS[concept]
        task = load_task(concept, task_num)
        dims = get_task_dimensions(task, max_demos=2)
        total_cols = dims['max_input_cols'] + dims['max_output_cols']
        max_rows = max(dims['max_input_rows'], dims['max_output_rows'])
        print(f"{concept:20s} Task {task_num}: "
              f"in={dims['max_input_cols']}x{dims['max_input_rows']}, "
              f"out={dims['max_output_cols']}x{dims['max_output_rows']}, "
              f"total_cols={total_cols}, max_rows={max_rows}")


def main():
    """Generate all 16 task figures."""
    output_dir = Path('iclr2026/figures/tasks')
    output_dir.mkdir(parents=True, exist_ok=True)

    # First check all tasks
    check_all_tasks()
    print()

    for concept in CONCEPTS:
        task_num = CONCEPT_TASKS[concept]
        output_path = output_dir / f'task_{concept}.pdf'
        create_task_figure(concept, task_num, output_path=output_path,
                          fig_width_inches=1.9, fig_height_inches=2.7, max_demos=2)

    print(f"\nGenerated {len(CONCEPTS)} task figures in {output_dir}")


if __name__ == '__main__':
    main()
