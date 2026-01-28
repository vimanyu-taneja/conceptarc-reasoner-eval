# ConceptARC Reasoning Model Evaluation

Evaluate reasoning models on abstract visual puzzles by analyzing their reasoning traces. Tests whether models truly understand underlying concepts or merely arrive at correct answers through flawed reasoning.

## Overview

ConceptARC is a benchmark for abstract reasoning that tests whether models can identify and apply visual transformation concepts. This project is built on the [ConceptARC benchmark](https://github.com/victorvikram/ConceptARC) introduced by Moskvichev, Odouard, and Mitchell (2023). The `corpus/` directory is taken directly from the original ConceptARC repository.

This project provides:

1. **Solve Phase**: Run DeepSeek-Reasoner on ConceptARC tasks to generate predictions and reasoning traces
2. **Scoring Phase**: Use Claude to evaluate how well the model understood the underlying concept, independent of whether it got the answer correct

## Project Structure

```
concept-arc-reasoning/
├── corpus/                      # ConceptARC task files (16 concepts, 10 tasks each)
│   ├── AboveBelow/
│   ├── Center/
│   └── ...
├── solve.py                     # Solver: DeepSeek API + CLI
├── score.py                     # Scorer: Claude API + CLI  
├── models.py                    # Shared data types (Task, SolverResult, etc.)
├── tasks.py                     # TaskLoader for reading corpus
├── prompts/                     # Jinja2 prompt templates
│   ├── solve_system.jinja
│   ├── solve_user.jinja
│   ├── score_system.jinja
│   └── score_user.jinja
├── results/
│   ├── solves/                  # Solver output files
│   └── scores/                  # Scoring output files
├── concept_definitions.json     # Descriptions for each concept
├── pyproject.toml               # Project configuration
├── .env                         # API keys (not tracked in git)
└── .env.example                 # Template for API keys
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/concept-arc-reasoning.git
cd concept-arc-reasoning
```

2. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -e .
```

4. Set up API keys by copying the template and adding your keys:

```bash
cp .env.example .env
# Edit .env with your actual API keys
```

Required environment variables:
- `DEEPSEEK_API_KEY`: Your DeepSeek API key
- `ANTHROPIC_API_KEY`: Your Anthropic API key

## Usage

### Solving Tasks

```bash
# Solve a single task
python solve.py solve --task-id AboveBelow1 --passes 1

# Solve all tasks in a concept
python solve.py solve --task-id all --concept AboveBelow --passes 2

# Solve the entire dataset
python solve.py solve --task-id all --passes 1

# List available concepts and tasks
python solve.py list-concepts
python solve.py list-tasks --concept AboveBelow
```

After installing with `pip install -e .`, you can also use:

```bash
carc-solve solve --task-id AboveBelow1 --passes 1
```

### Scoring Reasoning Traces

```bash
# Score all solver outputs
python score.py score --input-dir results/solves/

# Score a specific task
python score.py score --task-id AboveBelow1

# Generate a summary report
python score.py report
```

Or after installing:

```bash
carc-score score --input-dir results/solves/
```

## Output Format

### Solver Output

Each solver run produces a JSON file in `results/solves/`:

```json
{
  "model_id": "deepseek-reasoner",
  "task_id": "AboveBelow1",
  "pass_num": 1,
  "timestamp": "2026-01-01T00:00:00Z",
  "concept": "AboveBelow",
  "reasoning_trace": "...",
  "predicted_outputs": [...],
  "gold_outputs": [...],
  "correct": [true],
  "all_correct": true,
  "raw_response": "..."
}
```

### Scoring Output

Each scoring run produces a JSON file in `results/scores/`:

```json
{
  "judge_model_id": "claude-haiku-4-5-20251001",
  "task_id": "AboveBelow1",
  "pass_num": 1,
  "concept": "AboveBelow",
  "score": 8,
  "justification": "The reasoning trace demonstrates...",
  "raw_response": "...",
  "source_solver_output": "results/solves/AboveBelow1__pass_01.json"
}
```

## Concepts

The corpus contains 16 concept categories:

| Concept | Description |
|---------|-------------|
| AboveBelow | Manipulate objects based on vertical position relative to a horizontal line |
| Center | Find or mark the center point of shapes or the grid |
| CleanUp | Remove noise while preserving main structures and complete shapes |
| CompleteShape | Fill in missing parts to make shapes complete and symmetric |
| Copy | Duplicate objects or patterns with transformations |
| Count | Count objects and represent the count visually |
| ExtendToBoundary | Extend lines or shapes until they reach a boundary |
| ExtractObjects | Isolate distinct objects and output them separately |
| FilledNotFilled | Distinguish between filled and hollow shapes |
| HorizontalVertical | Distinguish between horizontal and vertical orientations |
| InsideOutside | Apply different rules to regions inside vs outside shapes |
| MoveToBoundary | Move objects to a boundary edge |
| Order | Arrange objects based on size, position, color, or properties |
| SameDifferent | Identify same or different objects and apply transformations |
| TopBottom2D | Reason about top and bottom parts as a flat 2D grid |
| TopBottom3D | Interpret depth and what's in front, behind, or hidden in 3D |

## References

This project uses the ConceptARC benchmark:

> Moskvichev, A., Odouard, V. V., & Mitchell, M. (2023). **The ConceptARC Benchmark: Evaluating Understanding and Generalization in the ARC Domain**. *arXiv preprint arXiv:2305.07141*.

- **Paper**: [arXiv:2305.07141](https://arxiv.org/abs/2305.07141)
- **Repository**: [github.com/victorvikram/ConceptARC](https://github.com/victorvikram/ConceptARC)

If you use this project, please also cite the original ConceptARC work.

## License

MIT License
