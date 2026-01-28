#!/usr/bin/env python3
"""Solve ConceptARC tasks using DeepSeek Reasoner.

Usage:
    python solve.py --task-id AboveBelow1 --passes 1
    python solve.py --task-id all --concept AboveBelow --passes 2
    python solve.py list-concepts
    python solve.py list-tasks --concept AboveBelow
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

from jinja2 import Environment, FileSystemLoader
from openai import OpenAI
from pydantic import BaseModel
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import typer

from models import SolverResult, Task
from tasks import TaskLoader

PROMPTS_DIR = Path(__file__).parent / "prompts"

env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
env.filters["format_grid"] = lambda grid: "\n".join(
    " ".join(str(cell) for cell in row) for row in grid
)

SYSTEM_PROMPT = (PROMPTS_DIR / "solve_system.jinja").read_text()
USER_TEMPLATE = env.get_template("solve_user.jinja")


class DeepSeekResponse(BaseModel):
    """Structured response from DeepSeek Reasoner."""

    reasoning_content: str
    content: str
    predicted_outputs: list[list[list[int]]]
    raw_response: str
    error: bool = False
    error_message: Optional[str] = None


class DeepSeekReasoner:
    """Wrapper for DeepSeek Reasoner API."""

    MODEL_ID = "deepseek-reasoner"
    BASE_URL = "https://api.deepseek.com"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key not found. Set DEEPSEEK_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self.client = OpenAI(api_key=self.api_key, base_url=self.BASE_URL)

    def solve(
        self,
        train: list[dict[str, Any]],
        test_inputs: list[list[list[int]]],
    ) -> DeepSeekResponse:
        """Solve a ConceptARC task."""
        prompt = USER_TEMPLATE.render(train=train, test_inputs=test_inputs)

        try:
            response = self.client.chat.completions.create(
                model=self.MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )

            message = response.choices[0].message
            content = message.content or ""
            reasoning_content = getattr(message, "reasoning_content", "") or ""
            raw_response = f"Reasoning:\n{reasoning_content}\n\nContent:\n{content}"
            predicted_outputs = self._parse_outputs(content, len(test_inputs))

            return DeepSeekResponse(
                reasoning_content=reasoning_content,
                content=content,
                predicted_outputs=predicted_outputs,
                raw_response=raw_response,
                error=False,
            )

        except Exception as e:
            return DeepSeekResponse(
                reasoning_content="",
                content="",
                predicted_outputs=[[] for _ in test_inputs],
                raw_response=str(e),
                error=True,
                error_message=str(e),
            )

    def _parse_outputs(self, content: str, expected_count: int) -> list[list[list[int]]]:
        """Parse output grids from the model's response."""
        try:
            json_match = re.search(
                r'\{[^{}]*"outputs"\s*:\s*\[.*?\]\s*\}', content, re.DOTALL
            )
            if json_match:
                data = json.loads(json_match.group())
                outputs = data.get("outputs", [])
                if isinstance(outputs, list) and len(outputs) == expected_count:
                    return outputs

            data = json.loads(content)
            if isinstance(data, dict) and "outputs" in data:
                outputs = data["outputs"]
                if isinstance(outputs, list) and len(outputs) == expected_count:
                    return outputs

            if isinstance(data, dict) and "output" in data:
                output = data["output"]
                if isinstance(output, list) and output and isinstance(output[0], list):
                    if expected_count == 1:
                        return [output]
                    return [output] * expected_count

        except json.JSONDecodeError:
            pass

        try:
            array_matches = re.findall(r"\[\s*\[[\d,\s\[\]]+\]\s*\]", content)
            if array_matches:
                outputs = []
                for match in array_matches[-expected_count:]:
                    try:
                        grid = json.loads(match)
                        if isinstance(grid, list) and grid and isinstance(grid[0], list):
                            outputs.append(grid)
                    except json.JSONDecodeError:
                        continue
                if len(outputs) == expected_count:
                    return outputs
        except Exception:
            pass

        return [[] for _ in range(expected_count)]

    def validate_output(self, predicted: list[list[int]], gold: list[list[int]]) -> bool:
        """Check if a predicted output matches the gold output."""
        if len(predicted) != len(gold):
            return False
        return all(p == g for p, g in zip(predicted, gold))


def save_result(result: SolverResult, output_dir: Path) -> Path:
    """Save a solver result to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{result.task_id}__pass_{result.pass_num:02d}.json"
    output_path = output_dir / filename

    with open(output_path, "w") as f:
        json.dump(result.model_dump(), f, indent=2)

    return output_path


app = typer.Typer(help="Solve ConceptARC tasks using DeepSeek Reasoner.")
console = Console()


def solve_task(task: Task, solver: DeepSeekReasoner, pass_num: int, output_dir: Path) -> SolverResult:
    """Solve a single task and save the result."""
    train = [{"input": ex.input, "output": ex.output} for ex in task.train]
    test_inputs = [tc.input for tc in task.test]
    gold_outputs = [tc.output for tc in task.test]

    response = solver.solve(train, test_inputs)

    correct = [
        solver.validate_output(pred, gold)
        for pred, gold in zip(response.predicted_outputs, gold_outputs)
    ]

    result = SolverResult(
        model_id=DeepSeekReasoner.MODEL_ID,
        task_id=task.task_id,
        pass_num=pass_num,
        timestamp=datetime.now(timezone.utc).isoformat(),
        concept=task.concept,
        reasoning_trace=response.reasoning_content,
        predicted_outputs=response.predicted_outputs,
        gold_outputs=gold_outputs,
        correct=correct,
        all_correct=all(correct),
        raw_response=response.raw_response,
        error=response.error,
        error_message=response.error_message,
    )

    save_result(result, output_dir)
    return result


@app.command()
def solve(
    task_id: str = typer.Option(..., "--task-id", "-t", help="Task ID to solve, or 'all'."),
    concept: Optional[str] = typer.Option(None, "--concept", "-c", help="Filter by concept."),
    passes: int = typer.Option(1, "--passes", "-p", help="Number of passes per task."),
    output_dir: Path = typer.Option(Path("results/solves"), "--output-dir", "-o"),
):
    """Solve ConceptARC tasks using DeepSeek Reasoner."""
    loader = TaskLoader()

    try:
        solver = DeepSeekReasoner()
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    if task_id.lower() == "all":
        tasks = loader.load_all_tasks(concept=concept)
        if not tasks:
            console.print(f"[yellow]No tasks found{f' for concept {concept}' if concept else ''}.[/yellow]")
            raise typer.Exit(1)
    else:
        try:
            tasks = [loader.load_task(task_id)]
        except FileNotFoundError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)

    console.print(f"[bold]Solving {len(tasks)} task(s) with {passes} pass(es) each.[/bold]")
    console.print(f"Output directory: {output_dir}\n")

    total_attempts, total_correct, errors = 0, 0, 0

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        for task in tasks:
            for pass_num in range(1, passes + 1):
                progress.add_task(f"[cyan]{task.task_id}[/cyan] (pass {pass_num}/{passes})", total=None)
                result = solve_task(task, solver, pass_num, output_dir)
                total_attempts += 1

                if result.error:
                    errors += 1
                    console.print(f"  [red]✗[/red] {task.task_id} pass {pass_num}: Error - {result.error_message}")
                elif result.all_correct:
                    total_correct += 1
                    console.print(f"  [green]✓[/green] {task.task_id} pass {pass_num}: All correct")
                else:
                    console.print(f"  [yellow]~[/yellow] {task.task_id} pass {pass_num}: {sum(result.correct)}/{len(result.correct)} correct")

    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Total attempts: {total_attempts}")
    console.print(f"  All correct: {total_correct} ({100*total_correct/total_attempts:.1f}%)")
    console.print(f"  Errors: {errors}")


@app.command()
def list_tasks(concept: Optional[str] = typer.Option(None, "--concept", "-c")):
    """List available tasks."""
    loader = TaskLoader()
    tasks = loader.list_tasks(concept=concept)

    console.print(f"[bold]{'Tasks in ' + concept if concept else 'All tasks'}:[/bold]")
    for t in tasks:
        console.print(f"  {t}")
    console.print(f"\n[dim]Total: {len(tasks)} tasks[/dim]")


@app.command()
def list_concepts():
    """List available concepts."""
    loader = TaskLoader()

    console.print("[bold]Available concepts:[/bold]")
    for concept in loader.list_concepts():
        desc = loader.get_concept_description(concept)
        console.print(f"  [cyan]{concept}[/cyan]: {desc[:60]}...")
    console.print(f"\n[dim]Total: {len(loader.list_concepts())} concepts[/dim]")


if __name__ == "__main__":
    app()
