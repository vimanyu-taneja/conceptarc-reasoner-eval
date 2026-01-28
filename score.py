#!/usr/bin/env python3
"""Score reasoning traces using Claude.

Usage:
    python score.py --input-dir results/solves/
    python score.py --task-id AboveBelow1
    python score.py report
"""

import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import anthropic
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
import typer

from models import ScoringResult, SolverResult
from tasks import TaskLoader


PROMPTS_DIR = Path(__file__).parent / "prompts"

env = Environment(loader=FileSystemLoader(PROMPTS_DIR))

SYSTEM_PROMPT = (PROMPTS_DIR / "score_system.jinja").read_text()
USER_TEMPLATE = env.get_template("score_user.jinja")
RETRY_TEMPLATE = env.get_template("score_retry.jinja")


class JudgeResponse(BaseModel):
    """Structured response from Claude judge."""

    score: int
    justification: str
    raw_response: str
    error: bool = False
    error_message: Optional[str] = None


class ClaudeJudge:
    """Wrapper for Claude API for scoring reasoning traces."""

    MODEL_ID = "claude-haiku-4-5-20251001"
    MAX_RETRIES = 3

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def score(
        self,
        concept_name: str,
        concept_description: str,
        reasoning_trace: str,
    ) -> JudgeResponse:
        """Score a reasoning trace for conceptual understanding."""
        prompt = USER_TEMPLATE.render(
            concept_name=concept_name,
            concept_description=concept_description,
            reasoning_trace=reasoning_trace,
        )

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.messages.create(
                    model=self.MODEL_ID,
                    max_tokens=1024,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )

                content = response.content[0].text
                parsed = self._parse_response(content)

                if parsed is not None:
                    score, justification = parsed
                    return JudgeResponse(
                        score=score,
                        justification=justification,
                        raw_response=content,
                        error=False,
                    )

                if attempt < self.MAX_RETRIES - 1:
                    prompt = RETRY_TEMPLATE.render(failed_response=content)
                    continue

                return JudgeResponse(
                    score=0,
                    justification="Failed to parse judge response after retries.",
                    raw_response=content,
                    error=True,
                    error_message="JSON parsing failed after retries",
                )

            except anthropic.APIError as e:
                if attempt < self.MAX_RETRIES - 1:
                    continue
                return JudgeResponse(
                    score=0,
                    justification="",
                    raw_response=str(e),
                    error=True,
                    error_message=f"API error: {e}",
                )
            except Exception as e:
                return JudgeResponse(
                    score=0,
                    justification="",
                    raw_response=str(e),
                    error=True,
                    error_message=str(e),
                )

        return JudgeResponse(
            score=0,
            justification="",
            raw_response="",
            error=True,
            error_message="Unexpected error in scoring loop",
        )

    def _parse_response(self, content: str) -> Optional[tuple[int, str]]:
        """Parse the judge's JSON response."""
        try:
            # Strip markdown code fences if present
            content = content.strip()
            if content.startswith("```"):
                # Remove opening fence (```json or just ```)
                lines = content.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                # Remove closing fence
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines)
            
            data = json.loads(content)
            if "score" in data and "justification" in data:
                score = int(data["score"])
                if 1 <= score <= 10:
                    return score, str(data["justification"])
        except (json.JSONDecodeError, ValueError, KeyError):
            pass

        return None


def load_solver_result(path: Path) -> SolverResult:
    """Load a solver result from disk."""
    with open(path) as f:
        return SolverResult(**json.load(f))


def load_scoring_result(path: Path) -> ScoringResult:
    """Load a scoring result from disk."""
    with open(path) as f:
        return ScoringResult(**json.load(f))


def save_scoring_result(result: ScoringResult, output_dir: Path) -> Path:
    """Save a scoring result to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{result.task_id}__pass_{result.pass_num:02d}__claude.json"
    output_path = output_dir / filename

    with open(output_path, "w") as f:
        json.dump(result.model_dump(), f, indent=2)

    return output_path


def list_solver_results(output_dir: Path, task_id: Optional[str] = None) -> list[Path]:
    """List all solver result files in a directory."""
    if not output_dir.exists():
        return []
    pattern = f"{task_id}__pass_*.json" if task_id else "*.json"
    return sorted(output_dir.glob(pattern))


def parse_task_info(filename: str) -> tuple[str, int]:
    """Parse task ID and pass number from a result filename."""
    name = filename.replace(".json", "").replace("__claude", "")
    parts = name.split("__pass_")
    if len(parts) != 2:
        raise ValueError(f"Invalid filename format: {filename}")
    return parts[0], int(parts[1])


app = typer.Typer(help="Score reasoning traces using Claude.")
console = Console()


def score_solver_output(
    solver_output_path: Path,
    judge: ClaudeJudge,
    loader: TaskLoader,
    output_dir: Path,
) -> ScoringResult:
    """Score a single solver output and save the result."""
    solver_result = load_solver_result(solver_output_path)
    concept_description = loader.get_concept_description(solver_result.concept)

    response = judge.score(
        concept_name=solver_result.concept,
        concept_description=concept_description,
        reasoning_trace=solver_result.reasoning_trace,
    )

    result = ScoringResult(
        judge_model_id=ClaudeJudge.MODEL_ID,
        task_id=solver_result.task_id,
        pass_num=solver_result.pass_num,
        concept=solver_result.concept,
        score=response.score,
        justification=response.justification,
        raw_response=response.raw_response,
        source_solver_output=str(solver_output_path),
        error=response.error,
        error_message=response.error_message,
    )

    save_scoring_result(result, output_dir)
    return result


@app.command()
def score(
    input_dir: Path = typer.Option(Path("results/solves"), "--input-dir", "-i"),
    task_id: Optional[str] = typer.Option(None, "--task-id", "-t"),
    output_dir: Path = typer.Option(Path("results/scores"), "--output-dir", "-o"),
    skip_existing: bool = typer.Option(False, "--skip-existing", "-s"),
):
    """Score reasoning traces from solver outputs."""
    loader = TaskLoader()

    try:
        judge = ClaudeJudge()
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    if not input_dir.exists():
        console.print(f"[red]Error:[/red] Input directory does not exist: {input_dir}")
        raise typer.Exit(1)

    solver_files = list_solver_results(input_dir, task_id=task_id)

    if not solver_files:
        console.print(f"[yellow]No solver outputs found{f' for task {task_id}' if task_id else ''}.[/yellow]")
        raise typer.Exit(1)

    if skip_existing:
        files_to_score = []
        for f in solver_files:
            try:
                t, p = parse_task_info(f.name)
                scoring_path = output_dir / f"{t}__pass_{p:02d}__claude.json"
                if not scoring_path.exists():
                    files_to_score.append(f)
            except ValueError:
                files_to_score.append(f)
        solver_files = files_to_score

        if not solver_files:
            console.print("[green]All files already scored.[/green]")
            raise typer.Exit(0)

    console.print(f"[bold]Scoring {len(solver_files)} solver output(s).[/bold]")
    console.print(f"Output directory: {output_dir}\n")

    total_scored, total_score, errors = 0, 0, 0

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        for solver_file in solver_files:
            try:
                t, p = parse_task_info(solver_file.name)
                desc = f"[cyan]{t}[/cyan] (pass {p})"
            except ValueError:
                desc = f"[cyan]{solver_file.name}[/cyan]"

            progress.add_task(desc, total=None)
            result = score_solver_output(solver_file, judge, loader, output_dir)
            total_scored += 1

            if result.error:
                errors += 1
                console.print(f"  [red]✗[/red] {result.task_id}: Error - {result.error_message}")
            else:
                total_score += result.score
                console.print(f"  [green]✓[/green] {result.task_id} pass {result.pass_num}: Score {result.score}/10")

    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Total scored: {total_scored}")
    if total_scored - errors > 0:
        console.print(f"  Average score: {total_score / (total_scored - errors):.2f}/10")
    console.print(f"  Errors: {errors}")


@app.command()
def reparse(
    scoring_dir: Path = typer.Option(Path("results/scores"), "--scoring-dir", "-d"),
    task_id: Optional[str] = typer.Option(None, "--task-id", "-t"),
):
    """Reparse existing score files without calling Claude API again."""
    if not scoring_dir.exists():
        console.print(f"[red]Error:[/red] Scoring directory does not exist: {scoring_dir}")
        raise typer.Exit(1)

    pattern = f"{task_id}__*__claude.json" if task_id else "*__claude.json"
    scoring_files = sorted(scoring_dir.glob(pattern))

    if not scoring_files:
        console.print(f"[yellow]No scoring results found{f' for task {task_id}' if task_id else ''}.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[bold]Reparsing {len(scoring_files)} score file(s).[/bold]\n")

    judge = ClaudeJudge()  # Just for access to _parse_response method
    fixed_count = 0
    already_ok_count = 0
    still_failed_count = 0

    for score_file in scoring_files:
        try:
            result = load_scoring_result(score_file)
            
            # Only reparse files that had errors
            if result.error and result.raw_response:
                parsed = judge._parse_response(result.raw_response)
                
                if parsed is not None:
                    score, justification = parsed
                    result.score = score
                    result.justification = justification
                    result.error = False
                    result.error_message = None
                    
                    # Save updated result
                    with open(score_file, "w") as f:
                        json.dump(result.model_dump(), f, indent=2)
                    
                    fixed_count += 1
                    console.print(f"  [green]✓[/green] {result.task_id} pass {result.pass_num}: Fixed! Score is {score}/10")
                else:
                    still_failed_count += 1
                    console.print(f"  [red]✗[/red] {result.task_id} pass {result.pass_num}: Still cannot parse")
            elif not result.error:
                already_ok_count += 1
                console.print(f"  [dim]○[/dim] {result.task_id} pass {result.pass_num}: Already OK (score {result.score}/10)")
            else:
                still_failed_count += 1
                console.print(f"  [yellow]![/yellow] {result.task_id} pass {result.pass_num}: No raw response to reparse")
                
        except Exception as e:
            console.print(f"  [red]✗[/red] {score_file.name}: Error loading file - {e}")
            continue

    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Fixed: {fixed_count}")
    console.print(f"  Already OK: {already_ok_count}")
    console.print(f"  Still failed: {still_failed_count}")


@app.command()
def report(scoring_dir: Path = typer.Option(Path("results/scores"), "--scoring-dir", "-d")):
    """Generate a summary report of scoring results."""
    if not scoring_dir.exists():
        console.print(f"[red]Error:[/red] Scoring directory does not exist: {scoring_dir}")
        raise typer.Exit(1)

    scoring_files = sorted(scoring_dir.glob("*__claude.json"))

    if not scoring_files:
        console.print("[yellow]No scoring results found.[/yellow]")
        raise typer.Exit(1)

    concept_scores: dict[str, list[int]] = {}

    for f in scoring_files:
        try:
            result = load_scoring_result(f)
            if not result.error:
                if result.concept not in concept_scores:
                    concept_scores[result.concept] = []
                concept_scores[result.concept].append(result.score)
        except Exception:
            continue

    console.print("[bold]Scores by Concept:[/bold]")
    table = Table()
    table.add_column("Concept", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")

    for concept in sorted(concept_scores.keys()):
        scores = concept_scores[concept]
        table.add_row(
            concept,
            str(len(scores)),
            f"{sum(scores) / len(scores):.2f}",
            str(min(scores)),
            str(max(scores)),
        )

    console.print(table)

    all_scores = [s for scores in concept_scores.values() for s in scores]
    if all_scores:
        console.print(f"\n[bold]Overall Statistics:[/bold]")
        console.print(f"  Total evaluations: {len(all_scores)}")
        console.print(f"  Average score: {sum(all_scores)/len(all_scores):.2f}/10")
        console.print(f"  Min score: {min(all_scores)}")
        console.print(f"  Max score: {max(all_scores)}")


if __name__ == "__main__":
    app()
