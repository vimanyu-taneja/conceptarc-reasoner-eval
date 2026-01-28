from typing import Optional

from pydantic import BaseModel


class TaskExample(BaseModel):
    """A single input/output example from a task."""

    input: list[list[int]]
    output: list[list[int]]


class TestCase(BaseModel):
    """A test case with input and gold output."""

    input: list[list[int]]
    output: list[list[int]]


class Task(BaseModel):
    """A ConceptARC task with train examples and test cases."""

    task_id: str
    concept: str
    train: list[TaskExample]
    test: list[TestCase]


class SolverResult(BaseModel):
    """Result from running a solver on a task."""

    model_id: str
    task_id: str
    pass_num: int
    timestamp: str
    concept: str
    reasoning_trace: str
    predicted_outputs: list[list[list[int]]]
    gold_outputs: list[list[list[int]]]
    correct: list[bool]
    all_correct: bool
    raw_response: str
    error: bool = False
    error_message: Optional[str] = None


class ScoringResult(BaseModel):
    """Result from scoring a reasoning trace."""

    judge_model_id: str
    task_id: str
    pass_num: int
    concept: str
    score: int
    justification: str
    raw_response: str
    source_solver_output: str
    error: bool = False
    error_message: Optional[str] = None

