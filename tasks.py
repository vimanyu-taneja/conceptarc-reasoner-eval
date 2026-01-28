"""Task loader for ConceptARC corpus."""

import json
from pathlib import Path
from typing import Optional

from models import Task, TaskExample, TestCase


class TaskLoader:
    """Loads ConceptARC tasks from the corpus directory."""

    def __init__(
        self,
        corpus_dir: Optional[Path] = None,
        concept_definitions_path: Optional[Path] = None,
    ):
        """Initialize the task loader.

        Args:
            corpus_dir: Path to the corpus directory. Defaults to ./corpus
            concept_definitions_path: Path to concept_definitions.json
        """
        root = Path(__file__).parent
        self.corpus_dir = Path(corpus_dir) if corpus_dir else root / "corpus"
        self.concept_definitions_path = (
            Path(concept_definitions_path)
            if concept_definitions_path
            else root / "concept_definitions.json"
        )
        self._concept_definitions: Optional[dict[str, str]] = None
        self._cache: dict[str, Task] = {}

    @property
    def concept_definitions(self) -> dict[str, str]:
        """Load and cache concept definitions."""
        if self._concept_definitions is None:
            if self.concept_definitions_path.exists():
                with open(self.concept_definitions_path) as f:
                    self._concept_definitions = json.load(f)
            else:
                self._concept_definitions = {}
        return self._concept_definitions

    def get_concept_description(self, concept: str) -> str:
        """Get the description for a concept."""
        return self.concept_definitions.get(
            concept, f"No description available for concept '{concept}'."
        )

    def list_concepts(self) -> list[str]:
        """List all concept folders in the corpus."""
        if not self.corpus_dir.exists():
            return []
        return sorted(
            d.name
            for d in self.corpus_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )

    def list_tasks(self, concept: Optional[str] = None) -> list[str]:
        """List all task IDs, optionally filtered by concept."""
        task_ids = []
        if concept:
            concept_dir = self.corpus_dir / concept
            if concept_dir.exists():
                task_ids = [
                    f.stem
                    for f in concept_dir.glob("*.json")
                    if not f.name.startswith(".")
                ]
        else:
            for concept_name in self.list_concepts():
                concept_dir = self.corpus_dir / concept_name
                task_ids.extend(
                    f.stem
                    for f in concept_dir.glob("*.json")
                    if not f.name.startswith(".")
                )
        return sorted(task_ids)

    def load_task(self, task_id: str) -> Task:
        """Load a specific task by ID."""
        if task_id in self._cache:
            return self._cache[task_id]

        task_path = self._find_task_file(task_id)
        if task_path is None:
            raise FileNotFoundError(f"Task '{task_id}' not found in corpus.")

        concept = task_path.parent.name

        with open(task_path) as f:
            data = json.load(f)

        task = Task(
            task_id=task_id,
            concept=concept,
            train=[
                TaskExample(input=ex["input"], output=ex["output"])
                for ex in data.get("train", [])
            ],
            test=[
                TestCase(input=tc["input"], output=tc["output"])
                for tc in data.get("test", [])
            ],
        )

        self._cache[task_id] = task
        return task

    def _find_task_file(self, task_id: str) -> Optional[Path]:
        """Find the task file path for a given task ID."""
        for concept_dir in self.corpus_dir.iterdir():
            if not concept_dir.is_dir():
                continue
            task_path = concept_dir / f"{task_id}.json"
            if task_path.exists():
                return task_path
        return None

    def load_all_tasks(self, concept: Optional[str] = None) -> list[Task]:
        """Load all tasks, optionally filtered by concept."""
        tasks = []
        for task_id in self.list_tasks(concept=concept):
            try:
                tasks.append(self.load_task(task_id))
            except (FileNotFoundError, ValueError) as e:
                print(f"Warning: Failed to load task '{task_id}': {e}")
        return tasks

