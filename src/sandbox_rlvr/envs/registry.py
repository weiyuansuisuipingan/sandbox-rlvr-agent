"""TaskRegistry for loading and filtering Coding & SQL RLVR benchmark tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from sandbox_rlvr.schemas import TaskDomain, TaskSpec


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data"


class TaskRegistry:
    """Loads executable Coding & SQL benchmark tasks from JSON files with filtering."""

    def __init__(
        self,
        coding_path: str | Path | None = None,
        sql_path: str | Path | None = None,
        tasks: list[TaskSpec] | None = None,
    ) -> None:
        self._tasks: dict[str, TaskSpec] = {}
        self._order: list[str] = []

        if tasks is not None:
            for t in tasks:
                self._register(t)
        else:
            data_dir = _default_data_dir()
            c_path = Path(coding_path) if coding_path is not None else (data_dir / "coding_tasks.json")
            s_path = Path(sql_path) if sql_path is not None else (data_dir / "sql_tasks.json")
            for p in (c_path, s_path):
                if p.exists():
                    self.load_json(p)

    def _register(self, task: TaskSpec) -> None:
        if task.task_id not in self._tasks:
            self._order.append(task.task_id)
        self._tasks[task.task_id] = task

    def load_json(self, path: str | Path) -> int:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        count = 0
        for item in raw:
            spec = TaskSpec.model_validate(item)
            self._register(spec)
            count += 1
        return count

    def get_task(self, task_id: str) -> TaskSpec:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id!r}")
        return self._tasks[task_id]

    def _task_split(self, task: TaskSpec, idx_in_domain: int) -> str:
        tags_lower = {t.lower() for t in task.tags}
        if "eval" in tags_lower:
            return "eval"
        if "train" in tags_lower:
            return "train"
        return "eval" if (idx_in_domain % 5 == 4) else "train"

    def list_tasks(
        self,
        domain: TaskDomain | str | None = None,
        difficulty: str | None = None,
        split: str | None = None,
    ) -> list[TaskSpec]:
        norm_domain: TaskDomain | None = None
        if domain is not None:
            norm_domain = domain if isinstance(domain, TaskDomain) else TaskDomain(str(domain).lower())
        norm_diff = difficulty.lower() if difficulty is not None else None
        norm_split = split.lower() if split is not None else None

        domain_counters: dict[TaskDomain, int] = {TaskDomain.CODING: 0, TaskDomain.SQL: 0}
        result: list[TaskSpec] = []
        for tid in self._order:
            task = self._tasks[tid]
            idx_in_domain = domain_counters.get(task.domain, 0)
            domain_counters[task.domain] = idx_in_domain + 1

            if norm_domain is not None and task.domain != norm_domain:
                continue
            if norm_diff is not None and task.difficulty.lower() != norm_diff:
                continue
            if norm_split is not None and self._task_split(task, idx_in_domain) != norm_split:
                continue
            result.append(task)
        return result

    def coding_tasks(self, split: str | None = None) -> list[TaskSpec]:
        return self.list_tasks(domain=TaskDomain.CODING, split=split)

    def sql_tasks(self, split: str | None = None) -> list[TaskSpec]:
        return self.list_tasks(domain=TaskDomain.SQL, split=split)

    def summary(self) -> dict[str, Any]:
        all_tasks = self.list_tasks()
        return {
            "total": len(all_tasks),
            "coding": len(self.coding_tasks()),
            "sql": len(self.sql_tasks()),
            "train": len(self.list_tasks(split="train")),
            "eval": len(self.list_tasks(split="eval")),
            "by_difficulty": {
                d: len(self.list_tasks(difficulty=d)) for d in ("easy", "medium", "hard")
            },
        }

    def __len__(self) -> int:
        return len(self._tasks)

    def __iter__(self) -> Iterator[TaskSpec]:
        for tid in self._order:
            yield self._tasks[tid]

    def __contains__(self, task_id: object) -> bool:
        return isinstance(task_id, str) and task_id in self._tasks


def build_default_registry(data_dir: str | Path | None = None) -> TaskRegistry:
    """Create a TaskRegistry loaded with the default Coding (10) & SQL (10) JSON benchmarks."""
    base = Path(data_dir) if data_dir is not None else _default_data_dir()
    return TaskRegistry(
        coding_path=base / "coding_tasks.json",
        sql_path=base / "sql_tasks.json",
    )
