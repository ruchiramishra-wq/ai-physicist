import json

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_benchmark as benchmark
mock_result = {

    "final_report": """
<final_law>
def discovered_law(mass1, mass2, distance):
    C = 6.674e-05
    return C * mass1 * mass2 / distance**1.5
</final_law>
""",

    "notebook": {
        "P-test001": {
            "objective": "Investigate force dependence.",
            "hypothesis": "Force depends on separation.",
            "observations": "Force decreases with distance.",
            "conclusion": "Force follows a power law.",
            "status": "completed"
        }
    },

    "remaining_budget": 8
}
tasks = benchmark.generate_tasks()

assert len(tasks) == 324

print("Test 1 passed: All 324 tasks generated.")
task = next(
    task for task in tasks
    if task["module"] == "m0_gravity"
    and task["difficulty"] == "easy"
    and task["law_version"] == "v0"
    and task["system"] == "vanilla_equation"
)
with TemporaryDirectory() as temp_dir:

    benchmark.RESULTS_DIR = Path(temp_dir)

    with (
        patch.object(benchmark, "student_agent") as mock_student,
        patch(
            "evaluation.llm_symbolic_equivalence_judge",
            return_value=True
        ) as mock_judge
    ):

        mock_student.invoke.return_value = mock_result

        benchmark.run_benchmark([task])

        task_id = benchmark.get_task_id(task)

        result_path = (
            benchmark.RESULTS_DIR
            / "evaluations"
            / f"{task_id}.json"
        )

        assert result_path.exists()

        print("Test 2 passed: Evaluation file created.")

        with result_path.open("r", encoding="utf-8") as file:

            record = json.load(file)

        assert record["status"] == "completed"

        assert record["evaluation"]["rmsle"] < 1e-10

        assert record["evaluation"]["exact_accuracy"] == 1.0

        print("Test 3 passed: Evaluation results correct.")

        notebook = benchmark.load_notebook(
            record["notebook_id"]
        )

        assert notebook == mock_result["notebook"]

        print("Test 4 passed: Notebook saved and retrieved.")

        assert mock_student.invoke.call_count == 1

        assert mock_judge.call_count == 1

        print("Test 5 passed: Student and judge invoked once.")

        benchmark.run_benchmark([task])

        assert mock_student.invoke.call_count == 1

        assert mock_judge.call_count == 1

        print("Test 6 passed: Completed task skipped.")

with TemporaryDirectory() as temp_dir:

    benchmark.RESULTS_DIR = Path(temp_dir)

    with (
        patch.object(benchmark, "student_agent") as mock_student,
        patch(
            "evaluation.llm_symbolic_equivalence_judge",
            side_effect=[
                RuntimeError("Simulated API failure"),
                True
            ]
        ) as mock_judge
    ):

        mock_student.invoke.return_value = mock_result

        benchmark.run_benchmark([task])

        task_id = benchmark.get_task_id(task)

        result_path = (
            benchmark.RESULTS_DIR
            / "evaluations"
            / f"{task_id}.json"
        )

        with result_path.open("r", encoding="utf-8") as file:

            record = json.load(file)

        assert record["status"] == "pending_evaluation"

        print("Test 7 passed: Submission preserved after failure.")

        benchmark.run_benchmark([task])

        with result_path.open("r", encoding="utf-8") as file:

            record = json.load(file)

        assert record["status"] == "completed"

        assert mock_student.invoke.call_count == 1

        assert mock_judge.call_count == 2

        print("Test 8 passed: Evaluation resumed successfully.")