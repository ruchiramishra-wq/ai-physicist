import importlib
import json
import time
import pandas as pd
import subprocess

from pathlib import Path
from run_master import discover_modules
from modules.common.types import ExperimentSystem
import tools
from instructions import adapt_newtonbench_prompt

from langchain_core.messages import HumanMessage

from student import student_agent
from state import initialize_student_state
from evaluation import evaluate_student

from observability import setup_tracing

tracer_provider = setup_tracing(
    project_name="student-baseline-v1"
)

RESULTS_DIR = Path("results") / "student_baseline_v2"
EXPERIMENT_BUDGET = 10

def get_task_id(task: dict) -> str:

    return (
        f"{task['module']}_"
        f"{task['difficulty']}_"
        f"{task['law_version']}_"
        f"{task['system']}_"
        f"noise{task['noise_level']}"
    )

def prepare_task(task: dict):

    module = tools.configure_experiment(task)

    original_prompt = module.get_task_prompt(
        system=task["system"],
        is_code_assisted=False,
        noise_level=task["noise_level"]
    )
    research_question = adapt_newtonbench_prompt(original_prompt)
    return module, research_question

def generate_tasks(noise_level: float = 0.0) -> list:

    modules_path = Path.home() / "NewtonBench" / "modules"

    module_names = discover_modules(modules_path)

    difficulties = ["easy", "medium", "hard"]

    tasks = []

    for module_name in module_names:

        module = importlib.import_module(
            f"modules.{module_name}"
        )

        for difficulty in difficulties:

            versions = module.get_available_law_versions(
                difficulty
            )

            for version in versions:

                for system in ExperimentSystem:

                    task = {
                        "module": module_name,
                        "difficulty": difficulty,
                        "law_version": version,
                        "system": system.value,
                        "noise_level": noise_level
                    }

                    tasks.append(task)

    return tasks

def save_json(file_path: Path, data: dict):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary_path.replace(file_path)

def save_notebook(task: dict, notebook: dict) -> str:

    notebook_id = f"N-{get_task_id(task)}"

    file_path = (
        RESULTS_DIR / "notebooks" / f"{notebook_id}.json"
    )

    save_json(file_path, notebook)

    return notebook_id

def load_notebook(notebook_id: str) -> dict:

    file_path = (
        RESULTS_DIR / "notebooks" / f"{notebook_id}.json"
    )

    with file_path.open("r", encoding="utf-8") as file:

        return json.load(file)

def run_single_task(task: dict):

    task_id = get_task_id(task)

    result_path = (
        RESULTS_DIR / "evaluations" / f"{task_id}.json"
    )

    module, research_question = prepare_task(task)

    initial_state = initialize_student_state(
        research_question=research_question,
        budget=EXPERIMENT_BUDGET
    )

    initial_state["messages"] = [
        HumanMessage(content=research_question)
    ]

    result = student_agent.invoke(
        initial_state,
        config={"recursion_limit": 100}
    )

    notebook_id = save_notebook(
        task,
        result["notebook"]
    )

    record = {
        "task": task,
        "notebook_id": notebook_id,
        "status": "pending_evaluation",
        "final_report": result["final_report"]
    }

    save_json(result_path, record)

    evaluation = evaluate_student(
        result,
        module,
        tools.EXPERIMENT_CONFIG
    )

    record["evaluation"] = evaluation
    record["status"] = "completed"

    del record["final_report"]

    save_json(result_path, record)

    return record
def initialize_summary(tasks: list) -> pd.DataFrame:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, task in enumerate(tasks, start=1):

        rows.append({
            "question_number": index,
            "task_id": get_task_id(task),
            **task,
            "status": "not_started",
            "rmsle": None,
            "exact_accuracy": None,
            "symbolic_equivalent": None,
            "notebook_id": None,
            "error": None
        })

    summary = pd.DataFrame(rows)

    summary.set_index("task_id", inplace=True)

    # Restore previous results when resuming

    for task_id in summary.index:

        result_path = (
            RESULTS_DIR / "evaluations" / f"{task_id}.json"
        )

        if result_path.exists():

            with result_path.open("r", encoding="utf-8") as file:

                record = json.load(file)

            update_summary(summary, record, save=False)

    save_summary(summary)

    return summary
    
def update_summary(
    summary: pd.DataFrame,
    record: dict,
    save: bool = True
):

    task_id = get_task_id(record["task"])

    evaluation = record.get("evaluation", {})

    summary.at[task_id, "status"] = record["status"]

    summary.at[task_id, "rmsle"] = (
        evaluation.get("rmsle")
    )

    summary.at[task_id, "exact_accuracy"] = (
        evaluation.get("exact_accuracy")
    )

    summary.at[task_id, "symbolic_equivalent"] = (
        evaluation.get("symbolic_equivalent")
    )

    summary.at[task_id, "notebook_id"] = (
        record.get("notebook_id")
    )

    error = record.get("error") or evaluation.get("error")

    if (
        evaluation.get("submitted_law")
        and evaluation.get("explanation") is None
        and not error
    ):
        error = "Judge returned no valid response."

    summary.at[task_id, "error"] = error

    if save:
        save_summary(summary)

def save_summary(summary: pd.DataFrame):

    summary_path = RESULTS_DIR / "summary.csv"

    temporary_path = summary_path.with_suffix(".tmp")

    summary.reset_index().to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(summary_path)

def unload_model():

    print("\nUnloading model to release memory.")

    subprocess.run(
        ["ollama", "stop", "qwen3.5:9b"],
        check=True,
        timeout=60
    )


def run_benchmark(tasks: list):
    summary = initialize_summary(tasks)
    total_tasks = len(tasks)

    for index, task in enumerate(tasks, start=1):

        task_id = get_task_id(task)

        result_path = (
            RESULTS_DIR / "evaluations" / f"{task_id}.json"
        )

        print(f"\n[{index}/{total_tasks}] {task_id}")
        student_invoked = False

        try:

            if result_path.exists():

                with result_path.open(
                    "r", encoding="utf-8"
                ) as file:

                    record = json.load(file)

                if record["status"] == "completed":

                    print(f"Already attempted ({record['status']}). Skipping.")
                    continue

                if record["status"] == "pending_evaluation":
                    record.pop("error", None)
                    print("Evaluating saved submission.")

                    module = tools.configure_experiment(task)

                    evaluation = evaluate_student(
                        record,
                        module,
                        tools.EXPERIMENT_CONFIG
                    )

                    record["evaluation"] = evaluation
                    record["status"] = "completed"

                    del record["final_report"]

                    save_json(result_path, record)
                    update_summary(summary, record)
                    print(evaluation)

                    continue
            student_invoked = True        
            record = run_single_task(task)
            update_summary(summary, record)
            print("\nEvaluation:")
            print(record["evaluation"])

        except Exception as error:

            print(f"Task failed: {task_id}")
            print(f"Error: {error}")

            if result_path.exists():

                with result_path.open(
                    "r", encoding="utf-8"
                ) as file:

                    record = json.load(file)

            else:

                record = {
                    "task": task,
                    "notebook_id": None,
                    "status": "failed"
                }

            record["error"] = (
                f"{type(error).__name__}: {error}"
            )

            save_json(result_path, record)
            update_summary(summary, record)

        finally:

            if student_invoked:
                unload_model()
        
if __name__ == "__main__":

    tasks = generate_tasks()

    print(f"Total tasks available: {len(tasks)}")

    assert len(tasks) == 324

    assert len({
        get_task_id(task) for task in tasks
    }) == 324

    
    start_time = time.perf_counter()

    run_benchmark(tasks)

    elapsed_time = time.perf_counter() - start_time

    print("\nBenchmark finished.")

    print(
        f"Total execution time: "
        f"{elapsed_time / 3600:.2f} hours"
    )