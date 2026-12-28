import importlib
import json
import time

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
    project_name="student-v1"
)

RESULTS_DIR = Path("results") / "student_v1"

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

def run_benchmark(tasks: list):

    total_tasks = len(tasks)

    for index, task in enumerate(tasks, start=1):

        task_id = get_task_id(task)

        result_path = (
            RESULTS_DIR / "evaluations" / f"{task_id}.json"
        )

        print(f"\n[{index}/{total_tasks}] {task_id}")

        try:

            if result_path.exists():

                with result_path.open(
                    "r", encoding="utf-8"
                ) as file:

                    record = json.load(file)

                if record["status"] == "completed":

                    print("Already completed. Skipping.")
                    continue

                if record["status"] == "pending_evaluation":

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

                    print(evaluation)

                    continue

            record = run_single_task(task)

            print("\nEvaluation:")
            print(record["evaluation"])

        except Exception as error:

            print(f"Task failed: {task_id}")
            print(f"Error: {error}")

            continue

if __name__ == "__main__":

    tasks = generate_tasks()

    print(f"Total tasks available: {len(tasks)}")

    pilot_configurations = [
        ("m0_gravity", "easy", "v0", "vanilla_equation"),
        ("m0_gravity", "easy", "v0", "simple_system"),
        ("m1_coulomb_force", "medium", "v1", "vanilla_equation")
    ]

    pilot_tasks = [
        task for task in tasks
        if (
            task["module"],
            task["difficulty"],
            task["law_version"],
            task["system"]
        ) in pilot_configurations
    ]

    assert len(pilot_tasks) == 3

    print(f"Running {len(pilot_tasks)} pilot tasks.")

    run_benchmark(pilot_tasks)