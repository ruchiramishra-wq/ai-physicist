import json
import pandas as pd

from run_benchmark import (
    generate_tasks,
    get_task_id,
    RESULTS_DIR
)

def generate_summary():

    tasks = generate_tasks()

    rows = []

    for question_number, task in enumerate(tasks, start=1):

        task_id = get_task_id(task)

        file_path = (
            RESULTS_DIR / "evaluations" / f"{task_id}.json"
        )

        record = {}

        if file_path.exists():

            with file_path.open("r", encoding="utf-8") as file:

                record = json.load(file)

        evaluation = record.get("evaluation", {})

        row = {
            "question_number": question_number,
            "task_id": task_id,
            "module": task["module"],
            "difficulty": task["difficulty"],
            "law_version": task["law_version"],
            "system": task["system"],
            "noise_level": task["noise_level"],
            "rmsle": evaluation.get("rmsle"),
            "accuracy": evaluation.get("exact_accuracy"),
            "status": record.get("status", "no_record"),
            "notebook_id": record.get("notebook_id"),
            "error": evaluation.get("error")
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = RESULTS_DIR / "evaluation_summary.csv"

    temporary_path = RESULTS_DIR / "evaluation_summary.tmp"

    df.to_csv(temporary_path, index=False)

    temporary_path.replace(output_path)

    return df