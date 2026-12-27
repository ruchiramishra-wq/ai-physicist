import json

from tools import (
    run_in_docker,
    EVALUATION_IMAGE
)

from utils.vanilla_agent import _extract_final_law

from modules.common.evaluation import (
    extract_formula_from_function,
    llm_symbolic_equivalence_judge,
    calculate_exact_accuracy
)

def evaluate_numerically(
    submitted_law: str,
    module,
    config: dict
) -> dict:

    job = {
        "module": module.__name__,
        "submitted_law": submitted_law,
        "difficulty": config["difficulty"],
        "law_version": config["law_version"]
    }

    python_code = f"job = {job!r}\n" + """
import importlib
import json
import math

module = importlib.import_module(job["module"])

evaluation = module.evaluate_law(
    llm_function_str=job["submitted_law"],
    param_description=module.PARAM_DESCRIPTION,
    difficulty=job["difficulty"],
    law_version=job["law_version"]
)

rmsle = evaluation["rmsle"]

print(json.dumps({
    "rmsle": rmsle if math.isfinite(rmsle) else None,
    "error": evaluation["error"]
}))
"""

    output = run_in_docker(
        python_code,
        EVALUATION_IMAGE
    )

    try:
        return json.loads(output)

    except json.JSONDecodeError:
        raise RuntimeError(
            f"Numerical evaluation failed: {output}"
        )

def evaluate_symbolically(
    submitted_law: str,
    module,
    config: dict,
    judge_model: str = "gpt41"
) -> dict:

    ground_truth_law, _ = module.laws.get_ground_truth_law(
        difficulty=config["difficulty"],
        law_version=config["law_version"]
    )

    ground_truth_formula = extract_formula_from_function(
        ground_truth_law
    )

    equivalent = llm_symbolic_equivalence_judge(
        llm_formula_str=submitted_law,
        gt_formula_str=ground_truth_formula,
        param_description=module.PARAM_DESCRIPTION,
        judge_model_name=judge_model
    )

    exact_accuracy = calculate_exact_accuracy(equivalent)

    return {
        "symbolic_equivalent": equivalent,
        "exact_accuracy": exact_accuracy
    }

def evaluate_student(
    result: dict,
    module,
    config: dict,
    judge_model: str = "gpt41"
) -> dict:

    final_report = result["final_report"]

    success, submitted_law = _extract_final_law(
        final_report or "",
        module.FUNCTION_SIGNATURE
    )

    if not success:
        return {
            "submitted_law": None,
            "rmsle": None,
            "symbolic_equivalent": False,
            "exact_accuracy": 0.0,
            "error": "No valid final law submitted."
        }

    numerical_result = evaluate_numerically(
        submitted_law,
        module,
        config
    )

    symbolic_result = evaluate_symbolically(
        submitted_law,
        module,
        config,
        judge_model
    )

    return {
        "submitted_law": submitted_law,
        **numerical_result,
        **symbolic_result
    }