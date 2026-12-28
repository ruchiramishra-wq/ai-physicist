import re

from modules.common.prompts_base import (
    SYMBOLIC_EQUIVALENCE_JUDGE_PROMPT
)

from utils.call_llm_api import call_llm_api
import json

from tools import (
    run_in_docker,
    EVALUATION_IMAGE
)

from utils.vanilla_agent import _extract_final_law

from modules.common.evaluation import (
    extract_formula_from_function,
    calculate_exact_accuracy
)





def judge_with_explanation(llm_formula_str: str, gt_formula_str: str, param_description: str, judge_model_name: str = "nemotron-ultra", trial_info=None) -> tuple[bool,str|None]:
    """
    Use LLM to determine if two formulas are mathematically equivalent.
    Allows up to 3 retries if there is any error or if the answer cannot be matched.
    
    Args:
        llm_formula_str: String representation of LLM's formula
        gt_formula_str: String representation of ground truth formula
        param_description: String representation of the parameter descriptions
        judge_model_name: name of model as LLM judge
        trial_info: Optional trial information dictionary
        
    Returns:
        Tuple of (Boolean indicating if formulas are mathematically equivalent, Judge's explanation for the rating string or None)
    """
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            # Format the prompt with the two equations
            prompt = SYMBOLIC_EQUIVALENCE_JUDGE_PROMPT.format(
                equation1=gt_formula_str,
                equation2=llm_formula_str,
                param_description=param_description
            ) 

            messages = [{"role": "system", 'content': "detailed thinking on"}] if "nemotron" in judge_model_name else []
            messages.append({"role": "user", "content": prompt})
            response, reasoning_response, _ = call_llm_api(messages, model_name=judge_model_name, temperature=0.6, trial_info=trial_info)
            
            if response is None:
                print(f"[LLM Judge] Attempt {attempt}: No response received. Retrying...")
                continue
                
            # Parse the response to extract YES/NO from "Answer: YES/NO" format
            response_upper = response.strip().upper()
            
            # Look for "Answer:" followed by YES or NO
            answer_match = re.search(r'ANSWER:\s*(YES|NO)', response_upper)
            if answer_match:
                answer = answer_match.group(1)
                return answer == "YES",response
                         
            # Fallback: search for the last occurrence of YES or NO
            all_matches = re.findall(r'\b(YES|NO)\b', response_upper)
            if all_matches:
                last_answer = all_matches[-1]
                return last_answer == "YES", response
            else:
                print(f"[LLM Judge] Attempt {attempt}: Could not find 'Answer: YES/NO' in response. Retrying...")
                continue
        except Exception as e:
            print(f"[LLM Judge] Attempt {attempt}: Exception occurred: {e}. Retrying...")
            continue
    print(f"[LLM Judge] All {max_retries} attempts failed. Returning False.")
    return False, None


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

    equivalent, explanation = judge_with_explanation(
        llm_formula_str=submitted_law,
        gt_formula_str=ground_truth_formula,
        param_description=module.PARAM_DESCRIPTION,
        judge_model_name=judge_model
    )

    exact_accuracy = calculate_exact_accuracy(equivalent)

    return {
        "symbolic_equivalent": equivalent,
        "explanation": explanation,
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