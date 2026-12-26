import json
import math

from datetime import datetime, timezone
from uuid import uuid4

from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

from langgraph.types import Command
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolRuntime

from tools import (
    execute_experiment,
    execute_analysis,
    update_labnotebook,
    read_notebook
)

def action_response(
    runtime: ToolRuntime,
    content: str,
    **updates
) -> Command:

    return Command(
        update={
            **updates,
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=runtime.tool_call_id
                )
            ]
        }
    )

MAX_INPUTS_PER_ROUND = 20

ALLOWED_INPUTS = {
    "mass1",
    "mass2",
    "distance"
}

@tool
def run_experiment(
    parameters: list[dict[str, float]],
    runtime: ToolRuntime
) -> Command:
    """
    Conduct one or more experimental measurements.

    Provide a list of dictionaries containing the
    experimental parameters specified by the apparatus.

    A maximum of 20 measurements can be requested
    in a single experimental round.

    An active investigation is required.
    """

    state = runtime.state

    active_id = state["active_investigation_id"]
    budget = state["remaining_budget"]
    
    # Check whether an experimental plan exists

    if active_id is None:
        return action_response(
            runtime,
            "Record an experimental plan first."
        )

    # Check the experimental budget

    if budget <= 0:
        return action_response(
            runtime,
            "Experimental budget exhausted."
        )

    # Validate the number of inputs

    if not 1 <= len(parameters) <= MAX_INPUTS_PER_ROUND:
        return action_response(
            runtime,
            "Provide between 1 and 20 experimental inputs."
        )

    # Validate every input before executing the batch

    for point in parameters:

        if set(point) != ALLOWED_INPUTS:
            return action_response(
                runtime,
                "Invalid experimental parameters."
            )

        if not all(
            math.isfinite(value) 
            for value in point.values()
        ):
            return action_response(
                runtime,
                "Provide finite numerical values."
            )

    # Prepare storage for experimental records

    records = {}
    observations = []

    round_id = "R-" + uuid4().hex[:12]

    # Execute the experiments

    for point in parameters:

        experiment_id = "E-" + uuid4().hex[:12]

        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            result = execute_experiment(point)

            result = float(result)

            if not math.isfinite(result):
                raise ValueError("Invalid measurement")

            error = None

        except Exception:
            result = None
            error = "Measurement failed."

        records[experiment_id] = {
            "investigation_id": active_id,
            "round_id": round_id,
            "timestamp": timestamp,
            "parameters": point,
            "result": result,
            "error": error
        }

        observations.append({
            "experiment_id": experiment_id,
            "parameters": point,
            "result": result,
            "error": error
        })

    # Update the agent's state

    return action_response(
        runtime,
        json.dumps({
            "observations": observations,
            "remaining_budget": budget - 1
        }),

        experiments=records,

        notebook={
            active_id: {
                "experiment_ids": list(records.keys())
            }
        },

        remaining_budget=budget - 1
    )

@tool
def analyse_results(
    code: str,
    runtime: ToolRuntime,
    experiment_ids: list[str] | None = None
) -> Command:
    """
    Perform mathematical and computational analysis
    using Python.

    NumPy and SymPy are available as np and sp.

    Use print() to display results.
    Each execution has a 10-second time limit.

    Args:
        code: Python code to execute.
        experiment_ids: Experimental records used
            in the analysis, if applicable.
    """

    state = runtime.state

    active_id = state["active_investigation_id"]

    if active_id is None:
        return action_response(
            runtime,
            "Record an experimental plan first."
        )

    experiment_ids = experiment_ids or []

    # Validate references to experimental evidence

    for exp_id in experiment_ids:

        if exp_id not in state["experiments"]:
            return action_response(
                runtime,
                f"Unknown experiment ID: {exp_id}"
            )

    analysis_id = "A-" + uuid4().hex[:12]

    timestamp = datetime.now(timezone.utc).isoformat()

    # Execute the existing Docker analysis tool

    try:
        result = execute_analysis(code)

    except Exception:
        result = "Analysis could not be executed."

    # Create the computational record

    record = {
        "investigation_id": active_id,
        "timestamp": timestamp,
        "code": code,
        "experiment_ids": experiment_ids,
        "result": result
    }

    # Update the agent's state

    return action_response(
        runtime,

        json.dumps({
            "analysis_id": analysis_id,
            "result": result
        }),

        analyses={
            analysis_id: record
        },

        notebook={
            active_id: {
                "analysis_ids": [analysis_id]
            }
        }
    )

student_tools = [
    run_experiment,
    analyse_results,
    update_labnotebook,
    read_notebook
]

action_node = ToolNode(student_tools)

