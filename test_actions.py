from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage

from state import StudentState, initialize_student_state
from actions import action_node

from uuid import uuid4
from pprint import pprint
import math
import json

builder = StateGraph(StudentState)

builder.add_node("actions", action_node)

builder.add_edge(START, "actions")
builder.add_edge("actions", END)

graph = builder.compile()

def simulate_action(state, tool_name, arguments):

    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": arguments,
                "id": str(uuid4()),
                "type": "tool_call"
            }
        ]
    )

    state["messages"].append(message)

    updated_state = graph.invoke(state)

    return updated_state

state = initialize_student_state(
    research_question="Discover the underlying physical law.",
    budget=10
)

pprint(state)

message = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "update_labnotebook",
            "args": {
                "action": "record_plan",
                "objective": "Investigate dependence on distance.",
                "hypothesis": "None",
                "prediction": "None",
                "planned_procedure": (
                    "Vary distance while keeping both masses fixed."
                )
            },
            "id": str(uuid4()),
            "type": "tool_call"
        }
    ]
)


state = simulate_action(state, "update_labnotebook", {
    "action": "record_plan",
    "objective": "Investigate dependence on distance.",
    "hypothesis": "None",
    "prediction": "None",
    "planned_procedure": (
        "Vary distance while keeping both masses fixed."
    )
})

assert state["active_investigation_id"] is not None
assert len(state["notebook"]) == 1
assert state["remaining_budget"] == 10

print("Test 1 passed: Experimental plan recorded")

state = simulate_action(
    state,
    "run_experiment",
    {
        "parameters": [
            {
                "mass1": 1000,
                "mass2": 2000,
                "distance": 1
            },
            {
                "mass1": 1000,
                "mass2": 2000,
                "distance": 2
            },
            {
                "mass1": 1000,
                "mass2": 2000,
                "distance": 4
            }
        ]
    }
)

print("\nExperimental observations:")
pprint(state["experiments"])

print("\nUpdated notebook:")
pprint(state["notebook"])

print("\nRemaining budget:")
print(state["remaining_budget"])

assert len(state["experiments"]) == 3
assert state["remaining_budget"] == 9

active_id = state["active_investigation_id"]

entry = state["notebook"][active_id]

assert len(entry["experiment_ids"]) == 3

for experiment in state["experiments"].values():
    assert experiment["error"] is None
    assert experiment["result"] is not None
    assert experiment["investigation_id"] == active_id

print("Test 2 passed: Experiments executed and recorded")

print("\nTool response received by the Student:")

pprint(state["messages"][-1].content)

experiment_ids = state["notebook"][active_id]["experiment_ids"]

forces = [
    state["experiments"][exp_id]["result"]
    for exp_id in experiment_ids
]

print("\nMeasured forces:")
print(forces)

analysis_code = f"""
forces = np.array({forces})
print(np.mean(forces))
"""
state = simulate_action(
    state,
    "analyse_results",
    {
        "code": analysis_code,
        "experiment_ids": experiment_ids
    }
)

print("\nComputational analyses:")
pprint(state["analyses"])

entry = state["notebook"][active_id]

assert len(state["analyses"]) == 1
assert len(entry["analysis_ids"]) == 1
assert state["remaining_budget"] == 9

analysis_id = entry["analysis_ids"][0]

analysis = state["analyses"][analysis_id]

assert analysis["experiment_ids"] == experiment_ids
assert analysis["investigation_id"] == active_id

assert math.isclose(
    float(analysis["result"]),
    sum(forces) / len(forces)
)

print("Test 3 passed: Computational analysis executed and recorded")
state = simulate_action(
    state,
    "update_labnotebook",
    {
        "action": "record_results",

        "actual_procedure": (
            "Varied distance from 1 to 2 to 4 "
            "while keeping both masses fixed."
        ),

        "observations": (
            "Measured force decreased as distance increased."
        ),

        "interpretation": (
            "The measurements indicate a dependence on distance."
        ),

        "conclusion": (
            "The precise functional dependence remains undetermined."
        ),

        "next_steps": (
            "Investigate the mathematical relationship "
            "between force and distance."
        )
    }
)
entry = state["notebook"][active_id]

print("\nCompleted notebook entry:")
pprint(entry)

assert entry["status"] == "completed"
assert entry["completed_at"] is not None
assert entry["conclusion"] is not None

assert entry["hypothesis"] == "None"
assert entry["prediction"] == "None"

assert len(entry["experiment_ids"]) == 3
assert len(entry["analysis_ids"]) == 1

assert state["active_investigation_id"] is None

print("Test 4 passed: Investigation completed successfully")
state = simulate_action(
    state,
    "read_notebook",
    {
        "investigation_id": active_id,
        "include_evidence": True
    }
)

response = state["messages"][-1].content

retrieved_data = json.loads(response)

print("\nRetrieved investigation:")
pprint(retrieved_data)

assert retrieved_data["notebook_entry"] == entry

assert len(retrieved_data["experiments"]) == 3
assert len(retrieved_data["analyses"]) == 1

assert retrieved_data["experiments"] == state["experiments"]
assert retrieved_data["analyses"] == state["analyses"]

assert state["remaining_budget"] == 9

print("Test 5 passed: Scientific memory retrieved successfully")


print("\nBefore Test 6:")
print("Active ID:", repr(state["active_investigation_id"]))
print("Budget:", state["remaining_budget"])
state = simulate_action(
    state,
    "run_experiment",
    {
        "parameters": [
            {
                "mass1": 1000,
                "mass2": 2000,
                "distance": 8
            }
        ]
    }
)

print("\nRejected action:")
print(state["messages"][-1].content)

assert state["remaining_budget"] == 9
assert len(state["experiments"]) == 3

assert "plan" in state["messages"][-1].content.lower()

print("Test 6 passed: Experimental protocol enforced")