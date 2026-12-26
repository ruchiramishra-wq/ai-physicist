from typing import TypedDict, Annotated
from operator import add

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

def merge_records(existing: dict, new: dict) -> dict:

    if existing.keys() & new.keys():
        raise ValueError("Record ID already exists")

    return {**existing, **new}

def update_notebook(
    existing: dict,
    new: dict
) -> dict:

    updated = existing.copy()

    for investigation_id, changes in new.items():

        if investigation_id not in updated:
            updated[investigation_id] = changes

        else:
            entry = updated[investigation_id].copy()

            protected_fields = {
                "investigation_id",
                "created_at",
                "objective",
                "hypothesis",
                "prediction",
                "planned_procedure"
            }

            if protected_fields & changes.keys():
                raise ValueError(
                    "Original experimental plan cannot be modified"
                )

            for key, value in changes.items():

                if key in {"experiment_ids", "analysis_ids", "notes"}:
                    entry[key] = entry.get(key, []) + value

                else:
                    entry[key] = value

            updated[investigation_id] = entry

    return updated

class StudentState(TypedDict):

    # Research objective
    research_question: str

    # Conversation history
    messages: Annotated[list[AnyMessage], add_messages]

    # Scientific notebook
    notebook: Annotated[dict[str, dict], update_notebook]
    active_investigation_id: str | None

    # Raw scientific evidence
    experiments: Annotated[dict[str, dict], merge_records]
    analyses: Annotated[dict[str, dict], merge_records]

    # Resource management
    remaining_budget: int

    # Final scientific report
    final_report: str | None

    research_complete: bool

def initialize_student_state(
    research_question: str,
    budget: int = 10
) -> StudentState:

    return {
        "research_question": research_question,
        "messages": [],
        "notebook": {},
        "active_investigation_id": None,
        "experiments": {},
        "analyses": {},
        "remaining_budget": budget,
        "final_report": None,
        "research_complete": False
    }

