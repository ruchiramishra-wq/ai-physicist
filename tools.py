from langchain_core.tools import tool
import importlib
from typing import Literal
import subprocess
import tempfile
from threading import Timer
from pydantic import BaseModel, Field
from datetime import datetime, timezone
from uuid import uuid4
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolRuntime
from langgraph.types import Command

ACTIVE_MODULE = None

EXPERIMENT_CONFIG = {}


def configure_experiment(task: dict):

    global ACTIVE_MODULE

    ACTIVE_MODULE = importlib.import_module(
        f"modules.{task['module']}"
    )

    EXPERIMENT_CONFIG.clear()

    EXPERIMENT_CONFIG.update({
        "difficulty": task["difficulty"],
        "law_version": task["law_version"],
        "system": task["system"],
        "noise_level": task["noise_level"]
    })

    return ACTIVE_MODULE

def execute_experiment(parameters: dict):
    """
    Conduct an experiment using the available apparatus.

    Args:
        parameters: Experimental inputs as specified
                    in the problem statement.

    Returns:
        Experimental observations.
    """

    if parameters.keys() & EXPERIMENT_CONFIG.keys():
        raise ValueError("Invalid experimental parameters")

    return ACTIVE_MODULE.run_experiment_for_module(
        **parameters,
        **EXPERIMENT_CONFIG
    )

DOCKER_IMAGE = "math-sandbox:1.0"
EVALUATION_IMAGE = "evaluation-sandbox:1.0"

TIMEOUT = 10
MAX_OUTPUT = 4096
DOCKER_OPTIONS = [
    "--network", "none",
    "--memory", "512m",
    "--cpus", "1",
    "--pids-limit", "64",
    "--read-only",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--log-driver", "none",
    "--pull", "never"
]


def execute_analysis(code: str) -> str:
    """
    Perform mathematical and computational analysis using Python.

    NumPy is available as np.
    SymPy is available as sp.

    Use print() to display results.
    Variables do not persist between calls.
    Execution time is limited to 10 seconds.

    Args:
        code: Python code to execute.

    Returns:
        Printed results or a calculation error.
    """

    python_code = "import numpy as np\nimport sympy as sp\n" + code

    return run_in_docker(python_code, DOCKER_IMAGE)


def run_in_docker(python_code: str, image: str) -> str:

    container = subprocess.run(
        ["docker", "create", "-i", *DOCKER_OPTIONS, image],
        capture_output=True,
        text=True,
        check=True,
        timeout=15
    )
    container_id = container.stdout.strip()

    try:
        with tempfile.TemporaryFile() as source:

            source.write(python_code.encode())
            source.seek(0)

            with subprocess.Popen(
                ["docker", "start", "-ai", container_id],
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT
            ) as process:

                timer = Timer(TIMEOUT, process.kill)
                timer.start()

                try:
                    output = process.stdout.read(MAX_OUTPUT + 1)

                    if len(output) > MAX_OUTPUT:
                        process.kill()
                        return "Output too large. Print a smaller result."

                    return_code = process.wait()

                finally:
                    timer.cancel()

                if return_code == -9:
                    return "Execution timed out."

                result = output.decode(errors="replace").strip()

                if return_code != 0:
                    return f"Execution error: {result}"

                return result or "No output. Use print()."

    finally:
        subprocess.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True,
            check=True,
            timeout=10
        )
class NotebookEntry(BaseModel):

    investigation_id: str
    created_at: str

    # Experimental plan
    objective: str
    hypothesis: str
    prediction: str
    planned_procedure: str

    # Experimental evidence
    experiment_ids: list[str] = Field(default_factory=list)
    analysis_ids: list[str] = Field(default_factory=list)

    # Experimental results
    actual_procedure: str | None = None
    observations: str | None = None
    interpretation: str | None = None
    conclusion: str | None = None
    next_steps: str | None = None

    # Additional information
    notes: list[dict] = Field(default_factory=list)
    status: str = "ongoing"
    completed_at: str | None = None
@tool
def update_labnotebook(
    action: Literal[
        "record_plan",
        "record_results",
        "add_note"
    ],
    runtime: ToolRuntime,
    objective: str | None = None,
    hypothesis: str | None = None,
    prediction: str | None = None,
    planned_procedure: str | None = None,
    actual_procedure: str | None = None,
    observations: str | None = None,
    interpretation: str | None = None,
    conclusion: str | None = None,
    next_steps: str | None = None,
    research_complete: bool = False,
    note: str | None = None
) -> Command:
    """
    Maintain a scientific laboratory notebook.

    Available actions:

    record_plan:
        Start a new investigation by providing an objective,
        hypothesis, prediction and planned_procedure.

    record_results:
        Complete the current investigation by providing
        actual_procedure, observations, interpretation,
        conclusion and next_steps. 

        Set research_complete=True if the collected
        evidence and analysis are sufficient to answer
        the overall research question.

    add_note:
        Add an intermediate scientific observation or
        comment using the note argument.

    Only one investigation may be active at a time.
    """

    state = runtime.state

    active_id = state["active_investigation_id"]

    timestamp = datetime.now(timezone.utc).isoformat()

    def respond(message: str, **updates) -> Command:

        return Command(
            update={
                **updates,
                "messages": [
                    ToolMessage(
                        content=message,
                        tool_call_id=runtime.tool_call_id
                    )
                ]
            }
        )       
    if action == "record_plan":

        if active_id is not None:
            return respond(
                "Complete the current investigation first."
            )

        required = [
            objective,
            hypothesis,
            prediction,
            planned_procedure
        ]

        if not all(value and value.strip() for value in required):
            return respond(
                "Provide objective, hypothesis, prediction "
                "and planned_procedure."
            )

        investigation_id = "P-" + uuid4().hex[:12]

        entry = NotebookEntry(
            investigation_id=investigation_id,
            created_at=timestamp,
            objective=objective,
            hypothesis=hypothesis,
            prediction=prediction,
            planned_procedure=planned_procedure
        )

        return respond(
            f"Investigation {investigation_id} started.",
            notebook={
                investigation_id: entry.model_dump()
            },
            active_investigation_id=investigation_id
        )    
        
    if active_id is None:
        return respond(
            "Record an experimental plan first."
        )

    if action == "record_results":

        required = [
            actual_procedure,
            observations,
            interpretation,
            conclusion,
            next_steps
        ]

        if not all(value and value.strip() for value in required):
            return respond(
                "Provide actual_procedure, observations, "
                "interpretation, conclusion and next_steps."
            )

        changes = {
            "actual_procedure": actual_procedure,
            "observations": observations,
            "interpretation": interpretation,
            "conclusion": conclusion,
            "next_steps": next_steps,
            "completed_at": timestamp,
            "status": "completed"
        }

        return respond(
            f"Investigation {active_id} completed.",
            notebook={
                active_id: changes
            },
            active_investigation_id=None,
            research_complete=research_complete
        )
    if action == "add_note":

        if not note or not note.strip():
            return respond("Provide a note.")

        new_note = {
            "timestamp": timestamp,
            "content": note
        }

        return respond(
            f"Note added to investigation {active_id}.",
            notebook={
                active_id: {
                    "notes": [new_note]
                }
            }
        )

    return respond("Invalid notebook action.")

@tool
def read_notebook(
    runtime: ToolRuntime,
    investigation_id: str | None = None,
    include_evidence: bool = False
) -> dict:
    """
    Retrieve information from the scientific laboratory notebook.

    If no investigation ID is provided, return a summary
    of all investigations.

    If an investigation ID is provided, return the
    corresponding notebook entry.

    Set include_evidence to True to retrieve the associated
    experimental measurements and computational analyses.

    Args:
        investigation_id: ID of the investigation to retrieve.
        include_evidence: Whether to include raw evidence.
    """

    state = runtime.state

    notebook = state["notebook"]

    if not notebook:
        return {"message": "The notebook is empty."}

    # Case 1: Retrieve a summary of all investigations

    if investigation_id is None:

        summaries = {}

        for entry_id, entry in notebook.items():

            summaries[entry_id] = {
                "objective": entry["objective"],
                "hypothesis": entry["hypothesis"],
                "status": entry["status"],
                "conclusion": entry["conclusion"]
            }

        return summaries

    # Check whether the requested investigation exists

    if investigation_id not in notebook:
        return {"error": "Investigation ID not found."}

    entry = notebook[investigation_id]

    # Case 2: Retrieve a complete notebook entry

    if not include_evidence:
        return entry

    # Case 3: Retrieve the notebook entry and its evidence

    experiments = {
        exp_id: state["experiments"][exp_id]
        for exp_id in entry["experiment_ids"]
    }

    analyses = {
        analysis_id: state["analyses"][analysis_id]
        for analysis_id in entry["analysis_ids"]
    }

    return {
        "notebook_entry": entry,
        "experiments": experiments,
        "analyses": analyses
    }