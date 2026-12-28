from observability import setup_tracing

tracer_provider = setup_tracing(
    project_name="student-debugging"
)

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from student import student_agent
from state import initialize_student_state

from run_benchmark import (
    prepare_task,
    get_task_id
)

task = {
    "module": "m1_coulomb_force",
    "difficulty": "medium",
    "law_version": "v1",
    "system": "vanilla_equation",
    "noise_level": 0.0
}

module, research_question = prepare_task(task)

initial_state = initialize_student_state(
    research_question=research_question,
    budget=10
)

initial_state["messages"] = [
    HumanMessage(content=research_question)
]

try:

    result = student_agent.invoke(
        initial_state,
        config={
            "recursion_limit": 8,
            "run_name": get_task_id(task),
            "metadata": {
                "module": task["module"],
                "difficulty": task["difficulty"],
                "law_version": task["law_version"],
                "system": task["system"]
            }
        }
    )

    print("\nFinal report:")
    print(result["final_report"])

except GraphRecursionError:

    print("\nDebugging step limit reached.")

finally:

    tracer_provider.force_flush()