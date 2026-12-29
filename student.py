from urllib import response

from langchain_ollama import ChatOllama

from langchain_core.messages import (
    SystemMessage,
    HumanMessage, ToolMessage
)

from langgraph.graph import StateGraph, START, END

from state import StudentState, initialize_student_state
from actions import student_tools, action_node

from instructions import student_prompt, student_context, adapt_newtonbench_prompt
from tools import EXPERIMENT_CONFIG, ACTIVE_MODULE

from evaluation import evaluate_student

model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    num_ctx=32768,
    num_predict=10000,
    reasoning=False
)

student_model = model.bind_tools(student_tools)

def ready_to_submit(state: StudentState) -> bool:

    research_complete = state["research_complete"]

    budget_exhausted = state["remaining_budget"] <= 0

    investigation_closed = (
        state["active_investigation_id"] is None
    )

    return (
        investigation_closed
        and (research_complete or budget_exhausted)
    )

def reasoning_node(state: StudentState) -> dict:

    context = student_context.format(
        budget=state["remaining_budget"],
        active_id=state["active_investigation_id"]
    )

    messages = [
        SystemMessage(
            content=student_prompt + "\n" + context
        ),
        *state["messages"]
    ]
    last_message = state["messages"][-1]

    if isinstance(last_message, ToolMessage):

        print("\n--- Tool response ---")
        print(last_message.content[:1000])

    if ready_to_submit(state):

        messages.append(
            HumanMessage(
                content=(
                    "Your investigation is complete. "
                    "Submit your final answer following the "
                    "original submission requirements."
                )
            )
        )

        response = model.invoke(messages)

    else:

        response = student_model.invoke(messages)
    
    print("\nCompletion reason:")
    print(response.response_metadata.get("done_reason"))

    print("\n--- Student response ---")
    print(response.content)

    print("\nRequested tools:")
    print(response.tool_calls)

    print("\nToken usage:")
    print(response.usage_metadata)

    return {
        "messages": [response]
    }

def route_action(state: StudentState):

    last_message = state["messages"][-1]

    if last_message.response_metadata.get("done_reason") == "length":
        raise RuntimeError("Model response was truncated.")

    if last_message.invalid_tool_calls:
        raise ValueError("Invalid tool call.")

    if len(last_message.tool_calls) > 1:
        raise ValueError("Multiple tool calls requested.")

    if last_message.tool_calls:
        return "actions"

    if not last_message.content.strip():
        raise RuntimeError("Student returned an empty response.")

    return "finalize"

def finalize_node(state: StudentState) -> dict:

    last_message = state["messages"][-1]

    return {
        "final_report": last_message.content
    }


builder = StateGraph(StudentState)

builder.add_node("reasoning", reasoning_node)

builder.add_node("actions", action_node)

builder.add_node("finalize", finalize_node)

builder.add_edge(START, "reasoning")

builder.add_conditional_edges(
    "reasoning",
    route_action,
    {
        "actions": "actions",
        "finalize": "finalize"
    }
)
builder.add_edge("actions", "reasoning")

builder.add_edge("finalize", END)

student_agent=builder.compile()

if __name__ == "__main__":

    original_prompt = ACTIVE_MODULE.get_task_prompt(
    system=EXPERIMENT_CONFIG["system"],
    is_code_assisted=False,
    noise_level=EXPERIMENT_CONFIG["noise_level"]
)

    research_question = adapt_newtonbench_prompt(original_prompt)
    initial_state = initialize_student_state(
        research_question=research_question,
        budget=2
    )

    initial_state["messages"] = [
        HumanMessage(content=research_question)
    ]   
    
    result = student_agent.invoke(
            initial_state,
            config={"recursion_limit": 24}
        )
    evaluation = evaluate_student(
    result,
    ACTIVE_MODULE,
    EXPERIMENT_CONFIG
)

    print("\n========== EVALUATION ==========")
    print(evaluation)

    print("\n========== FINAL REPORT ==========")
    print(result["final_report"])

    print("\nRemaining budget:")
    print(result["remaining_budget"])

    print("\nNumber of measurements:")
    print(len(result["experiments"]))

    print("\nNumber of analyses:")
    print(len(result["analyses"]))