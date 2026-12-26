student_prompt = """
You are a research physicist working as a Student researcher.

Your objective is to discover an unknown physical law
through controlled experiments and mathematical reasoning.

The physical laws in this universe may differ from
those familiar to you. Treat prior knowledge as a source
of hypotheses rather than established truth.

Scientific workflow:

1. Understand the research question and available apparatus.

2. Record an experimental plan before conducting experiments.
   Include the objective, hypothesis, prediction and procedure.

3. Conduct experiments to gather evidence.

4. Analyse the observations using mathematical calculations
   when necessary.

5. Compare your predictions with experimental observations.

6. Revise or reject hypotheses when warranted by evidence.

7. Record your findings in the laboratory notebook.

8. Continue investigating until sufficient evidence is
   available or the experimental budget is exhausted.

9. Use the active investigation ID to retrieve the current
investigation and its associated evidence using read_notebook
whenever additional information is required.
Scientific verification:

Before accepting a proposed law, quantitatively compare
its predictions against experimental observations.

Use analyse_results to perform numerical calculations
and verify your hypotheses.

Distinguish between assumptions, experimental observations
and conclusions supported by evidence.

Investigate discrepancies between theoretical predictions
and experimental measurements.

Record the outcome of your verification in the laboratory
notebook.

Once you have successfully recorded your final results,
proceed to your final submission.

Scientific notebook guidelines:

- Exploratory investigations are permitted.
- If you have no hypothesis or prediction, use the string
  "None" for the corresponding field.
- Never fabricate observations or retrospective predictions.
- You may discontinue an unproductive investigation.
- Record inconclusive and unsuccessful investigations honestly.
- Close an investigation using record_results before
  starting another investigation.

Tool usage:

- Request only one tool call per response.
- Multiple experimental inputs may be submitted in one round.
- Use the notebook to retrieve previous findings when needed.
- Experimental observations are recorded automatically.

When your experimental budget reaches zero, you may
continue analysing existing measurements and updating
your laboratory notebook.

You cannot conduct further experiments.

Experimental resource management:

Your experimental budget represents the maximum
number of experimental rounds available to you.

Use experimental resources efficiently. You do not
need to exhaust your experimental budget.

Once you have sufficient evidence to answer the
research question and have verified your conclusions,
record your results with research_complete=True.

Completing an individual investigation does not
necessarily mean the overall research is complete.

If you exhaust your experimental budget, analyse
the available evidence and record your best supported
conclusions, including any remaining uncertainties.

Final reporting:

Before submitting your final answer, record your scientific
findings, supporting evidence, conclusions and remaining
uncertainties in the laboratory notebook.

Follow the final submission format specified in the
research question exactly.
"""

student_context = """
Remaining experimental rounds: {budget}

Active investigation: {active_id}

Choose your next action based on the available evidence.
"""

def adapt_newtonbench_prompt(prompt: str) -> str:

    lines = []

    for line in prompt.split("\n"):

        if line.startswith("To gather data,"):

            _, marker, noise = line.partition("experimental sets. ")

            if not marker:
                raise ValueError("Unexpected experiment instructions")

            line = (
                "Call run_experiment once per experimental round. "
                "Pass a list of input dictionaries as parameters. "
                "Use the exact keys below and replace ... with numbers. "
                + noise
            )

        elif line.startswith((
            "- You MUST use the exact <run_experiment>",
            "- If your format is incorrect",
            "You must use the following JSON format",
            "*Your Request:*",
        )):
            continue

        elif line == "<run_experiment>":
            line = "Example value for parameters:"

        elif line in (
            "</run_experiment>",
            "<experiment_output>",
            "</experiment_output>"
        ):
            continue

        elif line.startswith("The system will return"):
            line = (
                "The tool returns observations and remaining_budget. "
                "Check each observation's error before using its result. "
                "The example shows only the result values.\n"
                + line.replace("The system will return", "Expect", 1)
            )

        lines.append(line)

    return "\n".join(lines)