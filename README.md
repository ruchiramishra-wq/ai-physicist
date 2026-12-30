# AI Physicist

This is an autonomous AI physicist. It is designed such that when given unseen data/experimental setups, it creates hypothesis, designs appropriate experiments to test them and through iterations of this process discovers the underlying physics laws. The agent is constructed such that it has access to a lab notebook that it is supposed to maintain and update at all stages. It has access to the experimental setup and numpy/sympy tools to analyze the experimental results. There is no general code or web access. 

The agent follows these steps:
1. **Plan**. The Student records its objective and intended procedure before collecting data. It can make a prediction or explicitly mark the investigation as exploratory.
2. **Measure**. It chooses what experiment to conduct (e.g. which variables to change, which to hold fixed, and which values to test). The system records the inputs and measurements automatically.
3. **Interpret**. The Student can run a calculation, revisit earlier evidence, or design a follow-up measurement. It writes down what it actually did, what it observed, and what it thinks the observations mean.
4. **Decide**. It can close an inconclusive investigation and open another, or submit a law as soon as it considers the evidence sufficient.

### Available tools

| Tool | What the Student can do |
| - | - |
| `update_labnotebook` | Open an investigation with `record_plan`, add notes, and close it with `record_results`. |
| `run_experiment` | Send a batch of experimental configurations to the simulated apparatus and receive observations. |
| `analyse_results` | Write and run Python calculations with NumPy and SymPy in an isolated Docker container. |
| `read_notebook` | Retrieve an investigation by ID and optionally inspect the measurements and calculations behind it. |


## Benchmark and Evaluation

The agent is tested on [NewtonBench](https://github.com/HKUST-KnowComp/NewtonBench), which is a physics discovery benchmark comprising 324 tasks across 12 physics domains. The results below are when the reasoning is turned off for the agent. 

## Details 

- **Model:** Qwen3.5-9B
- **Agent orchestration:** LangGraph
- **Model serving:** Ollama
- **Infrastructure:** Python, Google Cloud

## Results 
(ongoing)
