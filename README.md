# AI Physicist

AI Physicist is an autonomous AI agent designed to discover physical laws through iterative experimentation and hypothesis testing. Given a research question and access to an experimental environment, the agent formulates hypotheses, designs appropriate experiments to test them, analyses results and through iterations of this process discovers the underlying physics laws. 

The agent architecture is inspired by scientific research practices. We integrate the agent's workflow with a lab notebook that the agent updates at every stage of the research process and can access at any point. Through the action layer we also enforce updating the notebook with hypothesis and plans before starting any experiment.  

The agent follows these steps:
1. **Plan**. The agent records its hypothesis, objective and intended procedure before collecting data. It can make a prediction or explicitly mark the investigation as exploratory.
2. **Measure**. It chooses what experiment to conduct (e.g. which variables to change, which to hold fixed, and which values to test). The system records the inputs and measurements automatically.
3. **Interpret**. The agent can run a calculation, revisit earlier evidence, or design a follow-up measurement. It writes down what it actually did, what it observed, and what it thinks the observations mean.
4. **Decide**. It can close an inconclusive investigation and open another, or submit a law as soon as it considers the evidence sufficient.

The agent has autonomy to decide which experiments to conduct, how to analyze the data and when to revise a hypothesis. We enforce an experimental budget constraint and require it to update the notebook with its hypothesis through the action layer. 

### Available tools
The agent is given access to the following tools. It has no internet access. 
| Tool | What the Student can do |
| - | - |
| `update_labnotebook` | Open an investigation with `record_plan`, add notes, and close it with `record_results`. |
| `run_experiment` | Send a batch of experimental configurations to the simulated apparatus and receive observations. |
| `analyse_results` | Write and run Python calculations with NumPy and SymPy in an isolated Docker container. |
| `read_notebook` | Retrieve an investigation by ID and optionally inspect the measurements and calculations behind it. |

### Agent Architecture

The agent is implemented through a LangGraph workflow consisting
of three primary nodes:

- **Reasoning node** — Processes the research question, conversation
  history, experimental observations, and remaining budget to
  determine the next action.
- **Action node** — Executes tool requests, enforces experimental
  constraints, and updates the agent's state.
- **Finalization node** — Records the agent's proposed physical law
  for independent evaluation.

A conditional routing function determines whether the agent should
execute a tool or finalize its submission. The agent's state consists of the research question, message history, remaining budget and ids to access its lab notebook entries. 

## Technical Architecture

| Component | Implementation |
| --- | --- |
| Language model | Qwen3.5-9B |
| Agent orchestration | LangGraph |
| Model serving | Ollama |
| Tool integration | LangChain |
| Numerical computation | NumPy |
| Symbolic computation | SymPy |
| Sandboxed code execution | Docker |
| Observability and tracing | Arize Phoenix |
| Evaluation framework | NewtonBench |
| LLM judge | GPT-4.1 via OpenRouter |

## Benchmark and Evaluation

The agent was evaluated on [NewtonBench](https://github.com/HKUST-KnowComp/NewtonBench), which is an interactive physics discovery benchmark comprising of 324 tasks across 12 physics domains. In NewtonBench, the agent is given access to an experimental environment where its goal is to conduct experiments and discover the underlying physics law. There are two different difficulty dimensions: 
- **Law complexity** — Easy, Medium, and Hard.
- **System complexity** — Vanilla Equation, Simple System, and Complex System.

### Experimental Configuration

| Parameter | Value |
| --- | --- |
| Model | Qwen3.5-9B |
| Thinking mode | Disabled |
| Temperature | 0 |
| Context window | 32,768 tokens |
| Maximum output tokens per invocation | 10,000 |
| Maximum experimental rounds per task | 10 |
| Maximum experimental inputs per round | 20 |
| LangGraph recursion limit | 100 |
| Measurement noise | 0 |

## Evaluation metrics 
The agent's submissions are evaluated using NewtonBench's evaluation framework.
- **Symbolic accuracy:** An LLM judge evaluates whether the submitted
  mathematical expression is symbolically equivalent to the ground-truth
  law, allowing for differences in numerical constants.

- **Root Mean Squared Logarithmic Error (RMSLE):** Measures the numerical
  agreement between the predicted and ground-truth values across test
  inputs. 

## Results
The agent successfully discovered the underlying physics law in 73 of the 324 NewtonBench tasks (22.5%).

| Setting           | Easy   | Medium | Hard   | Total      | Success rate |
|-------------------|-------:|-------:|-------:|-----------:|-------------:|
| Vanilla equation    | 30     | 23     | 15     | 68/108     | 63.0%        |
| Simple system     | 3      | 2      | 0      | 5/108      | 4.6%         |
| Complex system    | 0      | 0      | 0      | 0/108      | 0.0%         |
| **All settings**  | **33** | **25** | **15** | **73/324** | **22.5%**    |

### Execution Failures and Limitations

Of the 324 tasks, 224 completed evaluation, 96 encountered execution
failures, and four remained pending evaluation.

Among successfully completed evaluations, the agent achieved a
symbolic accuracy of 32.6% (73/224).

Observed failure modes included model output truncation, context
window exhaustion, graph recursion limits, and malformed tool calls.
These execution failures contributed to the difference between
overall accuracy and accuracy on completed evaluations.

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Docker
- Ollama
- An OpenRouter API key for symbolic evaluation
- An NVIDIA GPU is recommended for local inference

The benchmark was run on an Ubuntu 24.04 Google Cloud VM equipped
with an NVIDIA L4 GPU.

### 1. Clone the repositories

AI Physicist uses NewtonBench as an external experimental environment.
Clone both repositories into the home directory.

```bash
cd ~

git clone https://github.com/ruchiramishra-wq/ai-physicist.git
git clone https://github.com/HKUST-KnowComp/NewtonBench.git

cd ai-physicist
```

### 2. Create a Python virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Make NewtonBench available to the Python interpreter.

```bash
export PYTHONPATH="$HOME/NewtonBench:$PYTHONPATH"
```

### 3. Download the language model

Ensure Ollama is installed and running.

```bash
ollama pull qwen3.5:9b
```

Verify the installation.

```bash
ollama list
```

### 4. Build the Docker sandboxes

The project uses separate Docker images for mathematical analysis
and numerical evaluation of submitted laws.

Build the analysis sandbox.

```bash
docker build -t math-sandbox:1.0 ./sandbox
```

Build the evaluation sandbox using the NewtonBench repository as
the build context.

```bash
docker build -t evaluation-sandbox:1.0 \
    -f evaluator/Dockerfile \
    "$HOME/NewtonBench"
```

### 5. Configure the evaluation API key

The Student runs locally through Ollama. Symbolic evaluation uses
an external LLM judge through OpenRouter and incurs API charges.

```bash
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
```

### 6. Start Phoenix for tracing

```bash
docker run -d \
    --name phoenix \
    -p 127.0.0.1:6006:6006 \
    -p 127.0.0.1:4317:4317 \
    arizephoenix/phoenix
```

The tracing dashboard is available at http://localhost:6006.

### 7. Run the benchmark

```bash
python -u run_benchmark.py
```

### 8. Access the results

The benchmark saves individual evaluation records, laboratory
notebooks, and an aggregate CSV file.

```text
results/
└── student_baseline_v2/
    ├── evaluations/
    ├── notebooks/
    └── summary.csv
```
