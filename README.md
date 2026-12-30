# AI Physicist

An AI researcher system for autonomous scientific discovery using open-weight language model and experimental simulations.

## Objective

Investigate whether collaboration between specialized AI agents improves scientific reasoning, experimental design, and the discovery of physical laws compared to single-agent systems.

## Agent Architecture

- **Student:** Designs experiments, analyzes observations, and formulates hypotheses.
- **Postdoc:** Independently investigates and validates hypotheses.
- **Advisor:** Coordinates agents, allocates computational resources, and evaluates conclusions.

## Benchmark and Evaluation

The system uses [NewtonBench](https://github.com/HKUST-KnowComp/NewtonBench), a scientific discovery benchmark comprising 324 tasks across 12 physics domains.

The planned experiments compare single-agent and multi-agent architectures, as well as performance before and after supervised fine-tuning, using:

- Symbolic accuracy and predictive error
- Experimental efficiency
- Token consumption and execution time
- Computational cost

## Tech Stack

- **Model:** Qwen3.5-9B
- **Agent orchestration:** LangGraph
- **Model serving:** Ollama
- **Infrastructure:** Python, Google Cloud

## Project Status

Work in progress — developing and evaluating the single-agent baseline before integrating the multi-agent architecture.
