# StemAgent: Self-Evolving AI Agent for Deep Research

## Overview

This project implements a **stem agent** — an AI system that starts with minimal assumptions and **evolves into a specialized agent** for a given task domain.

Instead of manually designing agents (prompts, tools, workflows), this system:

* Analyzes sample tasks
* Infers required skills and capabilities
* Generates an agent configuration
* Evaluates its performance
* Iteratively improves itself based on feedback

The goal is to move toward **self-adapting agents** rather than hand-crafted pipelines.

---
## Results
Final evaluation results on the test set are stored in:
1. test_results.txt
The file contains:
Average score across dataset
Normalized performance metrics

2. Individual test outputs are stored in test_eval json files.

---
## How to Run
1. Install dependencies

pip install -r requirements.txt

2. Set API key

export OPENAI_API_KEY=your_api_key

3. Run the pipeline

python evolving_stem_agent.py

4. What it does:
Loads dataset -> Generates / loads agent config -> Runs agent on test split -> Evaluates responses -> Saves results to test_evolving_stem_agent_eval_results.txt
---
## Key Idea

Inspired by biological stem cells:

> A stem agent doesn’t start specialized — it becomes specialized through feedback and iteration.

For a given task domain (in this case, **Deep Research**), the agent:

* Observes examples
* Infers how tasks are solved
* Builds its own architecture (prompt + reasoning)
* Improves through evaluation

---

## Architecture

The system is divided into two parts:

---

### 1. Task-Specific Modules (Plug-and-Play)

These define the problem:

* **`dataset.py`**
  `get_train_val_test_datasets()`
  → Provides input prompts for train, validation, and test splits

* **`evaluation.py`**
  `evaluate_response()`
  → Evaluates agent responses using task-specific metrics

---

### 2. Stem Agent (Fully Automated)

These components adapt to any task:

---

#### Task Analyzer

* Takes 5–10 sample questions
* Infers:

  * task type
  * required capabilities
  * failure modes
  * evaluation metrics
* Outputs: `task_description.json`

---

#### Agent Generator

* Converts task description → agent config
* Generates:

  * system prompt
  * execution plan
  * reasoning style
  * tools

---

#### Agent Runtime

* Executes queries using:

  * structured reasoning
  * optional tool usage (web search)
* Produces final answers

---

#### Optimizer (Core of Evolution)

* Runs agent on dataset samples
* Collects failures from evaluation
* Refines agent config iteratively

```
Agent → Evaluate → Extract Failures → Refine → Repeat
```

---

## Task Domain

**Deep Research**

**Why this domain:**

* Answers are verifiable
* Requires multi-step reasoning and synthesis
* Benefits heavily from:

  * structure
  * completeness
  * tool usage

---

## Dataset

**ScaleAI/researchrubrics**

Contains:

* Open-ended research prompts
* Detailed scoring rubrics

This enables **fine-grained evaluation**, unlike simple QA datasets.

---

## Evaluation

* Uses **LLM-as-a-judge**
* Each response is scored against multiple rubric criteria

Produces:

* Weighted total score
* Normalized score
* Detailed feedback

---

## Experiments

### Baseline

* Plain LLM (no tools, no specialization)

---

### Improved Versions

* Task-aware prompt (from analyzer)
* Agent with structured reasoning
* Agent with tool usage (web search)
* Self-evolving agent (optimizer loop)
