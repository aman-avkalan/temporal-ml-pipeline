# Temporal ML Pipeline

This project demonstrates **how to build a small but correct Machine Learning pipeline using Temporal.io (Python SDK)**, following best practices for **deterministic workflows**, **activity isolation**, and **replay-safe orchestration**.

The goal is **not** to build a state-of-the-art ML model, but to clearly show **how ML pipelines should be structured on Temporal**.

---

## High-Level Idea

At a high level, this project does the following:

1. **Downloads a dataset at runtime** (dataset is *not* stored locally)
2. **Splits the data into training and testing sets**
3. **Trains a machine learning model**
4. **Evaluates the trained model on unseen data**
5. **Returns a final evaluation metric (accuracy)**

Temporal is responsible for:

* Orchestrating the steps in the correct order
* Retrying failed steps safely
* Making the pipeline restartable and observable

Machine Learning libraries (scikit-learn) are responsible for:

* Data processing
* Model training
* Model evaluation

---

## Project Structure

```
temporal_ml_pipeline/
│
├── activities.py      # All side effects & heavy computation
├── workflows.py       # Pure orchestration (training plan)
├── worker.py          # Hosts workflows + activities
└── run_workflow.py    # Starts a workflow execution
```

Each file has a **single, well-defined responsibility**.

---

## Core Design Principle

> **Workflows describe *what should happen*. Activities do the *actual work*.**

This separation is critical in Temporal.

---

## Workflow vs Activity (Conceptual View)

### Workflow (Upper Layer / Control Plane)

* Defines the ML *training plan*
* Decides **order of steps**
* Handles retries, failures, and restarts
* Must be **deterministic**

### Activities (Execution Layer / Data Plane)

* Perform real-world actions
* Can fail, retry, or take time
* Allowed to use:

  * Network (HTTP downloads)
  * Disk
  * ML libraries
  * Randomness

---

## Dataset Used

The pipeline downloads the dataset directly from the internet:

**Diabetes dataset (binary classification)**

```
https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv
```

Each row represents a patient.

### Label Column

* **Outcome**

  * `0` → No diabetes
  * `1` → Diabetes

---

## What the Model Does

### Problem Type

* **Binary classification**

### Model

* Logistic Regression (`scikit-learn`)

### Features

All columns except the label (`Outcome`):

* Pregnancies
* Glucose
* BloodPressure
* SkinThickness
* Insulin
* BMI
* DiabetesPedigreeFunction
* Age

### Prediction

The model predicts:

> **Whether a patient has diabetes (0 or 1)**

---

## How Training & Evaluation Work

### Train / Test Split

Performed inside an Activity:

* **80%** → Training data
* **20%** → Test data

```text
Train data → Model fitting
Test data  → Final evaluation only
```

### Evaluation Metric

* **Accuracy**

```text
Accuracy = Correct predictions / Total test samples
```

The workflow returns this final accuracy value.

---

## Data Contracts (Why Dataclasses Are Used)

Activities exchange data using **dataclasses**, not loose arguments.

Why?

* Strong typing
* Clear schemas
* Replay safety
* Easier versioning

Example:

```python
@dataclass
class EvalInput:
    model_bytes: bytes
    X_test: dict
    y_test: list
```

This ensures Temporal can safely serialize and replay activity inputs.

---

## Why Temporal Is Useful for ML Pipelines

Traditional ML scripts:

* Break if the process crashes
* Lose progress
* Hard to retry safely

Temporal-based ML pipelines:

* Resume from last successful step
* Retry only failed activities
* Track full execution history
* Support long-running training jobs

---

## Failure & Retry Behavior

* If an activity fails (e.g., network error, data issue):

  * Temporal retries it automatically
* If logic is wrong (e.g., missing label column):

  * Activity fails deterministically
  * Workflow must be fixed or restarted with a new ID

This makes failures **visible, debuggable, and safe**.

---

## ▶How to Run (Summary)

1. Start Temporal locally

```bash
temporal server start-dev
```

2. Start the worker

```bash
python worker.py
```

3. Start the workflow

```bash
python run_workflow.py
```

---

## What This Project Is Meant to Teach

* How to structure ML pipelines on Temporal
* Workflow vs Activity separation
* Deterministic orchestration
* Safe retries and restarts
* Clean ML execution patterns

---

## Natural Next Extensions

This structure easily extends to:

* Hyperparameter tuning (fan-out / fan-in)
* Multiple model comparison
* Cross-validation workflows
* Model artifact storage
* SciML / surrogate modeling pipelines

---

## Takeaway

This project shows the **upper-layer architecture** of a Temporal-powered ML system:

> Temporal controls *when and how* ML steps run.
> Activities control *what computation happens*.

This separation is the foundation for building **reliable, scalable ML systems**.
