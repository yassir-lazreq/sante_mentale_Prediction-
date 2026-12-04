# 🧠 Student Mental Health Risk Prediction

## Overview

Multi-class classification on a 2,000-row, 17-column simulated student survey dataset, with documented schema, missing-value handling, and an explicit ethical-use disclaimer.

> A structured, multi-feature classification dataset for predicting mental health risk levels among university students.

---

## 📋 Problem Statement

### Context
University students face a confluence of stressors — academic pressure, financial strain, social isolation, irregular sleep, and lifestyle disruptions — that place them at disproportionately high risk for mental health challenges. Despite growing awareness, early identification of support needs remains difficult due to the multifactorial nature of mental wellbeing.

### Objective
Build a machine learning model that predicts the **mental health risk level** (Low / Medium / High) of a university student based on behavioral, academic, lifestyle, and psychosocial features collected through a simulated student survey.

### Why It Matters
Mental health conditions affect approximately **1 in 3 university students** globally, yet most go undetected until they reach a crisis point. This educational prototype is intended to study associations in simulated survey data. It is not a clinical diagnostic or screening system and must not be used to make disciplinary, selection, exclusion, or official individual-support decisions.

---

## 📁 Dataset Overview

| Property | Value |
|---|---|
| Rows | 2,000 |
| Columns | 17 (16 features + 1 target) |
| Task Type | Multi-class Classification |
| Target Variable | `Mental_Health_Risk` (Low / Medium / High) |
| Missing Values | Yes (~3–5% in selected columns) |

---

## 🗂️ Column Documentation

| Column | Data Type | Description | Example Values |
|---|---|---|---|
| `Student_ID` | string | Unique student identifier | STU0001 |
| `Age` | integer | Student age in years | 18–30 |
| `Gender` | categorical | Student gender identity | Male, Female, Non-binary |
| `Year_of_Study` | integer | Current academic year | 1–5 |
| `Sleep_Hours` | float | Average nightly sleep (hours) | 3.5–9.5 |
| `Study_Hours_Per_Week` | float | Self-reported study hours per week | 5–55 |
| `GPA` | float | Current cumulative GPA (4.0 scale) | 1.5–4.0 |
| `Social_Media_Hours` | float | Average daily social media usage (hours) | 0.5–10.0 |
| `Screen_Time_Hours` | float | Total daily screen time (hours) | 1.0–14.0 |
| `Physical_Activity` | categorical | Weekly exercise frequency level | Low, Moderate, High |
| `Financial_Stress` | float | Self-rated financial stress (1–10 scale) | 1.0–10.0 |
| `Family_Support` | float | Perceived family support level (1–10) | 1.0–10.0 |
| `Attendance_Rate` | float | Class attendance percentage | 30–100 |
| `Part_Time_Job` | binary | Whether student holds a part-time job | Yes, No |
| `Diet_Quality` | categorical | Self-reported diet quality | Poor, Average, Good |
| `Previous_Mental_Health_History` | binary | Prior diagnosed mental health condition | Yes, No |
| `Mental_Health_Risk` | categorical | **TARGET** — predicted risk level | Low, Medium, High |

## 📁 Project Structure

```text
data/raw/       Raw CSV datasets
notebooks/      Exploratory analysis notebooks
src/            Reusable data and modeling code
models/         Trained model artifacts
app/            Application code
dags/           Airflow orchestration definitions
```

The primary dataset is stored at `data/raw/student_mental_health.csv`.

## Airflow pipeline

The `mental_health_training` DAG runs weekly and orchestrates:

1. `prepare_data`: validates the input dataset and target.
2. `preprocess_data`: fits the preprocessing pipeline on the training split only.
3. `train_model`: tunes and saves the complete model pipeline.
4. `evaluate_model`: writes test metrics and the confusion matrix.

Start Airflow locally with:

```powershell
docker compose up -d
```

Open `http://localhost:8080`, enable `mental_health_training`, and use **Trigger DAG** for an immediate run. Airflow provides task logs, retries, failed-task states, and run history in the DAG and task views.

## Errors and limitations

The test confusion matrix shows that the Medium class is the most difficult
class to separate from Low and High. The reported metrics describe this
dataset and split only; they do not establish clinical validity or
generalization to another institution or population.

Limitations include self-reported and simulated survey values, ambiguous
definitions for some time fields, missing values, possible measurement bias,
and the absence of clinical outcome validation. Predictions are therefore
educational demonstrations of a classification pipeline, not recommendations
about individual students.

The model must never be used for clinical diagnosis, clinical screening,
disciplinary action, student selection or exclusion, official evaluation, or
as a replacement for qualified mental-health professionals.
