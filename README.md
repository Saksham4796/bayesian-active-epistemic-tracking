# Cognitive Diagnosis via Bayesian Active Epistemic Tracking

This repository studies **latent cognitive diagnosis for math students** using a combination of:

- **LLMs** for question OCR, student simulation, counterfactual reasoning, and holistic misconception extraction
- **Bayesian / Sequential Monte Carlo tracking** for maintaining and updating a belief state over possible student misconceptions
- **Eedi diagnostic math data** as the evaluation substrate

The core goal is to infer a student's hidden misconception profile, denoted as `theta*`, from a sequence of incorrect responses and targeted follow-up questions.

## Problem

Most tutoring systems are reactive: they can judge whether an answer is correct, but they do not maintain a robust model of the student's deeper reasoning failures.

This project focuses on **cognitive diagnosis**:

- treating the student as a black-box reasoner
- modeling their hidden misconception as a latent variable
- actively asking discriminative questions to reduce uncertainty
- using Bayesian updating over semantic hypotheses instead of relying only on raw LLM context

## Proposed Approach

The project implements a neuro-symbolic approach:

- an **LLM-backed data pipeline** that prepares structured student trajectories from Eedi
- an **Oracle-style ground-truth generation stage** that summarizes each student's stable misconception profile
- a **particle filter demo** that tracks competing cognitive hypotheses over dialogue turns

At a high level:

1. Build student trajectories from the Eedi Task 3/4 split
2. OCR question images into text and answer options
3. Group incorrect attempts by student
4. Use an LLM to infer a holistic misconception profile for each student
5. Export condensed ground-truth profile text
6. Run a particle-filter-based active diagnosis demo

## Repository Layout

- [build_eedi_student_set.py](build_eedi_student_set.py): downloads / reads Eedi Task 3/4 data, OCRs question images, and builds the main student-level JSON dataset
- [infer_eedi_ground_truth.py](infer_eedi_ground_truth.py): uses an LLM to infer a holistic misconception profile for each student and annotate attempts
- [export_profile_text.py](export_profile_text.py): exports `student_id` plus one concatenated ground-truth profile text field
- [particle_filter_demo.py](particle_filter_demo.py): standalone Bayesian active epistemic tracking demo using LLM-based student simulation and hypothesis expansion

## Main Data Files

- [eedi_task_3_4_selected_students_incorrect_attempts_ocr.json](eedi_task_3_4_selected_students_incorrect_attempts_ocr.json)
  Student-grouped dataset with incorrect attempts, OCR question text, OCR answer options, and metadata.

- [eedi_task_3_4_selected_students_incorrect_attempts_ocr_ground_truth.json](eedi_task_3_4_selected_students_incorrect_attempts_ocr_ground_truth.json)
  Same dataset, enriched with a per-student `ground_truth_profile` and per-attempt `ground_truth_theta_star`.

- [eedi_task_3_4_selected_students_ground_truth_profile_text.json](eedi_task_3_4_selected_students_ground_truth_profile_text.json)
  Simplified export containing only `student_id` and concatenated ground-truth profile text.

- [eedi_task_3_4_question_ocr_cache.json](eedi_task_3_4_question_ocr_cache.json)
  Persistent OCR cache keyed by question ID. This avoids re-OCRing images and saves API cost.

## Current Dataset Configuration

The current builder is configured to:

- use **Eedi Task 3/4** only
- keep only questions with backing images in `data/images`
- select students whose **exact number of distinct incorrect questions** is in:

```text
19,20,21,22
```

This produces a cohort of:

- **112 students**
- **2317 incorrect attempts**

You can change the target counts through an environment variable described below.

## Setup

### 1. Python environment

This repo currently uses a local virtual environment in `cdveam/`.

If you want to use that existing environment:

```bash
source cdveam/bin/activate
```

Or install dependencies yourself:

```bash
pip install -r requirements.txt
```

### 2. Environment variables

Create a `.env` file with at least:

```bash
OPENAI_API_KEY=...
OPENAI_API_URL=...
```

`OPENAI_API_URL` is optional if you are using the default OpenAI endpoint.

### 3. Optional builder configuration

`build_eedi_student_set.py` supports these environment variables:

```bash
EEDI_OCR_MODEL=gpt-4.1-mini
EEDI_ENABLE_OCR=1
EEDI_OCR_FORCE_REFRESH=0
EEDI_TARGET_EXACT_INCORRECT_COUNTS=19,20,21,22
```

Notes:

- `EEDI_ENABLE_OCR=0` skips OCR and leaves OCR text fields null
- `EEDI_OCR_FORCE_REFRESH=1` ignores the OCR cache and reprocesses question images
- `EEDI_TARGET_EXACT_INCORRECT_COUNTS` controls which students are selected

## End-to-End Pipeline

### 1. Build the student dataset

```bash
./cdveam/bin/python build_eedi_student_set.py
```

This step:

- downloads and extracts the Eedi zip if needed
- reads Task 3/4 train + metadata files
- selects the configured student cohort
- OCRs question images through the OpenAI API
- reuses `eedi_task_3_4_question_ocr_cache.json` to avoid repeated OCR cost

### 2. Infer holistic ground truth

```bash
./cdveam/bin/python infer_eedi_ground_truth.py
```

This step reads the OCR-enriched student dataset and asks an LLM to infer:

- 1 to 3 stable student-level misconceptions
- a mapping from each attempt to the most likely misconception (or `Slip/Anomaly`)

### 3. Export a simplified profile-text file

```bash
./cdveam/bin/python export_profile_text.py
```

This writes a compact JSON file with:

- `student_id`
- `ground_truth_profile_text`

## Particle Filter Demo

Run the demo with:

```bash
./cdveam/bin/python particle_filter_demo.py
```

The demo simulates:

- a hidden student flaw (`TRUE_FLAW`)
- active question selection
- counterfactual answer generation under competing hypotheses
- likelihood computation using embeddings and cosine distance
- Bayesian reweighting, pruning, and hypothesis expansion

This script is a **research prototype / demonstration**, not yet wired directly into the Eedi JSON pipeline.

An example of the terminal output produced by this script is available in [particle_filter_demo_terminal_output.txt](particle_filter_demo_terminal_output.txt).

### Save demo terminal output to a file

For live terminal output and a saved log at the same time:

```bash
./cdveam/bin/python -u particle_filter_demo.py 2>&1 | tee particle_filter_demo_terminal_output.txt
```

## Data Schema Summary

### Student-level dataset

Each top-level student record contains:

- `student_id`
- `student_profile`
- `incorrect_question_count`
- `incorrect_attempt_count`
- `incorrect_attempts`

Each incorrect attempt contains:

- `case_id`
- `question_id`
- `answer_id`
- selected answer option / label
- question subject metadata
- image path metadata
- OCR question text
- OCR answer options
- correct answer text
- student answer text
- answer metadata such as timestamp, quiz ID, group ID, and scheme of work ID

### Ground-truth enriched dataset

Adds:

- `ground_truth_profile` at the student level
- `ground_truth_theta_star` at the attempt level

## Notes on Eedi Data

- The code uses the **NeurIPS 2020 Eedi Task 3/4 split**
- Question images are stored in `eedi_raw_data/data/images`
- The builder relies on the fact that Task 3/4 question IDs correspond to image filenames
- OCR is necessary because the public release stores question content as images rather than clean text fields

## Cost / Runtime Notes

- OCR can be expensive if run from scratch, which is why the cache file is important
- The first OCR run for a new set of questions is the expensive one
- Re-running on overlapping question sets should be much cheaper because cached OCR is reused
- `infer_eedi_ground_truth.py` also makes one LLM call per student, so budget accordingly

## Limitations

- OCR quality depends on image clarity and model behavior
- Ground-truth profiles are LLM-generated, not human-annotated
- `particle_filter_demo.py` currently uses a hardcoded black-box flaw rather than sampling directly from the Eedi student profiles
- The demo is currently a proof-of-concept for the Bayesian tracking mechanism rather than a full benchmark harness

## Suggested Next Steps

- connect `particle_filter_demo.py` to actual student profiles from the Eedi JSON
- evaluate diagnosis quality against the generated ground-truth profiles
- compare against non-Bayesian baselines
- add reproducible experiment scripts and metrics

## Author

Saksham Sahai Srivastava
