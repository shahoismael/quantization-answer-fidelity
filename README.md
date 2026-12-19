# quantization-answer-fidelity

Code for a study of how quantization (8-bit and 4-bit) changes the behavior of small
open-weight language models used in automated assessment, beyond the accuracy score.

The paper is under review. Results, data and the full archive will be released when it
is published.

## What the code does

- `code/run_cell.py` runs one cell of the benchmark campaign: one model, one difficulty
  tier and one task mode (forced choice, abstention probe or open-ended) on a fixed item set.
- `code/grade_run.py` runs the grading task: each model grades short student answers
  against a reference answer as correct, contradictory or incorrect. It resumes from the
  exact point where it stopped after any interruption.

## Requirements

- Python 3.10 or later, standard library only
- [Ollama](https://ollama.com) running locally (http://127.0.0.1:11434) with
  qwen2.5:3b-instruct, llama3.2:3b-instruct and gemma2:2b-instruct, each at fp16, q8_0
  and q4_K_M

## Run

```
python code/run_cell.py --list-cells
python code/run_cell.py --model gemma2:2b-instruct-q4_K_M --tier school --mode mcq --repeat 1
python code/grade_run.py --set pilot
python code/grade_run.py --set main --threads 8 --stop-at 06:30
```

Data paths are set at the top of each script (`ROOT`); `grade_run.py` also reads the
`ETS_ROOT` environment variable.

## Data

Items come from public benchmarks (ARC-Challenge, MMLU, ChemBench) and from the
SciEntsBank student-answer corpus (Dzikovska et al., 2013, CC BY 4.0). They are not
redistributed here.

## Licence

Code: MIT. See `LICENSE`.

## Authors

- **Shaho Ismael Hassen**, Department of Chemical and Petrochemical Engineering, College of Engineering, Salahaddin University-Erbil, Erbil, Iraq · [0000-0002-6403-7748](https://orcid.org/0000-0002-6403-7748)
- **Ekhlas Mohammed Noori**, Department of Software Engineering, College of Engineering, Salahaddin University-Erbil, Erbil, Iraq · [0009-0000-8998-3741](https://orcid.org/0009-0000-8998-3741)
- **Ahmed Abdulfatah Abdlrazaq**, Directorate of Information Technology, Salahaddin University-Erbil, Erbil, Iraq · [0000-0002-3054-045X](https://orcid.org/0000-0002-3054-045X)

Corresponding author: shaho.hassen@su.edu.krd
