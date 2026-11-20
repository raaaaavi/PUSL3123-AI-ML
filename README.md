# PUSL3123 AI & ML – Assignment 1 (Set Exercises)

CIFAR-10 image classification: MLP, CNN, regularisation, and model width/depth.
Deadline: 7 Dec 2026, 16:00

## Group members

| Name | Student ID | Exercise |
|---|---|---|
|Poththage Fernando |10965499 | Ex1 - MLP |
|Yommeregna Silva |10965616 | Ex2 - CNN |
|Hewa Vithanayaka |10965631 | Ex3 - Regularisation |
|Tharushi Diyana |10965646 | Ex4 - Width & depth |

## Folders

- `notebooks/` - one notebook per exercise: Ex1_MLP.ipynb, Ex2_CNN.ipynb, Ex3_Regularisation.ipynb, Ex4_Width_Depth.ipynb
- `results/` - csv files with results from each run
- `figures/` - graphs for the report
- `docs/` - settings we agreed on, who did what, AI use

## How to run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

CIFAR-10 downloads automatically into `data/` the first time you run a notebook.
Don't push the `data/` folder or model files (.pt), they are in .gitignore.

## What we submit

1. Report - PDF, 3000 words, all 4 exercises in order + individual contributions at the start
2. ZIP with the 4 notebooks + requirements.txt + this README
3. Signed AI declaration as an appendix

## Notes for the group

- Don't use the test set for tuning. Only for final results.
- Use the same settings from `docs/EXPERIMENT_CONFIG.md` for every experiment.
- Only edit your own notebook to avoid merge conflicts. Pull before you start, push after.
- Don't delete code that didn't work, just comment it.
- Run all cells from the start before submitting.
