# TTM Time Series Repo (split version)

Quick tests of the BLTT dataset with a pre-trained TTM model from https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2

## Structure
- `src/data_loading.py` — Sets up data from https://huggingface.co/datasets/netop/Beam-Level-Traffic-Timeseries-Dataset
- `src/training.py` — `zeroshot_eval`, `fewshot_finetune_eval` — testing/fine tuning functions
- `main.py` — Runs tests
- `scripts/run.bat` / `scripts/run.ps1` — run entrypoint
- `requirements.txt` — install requirements
- `run_tests.ipynb` — Example run with plots


## Run
```bat
scripts\run.bat
```
or
```powershell
.\scripts
un.ps1
```

