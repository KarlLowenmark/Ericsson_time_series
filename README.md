# TTM Time Series Repo (split version)

This repository is created from your exact script, with **no logic changes**.
Only split into modules and added Windows run scripts.

## Structure
- `src/data_loading.py` — HuggingFace → pandas helpers, combine, to_ttm_inputs
- `src/training.py` — `zeroshot_eval`, `fewshot_finetune_eval`
- `main.py` — wires everything together (same flow as your script)
- `scripts/run.bat` / `scripts/run.ps1` — run entrypoint
- `.gitignore`

## Use your existing conda env
Make sure your env has:
`python, pandas, torch, transformers, datasets, tsfm_public` (+ its deps).

## Run
```bat
scripts\run.bat
```
or
```powershell
.\scriptsun.ps1
```

## Publish to GitHub
```bat
git init
git add -A
git commit -m "Initial commit from script (split only)"
git branch -M main
git remote add origin https://github.com/USERNAME/REPO.git
git push -u origin main
```
