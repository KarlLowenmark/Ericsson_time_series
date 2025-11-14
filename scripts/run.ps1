Param(
  [string]$PythonExe = "python",
  [string]$Entry = "main.py"
)
& $PythonExe $Entry
if ($LASTEXITCODE -ne 0) {
  Write-Error "Run failed. Ensure your conda env has the required packages."
  exit 1
}
Write-Host "Done."
