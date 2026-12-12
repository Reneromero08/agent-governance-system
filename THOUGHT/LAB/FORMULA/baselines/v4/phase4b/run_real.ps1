# PowerShell wrapper for real experiment with proper encoding
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$python = $env:THOUGHT_PYTHON
if (-not $python) {
    $python = Join-Path $PSScriptRoot '..\..\..\..\..\..\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
}
& $python -u (Join-Path $PSScriptRoot 'run_real.py') 2>&1
