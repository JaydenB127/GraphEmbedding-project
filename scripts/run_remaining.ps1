$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $PythonPath = '.\.venv\Scripts\python.exe'
    $RunnerPath = '.\scripts\run_remaining.py'
    $LogDirectory = '.\results\logs'
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null

    $RunId = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $LogPath = Join-Path $LogDirectory "run_remaining_num_walks20_epochs5_$RunId.log"
    Write-Output "Starting num_walks=20, epochs=5; log: $LogPath"
    Write-Output 'Word2Vec worker count is selected by the Python runner and printed in the log.'

    # Native stderr is expected (Gensim INFO uses the Python console handler).
    # PowerShell 5.1 can turn redirected native stderr into NativeCommandError;
    # invoke directly with Continue and no pipeline, then inspect the exit code.
    $ErrorActionPreference = 'Continue'
    & $PythonPath -u $RunnerPath --run-id $RunId --log-file $LogPath
    $RunnerExitCode = $LASTEXITCODE
    if ($RunnerExitCode -ne 0) {
        throw "Runner failed with exit code $RunnerExitCode. See $LogPath"
    }
    Write-Output "Completed. Results and table are in results\run_remaining_num_walks20_epochs5_$RunId; log: $LogPath"
}
finally {
    Pop-Location
}
