param(
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $OutputPath = Join-Path $repoRoot "GraphEmbedding_submission_$stamp.zip"
} elseif (-not [System.IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = Join-Path $repoRoot $OutputPath
}

$outputFullPath = [System.IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $outputFullPath) {
    throw "Refusing to overwrite an existing archive: $outputFullPath"
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$includedFiles = [System.Collections.Generic.List[System.IO.FileInfo]]::new()

$rootFiles = @('README.md', 'RESULTS.md', 'requirements-lock.txt', 'setup.py', 'LICENSE', '.gitignore', '.gitattributes')
foreach ($name in $rootFiles) {
    $path = Join-Path $repoRoot $name
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $includedFiles.Add((Get-Item -LiteralPath $path))
    }
}

foreach ($directory in @('ge', 'scripts', 'tests', 'examples')) {
    $path = Join-Path $repoRoot $directory
    if (Test-Path -LiteralPath $path -PathType Container) {
        Get-ChildItem -LiteralPath $path -File -Recurse | Where-Object {
            $_.FullName -notmatch '[\\/](__pycache__|\.pytest_cache|\.venv)([\\/]|$)'
        } | ForEach-Object { $includedFiles.Add($_) }
    }
}

$resultsPath = Join-Path $repoRoot 'results'
if (Test-Path -LiteralPath $resultsPath -PathType Container) {
    Get-ChildItem -LiteralPath $resultsPath -File -Recurse | Where-Object {
        ($_.Extension -eq '.csv' -or $_.FullName -match '[\\/]results[\\/]figures[\\/]') -and
        $_.FullName -notmatch '[\\/]embeddings([\\/]|$)'
    } | ForEach-Object { $includedFiles.Add($_) }
}

$uniqueFiles = $includedFiles | Sort-Object FullName -Unique
$csvManifest = [System.Collections.Generic.List[string]]::new()
$csvIndex = 0
$archive = [System.IO.Compression.ZipFile]::Open(
    $outputFullPath,
    [System.IO.Compression.ZipArchiveMode]::Create
)
try {
    foreach ($file in $uniqueFiles) {
        $relative = $file.FullName.Substring($repoRoot.Length).TrimStart('\', '/') -replace '\\', '/'
        if ($file.Extension -eq '.csv' -and $relative.StartsWith('results/')) {
            $csvIndex++
            $shortName = 'results/csv/{0:D4}_{1}' -f $csvIndex, $file.Name
            if ($shortName.Length -gt 150) {
                $shortName = 'results/csv/{0:D4}.csv' -f $csvIndex
            }
            $csvManifest.Add(('"{0}","{1}"' -f $shortName, $relative))
            $relative = $shortName
        }
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive,
            $file.FullName,
            $relative,
            [System.IO.Compression.CompressionLevel]::Optimal
        ) | Out-Null
    }
    $manifestEntry = $archive.CreateEntry('results/csv_manifest.csv')
    $manifestStream = $manifestEntry.Open()
    try {
        $writer = [System.IO.StreamWriter]::new($manifestStream, [Text.UTF8Encoding]::new($false))
        try {
            $writer.WriteLine('archive_path,original_repo_path')
            foreach ($line in $csvManifest) { $writer.WriteLine($line) }
        } finally { $writer.Dispose() }
    } finally { $manifestStream.Dispose() }
}
finally {
    $archive.Dispose()
}

$size = (Get-Item -LiteralPath $outputFullPath).Length
Write-Output "Created: $outputFullPath"
Write-Output ("Files: {0}" -f $uniqueFiles.Count)
Write-Output ("Size: {0:N2} MB ({1:N0} bytes)" -f ($size / 1MB), $size)
