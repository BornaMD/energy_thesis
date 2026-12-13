# Set up the thesis Python environment on Windows from any working directory.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$pythonVersion = (Get-Content -LiteralPath (Join-Path $PSScriptRoot '.python-version') -Raw).Trim()
if ($pythonVersion -notmatch '^([0-9]+\.[0-9]+)\.[0-9]+$') {
    throw 'Expected an exact Python version in .python-version.'
}
$pythonSeries = $Matches[1]
$venv = Join-Path $PSScriptRoot '.ethesis'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$requirements = Join-Path $PSScriptRoot 'requirements.txt'

function Test-PythonVersion {
    param([string]$Executable, [string[]]$LauncherArguments)

    $ErrorActionPreference = 'Continue'
    $version = & $Executable @LauncherArguments -I -B -c 'import platform; print(platform.python_version())' 2>$null
    return ($LASTEXITCODE -eq 0 -and $version -eq $pythonVersion)
}

function Invoke-SetupPython {
    param([string]$Executable, [string[]]$Arguments)

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python setup step failed with exit code ${LASTEXITCODE}. Arguments: $($Arguments -join ' ')"
    }
}

if (Test-Path -LiteralPath $venv) {
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf) -or
        -not (Test-PythonVersion $venvPython)) {
        throw "The existing .ethesis cannot run Windows Python $pythonVersion. Move it aside and rerun setup."
    }
    Write-Output "Using the existing .ethesis with Python $pythonVersion."
} else {
    $python = $null
    $launcherArguments = @()

    $launcher = Get-Command -Name py.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($launcher -and (Test-PythonVersion $launcher.Source @("-$pythonSeries"))) {
        $python = $launcher.Source
        $launcherArguments = @("-$pythonSeries")
    } else {
        foreach ($name in "python$pythonSeries.exe", 'python.exe') {
            $candidate = Get-Command -Name $name -CommandType Application -ErrorAction SilentlyContinue
            if ($candidate -and (Test-PythonVersion $candidate.Source)) {
                $python = $candidate.Source
                break
            }
        }
    }

    if (-not $python) {
        throw "Install Windows Python $pythonVersion with the Python launcher or add it to PATH, then rerun setup. See Setup in README.md for manual steps."
    }
    Invoke-SetupPython $python ($launcherArguments + @('-I', '-m', 'venv', $venv))
}

& $venvPython -I -B -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('pip') is None)"
if ($LASTEXITCODE -ne 0) {
    Invoke-SetupPython $venvPython @('-I', '-m', 'ensurepip', '--upgrade')
}
Invoke-SetupPython $venvPython @('-I', '-m', 'pip', '--disable-pip-version-check', 'install', '-r', $requirements)
Invoke-SetupPython $venvPython @('-I', '-m', 'pip', 'check')
Invoke-SetupPython $venvPython @('-I', '-m', 'ipykernel', 'install', '--sys-prefix', '--name', 'energy-thesis',
    '--display-name', "Energy thesis (Python $pythonVersion)")

Write-Output 'Setup complete. From the repository root, launch JupyterLab with .\.ethesis\Scripts\python.exe -m jupyterlab'
