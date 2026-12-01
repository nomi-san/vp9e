#!/usr/bin/env pwsh
# Regenerate every committed FFI binding on Windows: loads Visual Studio's x64 environment, then
# runs each generator under Git Bash. Named explicitly because `bash` on PATH may be WSL's, which
# sees neither the SDK nor this environment.
#
#   pwsh -NoProfile -File scripts/gen-bindings.ps1 [nvidia|d3d11]...
#
# With no argument, every generator runs.

param([string[]]$Which = @('nvidia', 'd3d11'))
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'vs-env.ps1')

$bash = Join-Path $env:ProgramFiles 'Git\bin\bash.exe'
if (-not (Test-Path $bash)) { throw "gen-bindings: Git Bash not found at $bash" }

foreach ($name in $Which) {
    $script = Join-Path $PSScriptRoot "gen-$name-bindings.sh"
    if (-not (Test-Path $script)) { throw "gen-bindings: no generator $script" }
    & $bash $script
    if ($LASTEXITCODE -ne 0) { throw "gen-bindings: $name failed with exit code $LASTEXITCODE" }
}
