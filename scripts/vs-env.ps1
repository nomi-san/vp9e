#!/usr/bin/env pwsh
# Visual Studio's x64 developer environment in the calling session, when it has no `cl` already:
# the variables vcvars64 sets, taken from a child cmd. Dot-source it:
#
#   . scripts/vs-env.ps1
#
# The binding generators need it: libclang reads the Windows SDK and MSVC headers through the
# INCLUDE path it sets, and the scripts read the SDK version from WindowsSDKVersion.

if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if (-not $vs) { throw "vs-env: no Visual Studio with the x64 tools" }
    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    # vcvars64 runs vswhere by name; without its folder on PATH it prints an error and carries on.
    $env:PATH = (Split-Path $vswhere) + ';' + $env:PATH
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item "Env:\$($Matches[1])" $Matches[2] }
    }
    if (-not (Get-Command cl -ErrorAction SilentlyContinue)) { throw "vs-env: vcvars64 left no cl" }
}
