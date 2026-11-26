#Requires -Version 5.1
param([string]$InnoSetupCompiler)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (!$InnoSetupCompiler) {
    $localCompiler = Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 7\ISCC.exe'
    if (Test-Path -LiteralPath $localCompiler -PathType Leaf) {
        $InnoSetupCompiler = $localCompiler
    } else {
        $InnoSetupCompiler = (Get-Command ISCC.exe -CommandType Application -ErrorAction SilentlyContinue).Source
    }
}
if (!$InnoSetupCompiler -or !(Test-Path -LiteralPath $InnoSetupCompiler -PathType Leaf)) {
    throw 'Inno Setup compiler not found. Pass the full path to ISCC.exe using -InnoSetupCompiler.'
}
$InnoSetupCompiler = (Resolve-Path -LiteralPath $InnoSetupCompiler).Path

$project = Join-Path $projectRoot 'src\LunaMedia.Player\LunaMedia.Player.csproj'
$dist = Join-Path $projectRoot 'dist'
$payload = Join-Path $dist 'payload'
dotnet publish $project -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=false -p:DebugType=None -p:DebugSymbols=false -o $payload
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $InnoSetupCompiler /Q (Join-Path $PSScriptRoot 'LunaMedia.iss')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Get-Item -LiteralPath (Join-Path $payload 'LunaKG.exe'), (Join-Path $dist 'LunaKG-Setup.exe') |
    Select-Object FullName, Length, LastWriteTime
