$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) {
    throw 'The Windows .NET Framework 4.x x64 compiler is required.'
}
$sources = @(Get-ChildItem (Join-Path $root 'src') -Filter '*.cs' | Sort-Object Name |
    ForEach-Object FullName)
$references = @('System.Windows.Forms', 'System.Drawing', 'System.Web.Extensions') |
    ForEach-Object { "/reference:$_.dll" }
$output = Join-Path $root 'AIVideoFrameGeneration.exe'
$manifest = Join-Path $root 'src/app.manifest'
& $compiler /nologo /target:winexe /platform:x64 /optimize+ /warnaserror+ "/out:$output" "/win32manifest:$manifest" $references $sources
if ($LASTEXITCODE -ne 0) { throw "Compilation failed with exit code $LASTEXITCODE." }
Write-Output $output
