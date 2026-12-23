# Creates the two portable ZIP files to pass on, from one build:
#   AIVideoFrameGeneration-portable.zip              frame generation only, small
#   AIVideoFrameGeneration-EnterWorld-portable.zip   the same, with Enter World; it downloads its large files itself
# Personal settings, caches, finished worlds and downloaded files (data/) stay out of both.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$folder = Join-Path $root ('.work/package-' + [guid]::NewGuid().ToString('N'))
$dist = Join-Path $root 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem

function New-Edition([string]$name, [string]$guide, [bool]$world) {
    $app = Join-Path $folder $name
    $zip = Join-Path $dist "$name-portable.zip"
    New-Item -ItemType Directory -Force (Join-Path $app 'runtime') | Out-Null
    Copy-Item (Join-Path $root 'AIVideoFrameGeneration.exe'), (Join-Path $root 'THIRD-PARTY-NOTICES.txt'), (Join-Path $root 'LICENSE') $app
    Copy-Item (Join-Path $root "src/$guide") (Join-Path $app 'QUICKSTART.txt')
    Copy-Item (Join-Path $root 'runtime/FrameGeneration') (Join-Path $app 'runtime') -Recurse
    Get-ChildItem $app -Recurse -Filter *.pdb | Remove-Item
    # The program shows Enter World exactly when this folder came with it.
    $builder = Join-Path $app 'runtime/FrameGeneration/world'
    if (-not (Test-Path -LiteralPath (Join-Path $builder 'files.json'))) { throw 'The build lacks the builder of Enter World. Run tools/Build.ps1.' }
    if (-not $world) { Remove-Item -LiteralPath $builder -Recurse }
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
    [IO.Compression.ZipFile]::CreateFromDirectory($app, $zip, 'Optimal', $true)
    Get-Item $zip | Select-Object Name, Length
}

try {
    New-Edition 'AIVideoFrameGeneration' 'QUICKSTART.txt' $false
    New-Edition 'AIVideoFrameGeneration-EnterWorld' 'QUICKSTART-EnterWorld.txt' $true
}
finally { if (Test-Path -LiteralPath $folder) { Remove-Item -LiteralPath $folder -Recurse -Force } }
