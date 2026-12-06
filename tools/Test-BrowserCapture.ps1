param(
    [Parameter(Mandatory = $true)][string]$Ffmpeg,
    [ValidateSet(24,25,30)][int]$SourceFps = 24,
    [ValidateSet('rife-v4.6','rife-v4.25')][string]$Model = 'rife-v4.6',
    [switch]$Fullscreen,
    [switch]$ForceLauncher,
    [double]$MinimumOutputFps = 40
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = Split-Path -Parent $PSScriptRoot
$testId = [guid]::NewGuid().ToString('N').Substring(0, 10)
$title = "AVFG Browser Smoke $testId"
$case = Join-Path $root ".work/browser-$testId"
New-Item $case -ItemType Directory | Out-Null
$chrome = Join-Path $env:ProgramFiles 'Google/Chrome/Application/chrome.exe'
if (-not (Test-Path -LiteralPath $chrome)) { throw 'Google Chrome is required for this smoke test.' }

function Wait-Until([string]$ConditionName, [scriptblock]$Condition, [int]$Seconds = 12) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    do {
        $result = & $Condition
        if ($result) { return $result }
        Start-Sleep -Milliseconds 200
    } while ($clock.Elapsed.TotalSeconds -lt $Seconds)
    throw "Timed out waiting for $ConditionName."
}

function Start-TestVideo([string]$Profile) {
    $portFile = Join-Path $Profile 'DevToolsActivePort'
    $port = Wait-Until 'the isolated Chrome debugging port' {
        if (Test-Path -LiteralPath $portFile) { Get-Content -LiteralPath $portFile -TotalCount 1 }
    }
    $pageTarget = Wait-Until 'the isolated test page' {
        $targets = Invoke-RestMethod "http://127.0.0.1:$port/json/list"
        $targets | Where-Object { $_.type -eq 'page' -and $_.url -like 'file:*/index.html' } | Select-Object -First 1
    }
    $address = [uri]$pageTarget.webSocketDebuggerUrl
    if (-not $address.IsLoopback) { throw 'Expected a loopback browser debugging address.' }
    $socket = [Net.WebSockets.ClientWebSocket]::new()
    $timeout = [Threading.CancellationTokenSource]::new([TimeSpan]::FromSeconds(12))
    try {
        $null = $socket.ConnectAsync($address, $timeout.Token).GetAwaiter().GetResult()
        $message = @{
            id = 1
            method = 'Runtime.evaluate'
            params = @{
                userGesture = $true
                awaitPromise = $true
                returnByValue = $true
                expression = '(async () => { const video = document.querySelector("video"); window.focus(); await video.play(); const start = video.getVideoPlaybackQuality().totalVideoFrames; await new Promise(resolve => setTimeout(resolve, 750)); return {time: video.currentTime, paused: video.paused, muted: video.muted, newFrames: video.getVideoPlaybackQuality().totalVideoFrames - start, visibility: document.visibilityState}; })()'
            }
        } | ConvertTo-Json -Compress -Depth 4
        $bytes = [Text.Encoding]::UTF8.GetBytes($message)
        $null = $socket.SendAsync([ArraySegment[byte]]::new($bytes), 'Text', $true, $timeout.Token).GetAwaiter().GetResult()
        $buffer = [byte[]]::new(8192)
        $response = $socket.ReceiveAsync([ArraySegment[byte]]::new($buffer), $timeout.Token).GetAwaiter().GetResult()
        $reply = [Text.Encoding]::UTF8.GetString($buffer, 0, $response.Count) | ConvertFrom-Json
        $state = $reply.result.result.value
        if (-not $state -or $state.paused -or $state.muted -or $state.newFrames -lt 5) {
            throw "Chrome playback did not advance with audio enabled. $($reply | ConvertTo-Json -Depth 6 -Compress)"
        }
    }
    finally {
        $socket.Dispose()
        $timeout.Dispose()
    }
}

$clip = Join-Path $case 'motion.mp4'
& $Ffmpeg -v error -y -f lavfi -i "testsrc2=s=1920x1080:r=$SourceFps" -f lavfi -i 'sine=frequency=440:sample_rate=48000' -t 18 -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac $clip
if ($LASTEXITCODE -ne 0) { throw 'Could not generate the synthetic test media.' }
$page = Join-Path $case 'index.html'
Set-Content -LiteralPath $page -Encoding UTF8 -Value @"
<!doctype html>
<title>$title</title>
<style>html,body{height:100%;margin:0;background:#000}video{display:block;width:100%;height:100%;object-fit:contain}</style>
<video autoplay loop controls playsinline src="motion.mp4"></video>
"@

$browser = $null
$launcher = $null
$capture = $null
$log = Join-Path $case 'capture.log'
try {
    $uri = ([uri]$page).AbsoluteUri
    $profile = Join-Path $case 'chrome-profile'
    $browserArgs = @(
        "--user-data-dir=`"$profile`"", "--app=`"$uri`"", '--no-first-run',
        '--no-default-browser-check', '--disable-background-mode', '--disable-background-networking',
        '--disable-component-update', '--autoplay-policy=no-user-gesture-required', '--remote-debugging-port=0',
        '--window-position=30,40', '--window-size=1620,940'
    )
    if ($Fullscreen) { $browserArgs += '--start-fullscreen' }
    $browser = Start-Process $chrome -ArgumentList $browserArgs -PassThru
    Wait-Until 'the isolated Chrome video window' {
        $browser.Refresh()
        $browser.MainWindowHandle -ne [IntPtr]::Zero -and $browser.MainWindowTitle -like "*$title*"
    } 25 | Out-Null
    Start-TestVideo $profile

    $launcher = Start-Process (Join-Path $root 'AIVideoFrameGeneration.exe') -PassThru -ArgumentList @(
        '--no-settings', '--start-on-title', "`"$title`"", '--log', "`"$log`"",
        '--pacing-log', ('"' + (Join-Path $case 'pacing.csv') + '"'), '--exit-after', '65',
        '--model', $Model
    )
    $owned = Wait-Until 'the capture worker in the launcher job' {
        Get-CimInstance Win32_Process -Filter "ParentProcessId = $($launcher.Id) AND Name = 'AIVideoFrameGeneration.Capture.exe'"
    }
    $capture = Get-Process -Id $owned.ProcessId
    $samples = Wait-Until 'five GPU interpolation samples' {
        if (-not (Test-Path -LiteralPath $log)) { return }
        $lines = @(Get-Content -LiteralPath $log)
        $errorLine = $lines | Where-Object { $_ -match 'pipeline failed|start failed|presenter failed|unhandled' } | Select-Object -First 1
        if ($errorLine) { throw $errorLine }
        $active = @($lines | Where-Object { $_ -match 'Frame Generation on.*DirectML' })
        if ($Fullscreen) { $active = @($active | Where-Object { $_ -match '3440x1440' }) }
        if ($active.Count -ge 7) { $active | Select-Object -Last 5 }
    } 32
    $actual = @()
    foreach ($line in $samples) {
        if ($line -notmatch 'source ([0-9.]+) generated ([0-9.]+) actual ([0-9.]+)') { throw "Missing rates: $line" }
        if ([Math]::Abs([double]$Matches[1] - $SourceFps) -gt 3 -or [double]$Matches[2] -lt 3) {
            throw "Unexpected source/generated rate: $line"
        }
        $actual += [double]$Matches[3]
    }
    if (($actual | Measure-Object -Average).Average -lt $MinimumOutputFps) {
        throw "Sustained output fell below $MinimumOutputFps FPS. See $log"
    }
    $samples

    if ($ForceLauncher) {
        $launcher.Kill()
    }
    else {
        $capture.Refresh()
        $window = [Windows.Automation.AutomationElement]::FromHandle($capture.MainWindowHandle)
        $find = [Windows.Automation.PropertyCondition]::new(
            [Windows.Automation.AutomationElement]::NameProperty, 'Turn Frame Generation off')
        $control = $window.FindFirst([Windows.Automation.TreeScope]::Descendants, $find)
        if (-not $control) { throw 'The Frame Generation off button was unavailable.' }
        $control.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
        Wait-Until 'capture and inference release' {
            Select-String -Quiet -SimpleMatch 'capture and inference released' -LiteralPath $log
        } | Out-Null
        if ($browser.HasExited) { throw 'The browser exited when interpolation was switched off.' }
        Start-TestVideo $profile
        $find = [Windows.Automation.PropertyCondition]::new(
            [Windows.Automation.AutomationElement]::NameProperty, 'Turn Frame Generation on')
        $control = $window.FindFirst([Windows.Automation.TreeScope]::Descendants, $find)
        if (-not $control) { throw 'The Frame Generation on button was unavailable after stopping.' }
        $control.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
        Wait-Until 'RIFE to resume before window close' {
            $lines = @(Get-Content -LiteralPath $log)
            $lastStart = ($lines | Select-String -SimpleMatch 'start:' | Select-Object -Last 1).LineNumber
            $lastRelease = ($lines | Select-String -SimpleMatch 'capture and inference released' | Select-Object -Last 1).LineNumber
            $lastStart -gt $lastRelease -and @($lines | Select-Object -Skip $lastStart |
                Where-Object { $_ -match 'Frame Generation on.*DirectML' }).Count -gt 0
        } 25 | Out-Null
        if (-not $capture.CloseMainWindow()) { throw 'Could not send the close request.' }
    }
    if (-not $launcher.WaitForExit(9000) -or -not $capture.WaitForExit(3000)) {
        throw 'A capture process survived shutdown.'
    }
    if ($browser.HasExited) { throw 'The browser exited with the capture job.' }
    "Capture lifecycle passed. Log $log"
}
finally {
    if ($launcher -and -not $launcher.HasExited) {
        $launcher.Kill()
        $null = $launcher.WaitForExit(5000)
    }
    if ($browser -and -not $browser.HasExited) {
        $null = $browser.CloseMainWindow()
        if (-not $browser.WaitForExit(5000)) { $browser.Kill() }
    }
}
