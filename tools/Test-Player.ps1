param(
    [Parameter(Mandatory = $true)][string]$Ffmpeg,
    [switch]$Repair
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, Accessibility
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class PlayerSmokeWindow {
    [DllImport("user32.dll", SetLastError = true)]
    public static extern bool PostMessage(IntPtr hwnd, uint message, IntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")]
    public static extern IntPtr SendMessage(IntPtr hwnd, uint message, IntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")]
    public static extern IntPtr GetParent(IntPtr hwnd);
    [DllImport("user32.dll")]
    public static extern int GetDlgCtrlID(IntPtr hwnd);
    [DllImport("oleacc.dll")]
    private static extern int AccessibleObjectFromWindow(IntPtr hwnd, uint objectId, ref Guid iid,
        [MarshalAs(UnmanagedType.Interface)] out object accessible);
    public static void InvokeAccessibleButton(IntPtr hwnd) {
        Guid iid = typeof(Accessibility.IAccessible).GUID;
        object accessible;
        int result = AccessibleObjectFromWindow(hwnd, 0xfffffffc, ref iid, out accessible);
        Marshal.ThrowExceptionForHR(result);
        ((Accessibility.IAccessible)accessible).accDoDefaultAction(0);
    }
}
'@ -ReferencedAssemblies ([Accessibility.IAccessible].Assembly.Location)
$root = Split-Path -Parent $PSScriptRoot
$testDirectory = Join-Path $root '.work'
New-Item $testDirectory -ItemType Directory -Force | Out-Null
$clip = Join-Path $testDirectory ('Playback smoke ' + [guid]::NewGuid().ToString('N') + '.mkv')
$subtitle = [IO.Path]::ChangeExtension($clip, '.srt')
Set-Content -LiteralPath $subtitle -Encoding ASCII -Value @('1', '00:00:00,000 --> 00:00:50,000', 'Playback smoke test')
& $Ffmpeg -v error -y -f lavfi -i 'testsrc2=s=1920x1080:r=24' -f lavfi -i 'sine=frequency=440:sample_rate=48000' -f lavfi -i 'sine=frequency=660:sample_rate=48000' -i $subtitle -t 45 -map 0:v -map 1:a -map 2:a -map 3:s -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac -c:s srt -metadata:s:a:0 language=eng -metadata:s:a:1 language=hun $clip
if ($LASTEXITCODE -ne 0) { throw 'Could not generate the synthetic test media.' }
# MPV automatically scans for companion subtitles. Use only the muxed track.
Remove-Item -LiteralPath $subtitle
$script:application = $null
$script:pipe = $null
$script:nextId = 0

function Wait-Until([string]$Action, [scriptblock]$Condition, [int]$Seconds = 12) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    do {
        $result = & $Condition
        if ($result) { return $result }
        Start-Sleep -Milliseconds 180
    } while ($clock.Elapsed.TotalSeconds -lt $Seconds)
    throw "Timed out waiting for $Action."
}

function Find-Control([string]$Name) {
    $condition = [Windows.Automation.PropertyCondition]::new(
        [Windows.Automation.AutomationElement]::NameProperty, $Name)
    return $script:window.FindFirst([Windows.Automation.TreeScope]::Descendants, $condition)
}

function Read-WindowText([string]$Pattern) {
    $script:window.FindAll([Windows.Automation.TreeScope]::Descendants, [Windows.Automation.Condition]::TrueCondition) |
        ForEach-Object { $_.Current.Name } | Where-Object { $_ -match $Pattern } | Select-Object -First 1
}

function Invoke-Button([string]$Name) {
    $control = Wait-Until $Name {
        $candidate = Find-Control $Name
        if ($candidate -and $candidate.Current.IsEnabled) { $candidate }
    }
    $pattern = $null
    if ($control.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) {
        $pattern.Invoke()
        return
    }
    [PlayerSmokeWindow]::InvokeAccessibleButton([IntPtr]$control.Current.NativeWindowHandle)
}

function Select-Combo([int]$Combo, [int]$Option) {
    $controls = @($script:window.FindAll([Windows.Automation.TreeScope]::Descendants, [Windows.Automation.Condition]::TrueCondition) |
        Where-Object { $_.Current.ClassName -like 'WindowsForms*.COMBOBOX.*' })
    if ($controls.Count -ne 3) { throw 'Expected three playback selectors.' }
    $handle = [IntPtr]$controls[$Combo].Current.NativeWindowHandle
    $result = [PlayerSmokeWindow]::SendMessage($handle, 0x014E, [IntPtr]$Option, [IntPtr]0)
    if ($result.ToInt32() -ne $Option) { throw "Could not select option $Option in playback selector $Combo." }
    # Native selection notification, which WinForms reflects into SelectedIndexChanged.
    $parent = [PlayerSmokeWindow]::GetParent($handle)
    $notification = [IntPtr]((1 -shl 16) -bor ([PlayerSmokeWindow]::GetDlgCtrlID($handle) -band 0xffff))
    if (-not [PlayerSmokeWindow]::PostMessage($parent, 0x0111, $notification, $handle)) {
        throw 'Could not deliver the selection change.'
    }
}

function Launch-Player([string]$Media = $null) {
    $parameters = @{ FilePath = (Join-Path $root 'AIVideoFrameGeneration.exe'); PassThru = $true }
    if ($Media) { $parameters.ArgumentList = '"' + $Media + '"' }
    $script:application = Start-Process @parameters
    $script:window = Wait-Until 'the desktop player window' {
        $script:application.Refresh()
        if ($script:application.HasExited) { throw 'The launcher exited before its window was created.' }
        if ($script:application.MainWindowHandle -ne [IntPtr]::Zero) {
            [Windows.Automation.AutomationElement]::FromHandle($script:application.MainWindowHandle)
        }
    }
}

function Open-Pipe {
    $script:child = Wait-Until 'the owned MPV process' {
        Get-CimInstance Win32_Process -Filter "ParentProcessId = $($script:application.Id) AND Name = 'mpv.exe'"
    }
    if ($script:child.CommandLine -notmatch '--input-ipc-server=(avfg-[a-f0-9]+)') {
        throw 'MPV did not advertise its private IPC pipe in its arguments.'
    }
    $script:pipe = [IO.Pipes.NamedPipeClientStream]::new('.', $Matches[1], 'InOut', 'Asynchronous')
    $script:pipe.Connect(5000)
    $encoding = [Text.UTF8Encoding]::new($false)
    $script:reader = [IO.StreamReader]::new($script:pipe, $encoding, $false, 4096, $true)
    $script:writer = [IO.StreamWriter]::new($script:pipe, $encoding, 4096, $true)
    $script:writer.NewLine = "`n"
    $script:writer.AutoFlush = $true
}

function Send-Mpv([object[]]$Command) {
    $script:nextId++
    $script:writer.WriteLine((@{command = $Command; request_id = $script:nextId} | ConvertTo-Json -Compress))
    do {
        $pending = $script:reader.ReadLineAsync()
        if (-not $pending.Wait(5000)) { throw 'Timed out waiting for MPV IPC.' }
        if ($null -eq $pending.Result) { throw 'MPV disconnected.' }
        $reply = $pending.Result | ConvertFrom-Json
    } until ($reply.request_id -eq $script:nextId)
    if ($reply.error -eq 'property unavailable') { return $null }
    if ($reply.error -ne 'success') { throw "MPV rejected $Command with $($reply.error)." }
    return $reply.data
}

function Close-Player {
    if ($script:pipe) {
        $script:pipe.Dispose()
        $script:pipe = $null
    }
    # WM_SYSCOMMAND / SC_CLOSE is the title-bar close request.
    if (-not [PlayerSmokeWindow]::PostMessage($script:application.MainWindowHandle, 0x0112, [IntPtr]0xF060, [IntPtr]0)) {
        throw 'Could not send the title-bar close request.'
    }
    if (-not $script:application.WaitForExit(6000)) { throw 'Desktop player survived its close request.' }
    if ($script:child) {
        $childId = $script:child.ProcessId
        Wait-Until 'the owned MPV process to exit' {
            -not (Get-Process -Id $childId -ErrorAction SilentlyContinue)
        } | Out-Null
        $script:child = $null
    }
}

try {
    if ($Repair) {
        Launch-Player
        Invoke-Button 'Setup / Repair'
        Wait-Until 'Setup / Repair to verify and install MPV' {
            $failure = Read-WindowText '^Setup failed'
            if ($failure) { throw $failure }
            Find-Control 'MPV is ready.'
        } 90 | Out-Null
        Close-Player
        Write-Output 'Setup / Repair installed the pinned MPV from the GUI.'
    }

    Launch-Player $clip
    Open-Pipe
    Wait-Until 'configured video and audio' {
        (Send-Mpv @('get_property', 'vo-configured')) -and (Send-Mpv @('get_property', 'time-pos')) -gt 2
    } | Out-Null
    Wait-Until 'live GPU temperature' { Read-WindowText '^\d+\s+.C$' } | Out-Null
    Wait-Until 'live video resolution' { Read-WindowText '^1920 . 1080$' } | Out-Null
    [pscustomobject]@{
        SourceFps = Send-Mpv @('get_property', 'container-fps')
        FilterOutputFps = Send-Mpv @('get_property', 'estimated-vf-fps')
        Width = Send-Mpv @('get_property', 'width')
        Height = Send-Mpv @('get_property', 'height')
        RenderDrops = Send-Mpv @('get_property', 'frame-drop-count')
        DecoderDrops = Send-Mpv @('get_property', 'decoder-frame-drop-count')
        AvSyncMilliseconds = 1000 * (Send-Mpv @('get_property', 'avsync'))
        HardwareDecode = Send-Mpv @('get_property', 'hwdec-current')
        TrackTypes = (Send-Mpv @('get_property', 'track-list')).type -join ','
    } | Format-List

    Select-Combo 0 2
    Wait-Until 'the second audio track' { (Send-Mpv @('get_property', 'aid')) -eq 2 } | Out-Null
    Select-Combo 1 1
    Wait-Until 'the muxed subtitle track' { (Send-Mpv @('get_property', 'sid')) -eq 1 } | Out-Null
    Select-Combo 2 1
    Wait-Until 'fill/crop' { (Send-Mpv @('get_property', 'panscan')) -eq 1 } | Out-Null
    Select-Combo 2 0
    Wait-Until 'fit to screen' { (Send-Mpv @('get_property', 'panscan')) -eq 0 } | Out-Null
    Write-Output 'Audio selection, subtitle selection, and fit/crop reached MPV.'

    Invoke-Button 'Pause'
    Wait-Until 'Pause to reach MPV' { Send-Mpv @('get_property', 'pause') } | Out-Null
    Invoke-Button 'Play'
    Wait-Until 'Play to reach MPV' { -not (Send-Mpv @('get_property', 'pause')) } | Out-Null
    Invoke-Button 'Fullscreen'
    Wait-Until 'borderless fullscreen' { Find-Control 'Exit fullscreen' } | Out-Null
    if (-not (Send-Mpv @('get_property', 'vo-configured'))) { throw 'Fullscreen lost the embedded video output.' }
    Invoke-Button 'Exit fullscreen'
    Wait-Until 'windowed playback' { Find-Control 'Fullscreen' } | Out-Null
    Send-Mpv @('seek', 16, 'absolute+exact') | Out-Null
    Wait-Until 'position 16 seconds' { (Send-Mpv @('get_property', 'time-pos')) -ge 16 } | Out-Null
    Close-Player
    Write-Output 'Pause, play, fullscreen and graceful MPV shutdown passed.'

    Launch-Player $clip
    Open-Pipe
    Wait-Until 'the saved playback position' { (Send-Mpv @('get_property', 'time-pos')) -ge 16 } 8 | Out-Null
    $resume = Send-Mpv @('get_property', 'time-pos')
    if ($resume -ge 23) { throw "Unexpected resume position $resume." }
    Invoke-Button 'Stop'
    Wait-Until 'stopped playback' { Send-Mpv @('get_property', 'idle-active') } | Out-Null
    Close-Player
    Write-Output "Resume at $resume seconds and Stop passed."

    Launch-Player $clip
    Open-Pipe
    Wait-Until 'video before forced launcher termination' { Send-Mpv @('get_property', 'vo-configured') } | Out-Null
    $childId = $script:child.ProcessId
    $script:application.Kill()
    if (-not $script:application.WaitForExit(6000)) { throw 'Forced launcher termination timed out.' }
    Wait-Until 'kill-on-close Job Object cleanup' {
        -not (Get-Process -Id $childId -ErrorAction SilentlyContinue)
    } | Out-Null
    Write-Output 'Forced launcher termination also removed its MPV child.'
}
finally {
    if ($script:pipe) { $script:pipe.Dispose() }
    if ($script:application -and -not $script:application.HasExited) {
        $script:application.Kill()
        $script:application.WaitForExit(6000) | Out-Null
    }
    Remove-Item -LiteralPath $clip -ErrorAction SilentlyContinue
}
