<#
.SYNOPSIS
    Colorized, low-noise view of a DSServer log file.

.DESCRIPTION
    Reads the plain-text console log that start_persistent.py writes and
    colors each line by severity. The log file itself stays plain text;
    coloring happens here at display time, so other tools can still read it.

    Lines from uvicorn's access log (if any) are dimmed; our own [chat] and
    [failure] lines are the primary signal.

.EXAMPLE
    .\scripts\log-view.ps1 -Config gemini
    .\scripts\log-view.ps1 -Config gemini -Follow
    .\scripts\log-view.ps1 -Config deepseek -Tail 50 -Follow
#>
param(
    [ValidateSet('gemini', 'deepseek')]
    [string]$Config = 'gemini',

    [ValidateSet('prod', 'test')]
    [string]$Env = 'prod',

    [int]$Tail = 40,

    [switch]$Follow
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$logPath = Join-Path $root "dsserver-$Config-$Env.log"

# Every console window starts out looking identical, so a log follower that
# does not name itself is indistinguishable from any other black window.
# The port mirrors config.port_for(): gemini 8788/8790, deepseek 8787/8789.
$port = if ($Config -eq 'gemini') { if ($Env -eq 'test') { 8790 } else { 8788 } }
        else { if ($Env -eq 'test') { 8789 } else { 8787 } }
try {
    $Host.UI.RawUI.WindowTitle = "DSServer $port · $Config-$Env · log"
} catch {
    # A host without a title bar (redirected output) is not an error here.
}

if (-not (Test-Path $logPath)) {
    Write-Host "Log not found: $logPath" -ForegroundColor Red
    exit 1
}

function Write-Line([string]$line) {
    $color = 'Gray'
    $useBg = $false

    if ($line -match '^\[failure\]') {
        $useBg = $true
        if ($line -match 'status=429') { $color = 'Yellow' }
        elseif ($line -match 'status=5\d\d') { $color = 'Red' }
        else { $color = 'DarkYellow' }
    }
    elseif ($line -match '^\[chat\]') {
        if ($line -match 'status=2\d\d') { $color = 'Green' }
        elseif ($line -match 'status=429') { $color = 'Yellow' }
        else { $color = 'DarkYellow' }
    }
    elseif ($line -match '^INFO:') {
        $color = 'DarkGray'
    }
    elseif ($line -match 'Serving on') {
        $color = 'Cyan'
    }

    # Model id sits between the "[tag] HH:MM:SS " prefix and the first " | ".
    # Highlight just that slice and use -NoNewline so the severity colour of
    # the rest of the line is preserved. Do NOT bake ANSI codes into the log
    # file itself: Write-Host would then have its colour reset by \033[0m.
    $modelMatch = [regex]::Match($line, '^(\[[^\]]+\] \d{2}:\d{2}:\d{2} )([^|]+?)( \| .*)$')
    if ($modelMatch.Success) {
        $prefix = $modelMatch.Groups[1].Value
        $model = $modelMatch.Groups[2].Value.TrimEnd()
        $rest = $modelMatch.Groups[3].Value
        if ($useBg) {
            Write-Host $prefix -ForegroundColor $color -BackgroundColor 'Black' -NoNewline
            Write-Host $model -ForegroundColor 'Cyan' -BackgroundColor 'Black' -NoNewline
            Write-Host $rest -ForegroundColor $color -BackgroundColor 'Black'
        } else {
            Write-Host $prefix -ForegroundColor $color -NoNewline
            Write-Host $model -ForegroundColor 'Cyan' -NoNewline
            Write-Host $rest -ForegroundColor $color
        }
        return
    }

    if ($useBg) {
        Write-Host $line -ForegroundColor $color -BackgroundColor 'Black'
    } else {
        Write-Host $line -ForegroundColor $color
    }
}

Write-Host "=== $logPath (Ctrl+C to stop) ===" -ForegroundColor Cyan
# The log file is UTF-8; force that encoding so non-ASCII upstream messages
# render correctly even when the console codepage is GBK.
Get-Content -Path $logPath -Tail $Tail -Encoding UTF8 | ForEach-Object { Write-Line $_ }

if ($Follow) {
    Get-Content -Path $logPath -Wait -Tail 0 -Encoding UTF8 | ForEach-Object { Write-Line $_ }
}
