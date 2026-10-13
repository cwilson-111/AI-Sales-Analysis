# Registers a scheduled task that runs `sca run` in the background whenever
# you log on, and restarts it if it exits. Run from any PowerShell (no admin
# needed): powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
#
# It runs as you, in your session, because Ollama and the GPU are yours.
# Logs: %LOCALAPPDATA%\SalesCallAnalysis\logs\service.log

$ErrorActionPreference = 'Stop'
$TaskName = 'SalesCallAnalysis'
$Root = Split-Path -Parent $PSScriptRoot
$Pythonw = Join-Path $Root '.venv\Scripts\pythonw.exe'

if (-not (Test-Path $Pythonw)) {
    throw "No virtual environment at $Root\.venv. See README.md, 'Install'."
}
if (-not (Test-Path (Join-Path $Root 'config\.env'))) {
    throw "No config\.env. Copy config\.env.example to config\.env and fill it in."
}

$action = New-ScheduledTaskAction -Execute $Pythonw -Argument '-m sales_call_analysis run' -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew -StartWhenAvailable
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description 'Analyzes recorded HubSpot calls (Sales Call Analysis).' -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Host "Task '$TaskName' registered and started. Check progress with: .venv\Scripts\sca.exe status"
