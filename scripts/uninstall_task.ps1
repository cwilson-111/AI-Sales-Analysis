# Stops and removes the scheduled task that install_task.ps1 registered.
# Leaves the job journal and logs in %LOCALAPPDATA%\SalesCallAnalysis.

$ErrorActionPreference = 'Stop'
$TaskName = 'SalesCallAnalysis'

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Task '$TaskName' removed."
} else {
    Write-Host "No task named '$TaskName'."
}
