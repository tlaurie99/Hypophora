# Windows "caffeinate": keeps the PC from sleeping while a process runs, then lets it sleep again.
# Usage:  powershell -NoProfile -File tools\keep_awake.ps1 -WatchPid <pid>
#         powershell -NoProfile -File tools\keep_awake.ps1 -Hours 8      (no pid: fixed duration)
# The display may still turn off; only system sleep is blocked. It cannot stop a forced restart
# (e.g. Windows Update) - set active hours in Windows Update settings for that.
param([int]$WatchPid = 0, [double]$Hours = 12)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"

$deadline = (Get-Date).AddHours($Hours)
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
Write-Output "keep-awake ON (watching pid $WatchPid, max $Hours h)"
try {
    while ((Get-Date) -lt $deadline) {
        if ($WatchPid -and -not (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue)) { break }
        Start-Sleep -Seconds 30
    }
} finally {
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null   # clear: normal sleep rules again
    Write-Output "keep-awake OFF"
}
