@echo off
setlocal
cd /d "%~dp0"
echo Stopping Muse Glimmer 1.5 server and engine...
powershell -NoProfile -Command "$root = (Get-Location).Path; $pidFile = 'server.pid'; if (Test-Path $pidFile) { $p = [int](Get-Content $pidFile -ErrorAction SilentlyContinue); if ($p -gt 0 -and $p -ne $PID) { $proc = Get-CimInstance Win32_Process -Filter \"ProcessId=$p\" -ErrorAction SilentlyContinue; if ($proc -and $proc.CommandLine -like '*server.py*') { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } }; Remove-Item $pidFile -Force -ErrorAction SilentlyContinue }; Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and ($_.Name -eq 'muse-glimmer-engine.exe' -or ($_.Name -like 'python*.exe' -and $_.CommandLine -like \"*$root*server.py*\")) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Write-Host '[OK] Stopped.'"
endlocal
