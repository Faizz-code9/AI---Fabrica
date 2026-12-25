# Free FIXED HTTPS link for Textile Loop AI (staging port 8766 + ngrok free static domain).
# First-time setup (run ONCE in your own terminal):
#   1. Sign up free at https://dashboard.ngrok.com
#   2. Copy your authtoken and run:   ngrok config add-authtoken <YOUR_TOKEN>
#   3. Claim your free static domain under Domains (looks like something.ngrok-free.app or .dev)
#   4. Start anytime with:            .\share_demo_ngrok.ps1 -Domain "your-name.ngrok-free.app"
param(
    [string]$Domain = $env:NGROK_DOMAIN
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "C:\Users\acer\miniconda3\envs\aifabric\python.exe"
if (-not (Test-Path $Py)) { throw "Conda env 'aifabric' not found at $Py" }

$ngCmd = Get-Command ngrok -ErrorAction SilentlyContinue
$ng = if ($ngCmd) { $ngCmd.Source } else { $null }
if (-not $ng) {
    $cand = Get-ChildItem -Path "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "ngrok.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cand) { $ng = $cand.FullName }
}
if (-not $ng) { throw "ngrok not found. Restart PowerShell after install or run: winget install --id Ngrok.Ngrok" }

$env:LOOP_TUNNEL = "1"
$env:LOOP_STAGE_PORT = "8766"
$env:LOOP_ALLOWED_HOSTS = if ($Domain) { $Domain } else { "*.ngrok-free.app,*.ngrok-free.dev" }

Write-Host "Starting Textile Loop AI staging server on http://127.0.0.1:8766 ..." -ForegroundColor Cyan
$srv = Start-Process -FilePath $Py -ArgumentList "phases/phase4/staging_server.py" -WorkingDirectory $Root -PassThru -NoNewWindow

try {
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:8766/health" -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Staging server failed to start on port 8766." }
    if ($Domain) {
        $clean = $Domain -replace '^https?://',''
        Write-Host "Opening permanent ngrok HTTPS URL: https://$clean" -ForegroundColor Green
        & $ng http 8766 --url="https://$clean"
    } else {
        Write-Host "Opening ngrok HTTPS URL (pass -Domain your-name.ngrok-free.app to pin it) ..." -ForegroundColor Green
        & $ng http 8766
    }
}
finally {
    if ($srv -and -not $srv.HasExited) {
        Write-Host "Stopping staging server ..." -ForegroundColor Yellow
        Stop-Process -Id $srv.Id -Force
    }
}
