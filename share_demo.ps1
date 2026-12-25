# Free live HTTPS demo link for Textile Loop AI (staging port 8766 + Cloudflare Quick Tunnel).
# Stop with Ctrl+C to shut down both the server and public tunnel immediately.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "C:\Users\acer\miniconda3\envs\aifabric\python.exe"
if (-not (Test-Path $Py)) { throw "Conda env 'aifabric' not found at $Py" }

$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
$cf = if ($cfCmd) { $cfCmd.Source } else { $null }
if (-not $cf) {
    $cand = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
    if (Test-Path $cand) { $cf = $cand }
}
if (-not $cf) {
    $cand = "C:\Program Files\cloudflared\cloudflared.exe"
    if (Test-Path $cand) { $cf = $cand }
}
if (-not $cf) { throw "cloudflared not found. Install via: winget install --id Cloudflare.cloudflared" }

$env:LOOP_TUNNEL = "1"
$env:LOOP_STAGE_PORT = "8766"
Write-Host "Starting Textile Loop AI staging server on http://127.0.0.1:8766 ..." -ForegroundColor Cyan
$srv = Start-Process -FilePath $Py -ArgumentList "phases/phase4/staging_server.py" -WorkingDirectory $Root -PassThru -NoNewWindow

try {
    # Wait for /health before opening public tunnel
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:8766/health" -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Staging server failed to start on port 8766." }
    Write-Host "Server ready! Opening free Cloudflare HTTPS tunnel (look for https://*.trycloudflare.com) ..." -ForegroundColor Green
    & $cf tunnel --url http://127.0.0.1:8766 --no-autoupdate
}
finally {
    if ($srv -and -not $srv.HasExited) {
        Write-Host "Stopping staging server ..." -ForegroundColor Yellow
        Stop-Process -Id $srv.Id -Force
    }
}
