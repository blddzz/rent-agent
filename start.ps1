param(
    [ValidateRange(1, 65535)][int]$BackendPort = 8081,
    [ValidateRange(1, 65535)][int]$FrontendPort = 4173,
    [ValidateSet('', 'sqlite', 'mysql')]
    [string]$DbBackend = '',
    [switch]$OpenBrowser,
    [switch]$LegacyV1
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root 'backend'
$frontendDir = Join-Path $root 'frontend'
$envFile = Join-Path $backendDir '.env'
$localMysqlDir = Join-Path $root '.local\mysql'
$mysqlAdminIni = Join-Path $root '.local\mysql-admin.ini'
$mysqlLogFile = Join-Path $root '.local\mysql-start.log'
$mysqlErrFile = Join-Path $root '.local\mysql-start.err.log'

function Read-DotEnvMap([string]$Path) {
    $map = @{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($line in (Get-Content -Path $Path -ErrorAction SilentlyContinue)) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#')) { continue }
        $idx = $trimmed.IndexOf('=')
        if ($idx -le 0) { continue }
        $key = $trimmed.Substring(0, $idx).Trim()
        $val = $trimmed.Substring($idx + 1).Trim().Trim('"').Trim("'")
        $map[$key] = $val
    }
    return $map
}

function Test-TcpPort([string]$HostName, [int]$Port) {
    $client = $null
    try {
        $client = [System.Net.Sockets.TcpClient]::new()
        $async = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(300)) { return $false }
        $client.EndConnect($async)
        return $true
    } catch {
        return $false
    } finally {
        if ($client) { $client.Dispose() }
    }
}

$app = if ($LegacyV1) { 'app.main:app' } else { 'app.v2_main:app' }
$page = if ($LegacyV1) { '/v1.html' } else { '/' }
$status = if ($LegacyV1) { '/api/system/status' } else { '/api/v2/status' }
$frontendUrl = "http://127.0.0.1:$FrontendPort$page"
$backendUrl = "http://127.0.0.1:$BackendPort$status"
if ($BackendPort -eq $FrontendPort -or (Test-TcpPort '127.0.0.1' $BackendPort) -or (Test-TcpPort '127.0.0.1' $FrontendPort)) {
    throw "Ports $BackendPort and $FrontendPort must be distinct and free. Choose -BackendPort and -FrontendPort."
}

$dotEnv = Read-DotEnvMap $envFile
$dbKey = if ($LegacyV1) { 'RENT_DB_BACKEND' } else { 'RENT_V2_DB_BACKEND' }
$previousDbBackend = [Environment]::GetEnvironmentVariable($dbKey)
$effectiveBackend = if ($DbBackend) {
    $DbBackend
} elseif ($previousDbBackend) {
    $previousDbBackend
} elseif ($dotEnv[$dbKey]) {
    $dotEnv[$dbKey]
} elseif ($LegacyV1 -and -not ($env:RENT_DB_SQLITE_PATH -or $dotEnv.ContainsKey('RENT_DB_SQLITE_PATH')) -and
          ($env:RENT_DB_PASSWORD -or $dotEnv['RENT_DB_PASSWORD'])) {
    'mysql'
} else {
    'sqlite'
}

$mysqlPort = 3307
if ($env:RENT_DB_PORT -match '^\d+$') {
    $mysqlPort = [int]$env:RENT_DB_PORT
} elseif ($dotEnv.ContainsKey('RENT_DB_PORT') -and ($dotEnv['RENT_DB_PORT'] -match '^\d+$')) {
    $mysqlPort = [int]$dotEnv['RENT_DB_PORT']
}

$previousApiTarget = $env:VITE_API_TARGET
$mysqlProc = $null
$backendProc = $null
$frontendProc = $null

try {
    if ($DbBackend) {
        [Environment]::SetEnvironmentVariable($dbKey, $DbBackend)
    }
    $env:VITE_API_TARGET = "http://127.0.0.1:$BackendPort"

    if ($LegacyV1 -and $effectiveBackend -eq 'mysql') {
        if (Test-TcpPort '127.0.0.1' $mysqlPort) {
            Write-Host "Using running MySQL on 127.0.0.1:$mysqlPort." -ForegroundColor DarkCyan
        } elseif ((Test-Path $localMysqlDir) -and (Get-Command 'mysqld' -ErrorAction SilentlyContinue)) {
            Write-Host "Starting local MySQL on 127.0.0.1:$mysqlPort ..." -ForegroundColor Cyan
            $mysqlProc = Start-Process -FilePath 'mysqld' `
                -ArgumentList @('--no-defaults', "--datadir=$localMysqlDir", '--bind-address=127.0.0.1', "--port=$mysqlPort", '--mysqlx=OFF', '--console') `
                -RedirectStandardOutput $mysqlLogFile `
                -RedirectStandardError $mysqlErrFile `
                -WindowStyle Hidden `
                -PassThru

            $ready = $false
            for ($i = 0; $i -lt 30; $i++) {
                if ($mysqlProc.HasExited) {
                    throw "Local MySQL exited early (code $($mysqlProc.ExitCode)). Check $mysqlErrFile"
                }
                if (Test-TcpPort '127.0.0.1' $mysqlPort) {
                    $ready = $true
                    break
                }
                Start-Sleep -Milliseconds 500
            }
            if (-not $ready) {
                throw "Timed out waiting for local MySQL on 127.0.0.1:$mysqlPort. Check $mysqlErrFile"
            }
        } else {
            Write-Host "Warning: MySQL backend selected, but 127.0.0.1:$mysqlPort is not listening." -ForegroundColor Yellow
        }
    }

    Write-Host "Starting rent-agent backend on http://127.0.0.1:$BackendPort ($effectiveBackend) ..." -ForegroundColor Cyan
    $backendProc = Start-Process -FilePath 'uv' `
        -ArgumentList @('run', '--locked', 'uvicorn', $app, '--host', '127.0.0.1', '--port', "$BackendPort") `
        -WorkingDirectory $backendDir `
        -NoNewWindow `
        -PassThru

    Write-Host "Starting rent-agent frontend on http://127.0.0.1:$FrontendPort ..." -ForegroundColor Cyan
    $frontendProc = Start-Process -FilePath 'npm.cmd' `
        -ArgumentList @('run', 'dev', '--', '--host', '127.0.0.1', '--port', "$FrontendPort") `
        -WorkingDirectory $frontendDir `
        -NoNewWindow `
        -PassThru

    Write-Host ""
    Write-Host "rent-agent starting ($app)" -ForegroundColor Green
    Write-Host "  Frontend : $frontendUrl" -ForegroundColor Green
    Write-Host "  Backend  : $backendUrl" -ForegroundColor Green
    if ($mysqlProc) {
        Write-Host "  MySQL    : 127.0.0.1:$mysqlPort (.local\mysql)" -ForegroundColor Green
    }
    $waitingForBrowser = $OpenBrowser
    $browserDeadline = [DateTime]::UtcNow.AddMinutes(2)
    Write-Host "Press Ctrl+C or close this window to stop all services." -ForegroundColor DarkGray
    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        if ($waitingForBrowser -and [DateTime]::UtcNow -ge $browserDeadline) {
            Write-Warning "Still waiting for startup. Open $frontendUrl manually when ready."
            $waitingForBrowser = $false
        } elseif ($waitingForBrowser -and (Test-TcpPort '127.0.0.1' $BackendPort) -and (Test-TcpPort '127.0.0.1' $FrontendPort)) {
            try {
                Start-Process $frontendUrl
            } catch {
                Write-Warning "Could not open the browser. Open $frontendUrl manually."
            }
            $waitingForBrowser = $false
        }
        if ($mysqlProc -and $mysqlProc.HasExited) {
            throw "Local MySQL exited unexpectedly (code $($mysqlProc.ExitCode))."
        }
        Start-Sleep -Milliseconds 400
    }
    if ($backendProc.HasExited) { throw "Backend exited (code $($backendProc.ExitCode))." }
    throw "Frontend exited (code $($frontendProc.ExitCode))."
} finally {
    foreach ($proc in @($frontendProc, $backendProc)) {
        if ($proc -and -not $proc.HasExited) {
            & taskkill.exe /T /F /PID $proc.Id 2>$null | Out-Null
        }
    }
    if ($mysqlProc -and -not $mysqlProc.HasExited) {
        if ((Test-Path $mysqlAdminIni) -and (Get-Command 'mysqladmin' -ErrorAction SilentlyContinue)) {
            & mysqladmin "--defaults-file=$mysqlAdminIni" --host=127.0.0.1 "--port=$mysqlPort" shutdown 2>$null | Out-Null
            $mysqlProc.WaitForExit(5000) | Out-Null
        }
        if (-not $mysqlProc.HasExited) {
            & taskkill.exe /T /F /PID $mysqlProc.Id 2>$null | Out-Null
        }
    }
    [Environment]::SetEnvironmentVariable($dbKey, $previousDbBackend)
    if ($null -eq $previousApiTarget) {
        Remove-Item Env:VITE_API_TARGET -ErrorAction SilentlyContinue
    } else {
        $env:VITE_API_TARGET = $previousApiTarget
    }
}
