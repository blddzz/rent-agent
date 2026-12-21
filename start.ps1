param(
    [int]$BackendPort = 8081,
    [int]$FrontendPort = 4173,
    [ValidateSet('', 'sqlite', 'mysql')]
    [string]$DbBackend = '',
    [switch]$OpenBrowser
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

$dotEnv = Read-DotEnvMap $envFile
$effectiveBackend = if ($DbBackend) {
    $DbBackend
} elseif ($env:RENT_DB_BACKEND) {
    $env:RENT_DB_BACKEND
} elseif ($dotEnv.ContainsKey('RENT_DB_BACKEND') -and $dotEnv['RENT_DB_BACKEND']) {
    $dotEnv['RENT_DB_BACKEND']
} elseif ($dotEnv.ContainsKey('RENT_DB_PASSWORD') -and $dotEnv['RENT_DB_PASSWORD']) {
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

$previousDbBackend = $env:RENT_DB_BACKEND
$previousApiTarget = $env:VITE_API_TARGET
$mysqlProc = $null
$backendProc = $null
$frontendProc = $null

try {
    if ($DbBackend) {
        $env:RENT_DB_BACKEND = $DbBackend
    }
    $env:VITE_API_TARGET = "http://127.0.0.1:$BackendPort"

    if ($effectiveBackend -eq 'mysql') {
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
        -ArgumentList @('run', '--locked', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', "$BackendPort") `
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
    Write-Host "rent-agent is running:" -ForegroundColor Green
    Write-Host "  Frontend : http://127.0.0.1:$FrontendPort/" -ForegroundColor Green
    Write-Host "  Backend  : http://127.0.0.1:$BackendPort/api/system/status" -ForegroundColor Green
    if ($mysqlProc) {
        Write-Host "  MySQL    : 127.0.0.1:$mysqlPort (.local\mysql)" -ForegroundColor Green
    } elseif ($effectiveBackend -eq 'sqlite') {
        Write-Host "  Storage  : SQLite (.local\rent_agent.db)" -ForegroundColor Green
    }
    if ($OpenBrowser) {
        Write-Host "Waiting for services to become ready before opening browser..." -ForegroundColor DarkCyan
        for ($i = 0; $i -lt 40; $i++) {
            if ($backendProc.HasExited -or $frontendProc.HasExited) { break }
            if ((Test-TcpPort '127.0.0.1' $BackendPort) -and (Test-TcpPort '127.0.0.1' $FrontendPort)) {
                Start-Process "http://127.0.0.1:$FrontendPort/"
                break
            }
            Start-Sleep -Milliseconds 300
        }
    }
    Write-Host "Press Ctrl+C or close this window to stop all services." -ForegroundColor DarkGray
    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        if ($mysqlProc -and $mysqlProc.HasExited) {
            Write-Host "Local MySQL exited unexpectedly (code $($mysqlProc.ExitCode))." -ForegroundColor Red
            break
        }
        Start-Sleep -Milliseconds 400
    }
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
    if ($null -eq $previousDbBackend) {
        Remove-Item Env:RENT_DB_BACKEND -ErrorAction SilentlyContinue
    } else {
        $env:RENT_DB_BACKEND = $previousDbBackend
    }
    if ($null -eq $previousApiTarget) {
        Remove-Item Env:VITE_API_TARGET -ErrorAction SilentlyContinue
    } else {
        $env:VITE_API_TARGET = $previousApiTarget
    }
}
