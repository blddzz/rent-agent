param(
    [string[]]$TestPaths = @('tests/test_v2_mysql.py')
)

$ErrorActionPreference = 'Stop'

if ($TestPaths.Count -eq 0) {
    throw 'TestPaths must contain at least one pytest path.'
}

$backendDir = Split-Path -Parent $PSScriptRoot
$mysqldCmd = Get-Command mysqld -ErrorAction SilentlyContinue
if ($null -eq $mysqldCmd) {
    throw 'mysqld.exe not found in PATH.'
}
$mysqld = $mysqldCmd.Source

$runId = [Guid]::NewGuid().ToString('N').Substring(0, 12)
$tempBase = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\', '/')
$expectedLeaf = "rent-agent-v2-mysql-$runId"
$tempRoot = [System.IO.Path]::GetFullPath((Join-Path $tempBase $expectedLeaf))
$dataDir = Join-Path $tempRoot 'data'
$bootstrapFile = Join-Path $tempRoot 'bootstrap.sql'
$logFile = Join-Path $tempRoot 'mysqld.log'

$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()

$rootPassword = [Guid]::NewGuid().ToString('N')
$appPassword = [Guid]::NewGuid().ToString('N')
$v1Db = 'rent_agent_v1_test'
$v2Db = 'rent_agent_v2_test'
$proc = $null
$exitCode = 1

try {
    New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
    & $mysqld --no-defaults --initialize-insecure "--datadir=$dataDir" "--log-error=$logFile"
    if ($LASTEXITCODE -ne 0) {
        throw "mysqld --initialize-insecure failed with exit code $LASTEXITCODE"
    }

    @"
ALTER USER 'root'@'localhost' IDENTIFIED BY '$rootPassword';
CREATE DATABASE $v1Db CHARACTER SET utf8mb4;
CREATE DATABASE $v2Db CHARACTER SET utf8mb4;
CREATE USER 'rent_agent'@'127.0.0.1' IDENTIFIED BY '$appPassword';
GRANT ALL PRIVILEGES ON $v1Db.* TO 'rent_agent'@'127.0.0.1';
GRANT ALL PRIVILEGES ON $v2Db.* TO 'rent_agent'@'127.0.0.1';
FLUSH PRIVILEGES;
"@ | Set-Content -LiteralPath $bootstrapFile -Encoding ascii

    $argsList = @(
        '--no-defaults',
        "--datadir=$dataDir",
        "--init-file=$bootstrapFile",
        "--log-error=$logFile",
        '--bind-address=127.0.0.1',
        "--port=$port",
        '--mysqlx=OFF',
        '--skip-log-bin'
    )
    $proc = Start-Process -FilePath $mysqld -ArgumentList $argsList -WindowStyle Hidden -PassThru

    $env:V2_TEST_MYSQL_HOST = '127.0.0.1'
    $env:V2_TEST_MYSQL_PORT = "$port"
    $env:V2_TEST_MYSQL_USER = 'rent_agent'
    $env:V2_TEST_MYSQL_PASSWORD = $appPassword
    $env:V2_TEST_MYSQL_V1_DB = $v1Db
    $env:V2_TEST_MYSQL_V2_DB = $v2Db

    $ready = $false
    Push-Location $backendDir
    try {
        for ($i = 0; $i -lt 60; $i++) {
            if ($proc.HasExited) {
                throw "Temporary mysqld exited early with code $($proc.ExitCode)"
            }
            uv run --locked python -c "import os, pymysql; c = pymysql.connect(host='127.0.0.1', port=int(os.environ['V2_TEST_MYSQL_PORT']), user='rent_agent', password=os.environ['V2_TEST_MYSQL_PASSWORD'], database='rent_agent_v2_test', connect_timeout=1); c.close()" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $ready = $true
                break
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ready) {
            throw 'Temporary mysqld did not become ready within 30 seconds.'
        }

        uv run --locked pytest @TestPaths -v --tb=short
        $exitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    Remove-Item Env:V2_TEST_MYSQL_* -ErrorAction SilentlyContinue
    if ($null -ne $proc -and -not $proc.HasExited) {
        # MySQL 8 on Windows spawns a child mysqld.exe that keeps InnoDB files open.
        $childPids = @(
            Get-CimInstance Win32_Process -Filter "ParentProcessId = $($proc.Id)" -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -eq 'mysqld.exe' } |
                ForEach-Object { $_.ProcessId }
        )
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        $proc.WaitForExit(10000) | Out-Null
        foreach ($childPid in $childPids) {
            $childProc = Get-Process -Id $childPid -ErrorAction SilentlyContinue
            if ($null -ne $childProc) {
                Stop-Process -Id $childPid -Force -ErrorAction SilentlyContinue
                $childProc.WaitForExit(10000) | Out-Null
            }
        }
    }
    if (Test-Path -LiteralPath $tempRoot) {
        $resolvedBase = [System.IO.Path]::GetFullPath($tempBase).TrimEnd('\', '/')
        $resolvedRoot = [System.IO.Path]::GetFullPath($tempRoot)
        $expectedRoot = [System.IO.Path]::GetFullPath((Join-Path $resolvedBase $expectedLeaf))
        $item = Get-Item -LiteralPath $resolvedRoot -Force -ErrorAction SilentlyContinue
        $isSafePath = (
            [System.IO.Path]::IsPathRooted($resolvedRoot) -and
            [string]::Equals($resolvedRoot, $expectedRoot, [System.StringComparison]::OrdinalIgnoreCase) -and
            [string]::Equals((Split-Path -Parent $resolvedRoot).TrimEnd('\', '/'), $resolvedBase, [System.StringComparison]::OrdinalIgnoreCase) -and
            $null -ne $item -and
            $item.PSIsContainer -and
            -not ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
        )
        if (-not $isSafePath) {
            [Console]::Error.WriteLine("Refusing to remove unexpected temporary MySQL directory: $resolvedRoot")
            if ($exitCode -eq 0) {
                $exitCode = 1
            }
        } else {
            $removed = $false
            $lastError = $null
            $maxAttempts = 10
            for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
                try {
                    Remove-Item -LiteralPath $resolvedRoot -Recurse -Force -ErrorAction Stop
                    if (-not (Test-Path -LiteralPath $resolvedRoot)) {
                        $removed = $true
                        break
                    }
                    $lastError = 'Directory still exists after Remove-Item.'
                } catch {
                    $lastError = $_.Exception.Message
                }
                if ($attempt -lt $maxAttempts) {
                    Start-Sleep -Milliseconds ([Math]::Min(750, 200 * $attempt))
                }
            }
            if (-not $removed) {
                [Console]::Error.WriteLine("Failed to clean up temporary MySQL directory after $maxAttempts attempts: $resolvedRoot ($lastError)")
                if ($exitCode -eq 0) {
                    $exitCode = 1
                }
            }
        }
    }
}

exit $exitCode
