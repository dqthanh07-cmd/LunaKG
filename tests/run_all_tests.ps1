#Requires -Version 5.1
<#
.SYNOPSIS
    Chay toan bo kiem tra tu dong LunaMedia (Build, Static Audit, .NET xUnit, Python unittest)
    va xuat bao cao tieng Viet UTF-8 ra tests/reports/latest_report.md.
#>

param(
    [switch]$SkipCleanBuild
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

$results = New-Object System.Collections.Generic.List[object]
$overallSuccess = $true

function Add-StepResult {
    param(
        [string]$Id,
        [string]$Name,
        [bool]$Passed,
        [double]$Seconds,
        [string]$Detail
    )

    $status = if ($Passed) { 'PASS' } else { 'FAIL' }
    $script:results.Add([PSCustomObject]@{
        Id      = $Id
        Name    = $Name
        Status  = $status
        Seconds = [Math]::Round($Seconds, 2)
        Detail  = $Detail
    })

    if (-not $Passed) {
        $script:overallSuccess = $false
    }

    $color = if ($Passed) { 'Green' } else { 'Red' }
    Write-Host ("[{0}] {1} - {2} ({3:F2}s): {4}" -f $status, $Id, $Name, $Seconds, $Detail) -ForegroundColor $color
}

function Invoke-NativeCapture {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $FilePath @Arguments 2>&1 | ForEach-Object { $_.ToString() }
        $exitCode = $LASTEXITCODE
        return [PSCustomObject]@{
            ExitCode = $exitCode
            Output   = ($output -join "`n")
        }
    }
    finally {
        $ErrorActionPreference = $prevEap
    }
}

try {
    # =========================================================================
    # BUOC 1 (TC-42): Build sach ung dung chinh
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $buildArgs = if ($SkipCleanBuild) {
        @('build', '.\src\LunaMedia.Player\LunaMedia.Player.csproj')
    } else {
        @('build', '.\src\LunaMedia.Player\LunaMedia.Player.csproj', '--no-incremental')
    }
    $buildRes = Invoke-NativeCapture -FilePath 'dotnet' -Arguments $buildArgs
    $buildExit = $buildRes.ExitCode
    $buildText = $buildRes.Output
    $sw.Stop()

    $warnMatch = [regex]::Match($buildText, '(\d+)\s+Warning\(s\)')
    $errMatch = [regex]::Match($buildText, '(\d+)\s+Error\(s\)')
    $warningsCount = if ($warnMatch.Success) { [int]$warnMatch.Groups[1].Value } else { -1 }
    $errorsCount = if ($errMatch.Success) { [int]$errMatch.Groups[1].Value } else { -1 }
    $buildPassed = ($buildExit -eq 0) -and ($warningsCount -eq 0) -and ($errorsCount -eq 0)
    $buildDetail = if ($buildPassed) {
        '0 Warning(s), 0 Error(s)'
    } else {
        "Exit=$buildExit, Warnings=$warningsCount, Errors=$errorsCount"
    }
    Add-StepResult -Id 'TC-42' -Name 'Build sach LunaMedia.Player' -Passed $buildPassed -Seconds $sw.Elapsed.TotalSeconds -Detail $buildDetail

    # =========================================================================
    # BUOC 2A (TC-43): Doi chieu SHA-256 dong bo tools -> bin\Debug\net10.0-windows
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $projDir = Join-Path $RepoRoot 'src\LunaMedia.Player'
    $csprojPath = Join-Path $projDir 'LunaMedia.Player.csproj'
    $binBase = Join-Path $projDir 'bin\Debug\net10.0-windows'
    [xml]$csprojXml = Get-Content -Path $csprojPath -Encoding UTF8

    $packagedFiles = New-Object System.Collections.Generic.List[object]
    $seenRelPaths = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

    foreach ($ig in $csprojXml.Project.ItemGroup) {
        foreach ($contentNode in $ig.Content) {
            if (-not $contentNode.Include) { continue }
            $patterns = $contentNode.Include -split ';'
            foreach ($rawPattern in $patterns) {
                $pat = $rawPattern.Trim()
                if ([string]::IsNullOrWhiteSpace($pat)) { continue }
                $patDir = Split-Path -Path $pat -Parent
                $patLeaf = Split-Path -Path $pat -Leaf
                $absDir = [System.IO.Path]::GetFullPath((Join-Path $projDir $patDir))
                $absPattern = Join-Path $absDir $patLeaf
                $matched = Get-ChildItem -Path $absPattern -File -ErrorAction SilentlyContinue
                foreach ($mf in $matched) {
                    $relFromRepo = $mf.FullName.Substring($RepoRoot.Length).TrimStart('\', '/')
                    if ($seenRelPaths.Add($relFromRepo)) {
                        $packagedFiles.Add($mf)
                    }
                }
            }
        }
    }

    $totalChecked = 0
    $copyMismatches = New-Object System.Collections.Generic.List[string]
    foreach ($sf in $packagedFiles) {
        $totalChecked++
        $relFromRepo = $sf.FullName.Substring($RepoRoot.Length).TrimStart('\', '/')
        $df = Join-Path $binBase $relFromRepo
        if (-not (Test-Path $df)) {
            $copyMismatches.Add("Thieu ban copy: $relFromRepo")
            continue
        }
        $h1 = (Get-FileHash -Path $sf.FullName -Algorithm SHA256).Hash
        $h2 = (Get-FileHash -Path $df -Algorithm SHA256).Hash
        if ($h1 -ne $h2) {
            $copyMismatches.Add("Lech SHA-256: $relFromRepo")
        }
    }

    $sw.Stop()
    $shaPassed = ($totalChecked -gt 0) -and ($copyMismatches.Count -eq 0)
    $shaDetail = if ($shaPassed) {
        "Khop 100% SHA-256 ($totalChecked/$totalChecked tep dong goi theo .csproj)"
    } else {
        ($copyMismatches -join '; ')
    }
    Add-StepResult -Id 'TC-43' -Name 'SHA-256 copy parity (tools)' -Passed $shaPassed -Seconds $sw.Elapsed.TotalSeconds -Detail $shaDetail

    # =========================================================================
    # BUOC 2B (TC-44): Kiem tra UTF-8 nghiem ngat & 0 emoji surrogate >= U+1F900
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $utf8Strict = [System.Text.UTF8Encoding]::new($false, $true)
    $auditTargets = New-Object System.Collections.Generic.List[System.IO.FileInfo]

    foreach ($dirRel in @('src\LunaMedia.Player', 'tools\watermark_remover', 'tools\voice_studio', 'tests')) {
        $fullDir = Join-Path $RepoRoot $dirRel
        if (-not (Test-Path $fullDir)) { continue }
        $found = Get-ChildItem -Path $fullDir -Recurse -File | Where-Object {
            $_.FullName -notmatch '\\(bin|obj|__pycache__|ProPainter|models|\.vs)\\' -and
            $_.Extension -in @('.cs', '.xaml', '.csproj', '.py', '.md', '.ps1')
        }
        foreach ($item in $found) {
            $auditTargets.Add($item)
        }
    }

    $encodingErrors = New-Object System.Collections.Generic.List[string]
    foreach ($file in $auditTargets) {
        try {
            $bytes = [System.IO.File]::ReadAllBytes($file.FullName)
            $text = $utf8Strict.GetString($bytes)
            if ($text.Contains([char]0xFFFD)) {
                $encodingErrors.Add("$($file.Name): chua ky tu loi U+FFFD")
            }
            for ($i = 0; $i -lt $text.Length; $i++) {
                if ([char]::IsHighSurrogate($text[$i]) -and ($i + 1) -lt $text.Length -and [char]::IsLowSurrogate($text[$i + 1])) {
                    $cp = [char]::ConvertToUtf32($text[$i], $text[$i + 1])
                    if ($cp -ge 0x1F900) {
                        $encodingErrors.Add("$($file.Name): chua surrogate U+$($cp.ToString('X'))")
                        break
                    }
                    $i++
                }
            }
        } catch {
            $encodingErrors.Add("$($file.Name): khong phai UTF-8 hop le")
        }
    }

    $sw.Stop()
    $utf8Passed = ($auditTargets.Count -gt 0) -and ($encodingErrors.Count -eq 0)
    $utf8Detail = if ($utf8Passed) {
        "Hop le UTF-8 & 0 emoji >= U+1F900 ($($auditTargets.Count) tep)"
    } else {
        ($encodingErrors -join '; ')
    }
    Add-StepResult -Id 'TC-44' -Name 'UTF-8 & Emoji tofu audit' -Passed $utf8Passed -Seconds $sw.Elapsed.TotalSeconds -Detail $utf8Detail

    # =========================================================================
    # BUOC 2C (TC-45): Kiem tra {StaticResource ...} trong 3 cua so XAML
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $appXamlPath = Join-Path $RepoRoot 'src\LunaMedia.Player\App.xaml'
    $appText = [System.IO.File]::ReadAllText($appXamlPath, $utf8Strict)
    $appKeys = [regex]::Matches($appText, 'x:Key="([^"]+)"') | ForEach-Object { $_.Groups[1].Value }

    $xamlWindows = @(
        'src\LunaMedia.Player\MainWindow.xaml',
        'src\LunaMedia.Player\Views\WatermarkRemoverWindow.xaml',
        'src\LunaMedia.Player\Views\VoiceStudioWindow.xaml'
    )
    $missingResErrors = New-Object System.Collections.Generic.List[string]
    $totalResChecked = 0

    foreach ($relXaml in $xamlWindows) {
        $xamlPath = Join-Path $RepoRoot $relXaml
        if (-not (Test-Path $xamlPath)) {
            $missingResErrors.Add("Khong tim thay $relXaml")
            continue
        }
        $xamlText = [System.IO.File]::ReadAllText($xamlPath, $utf8Strict)
        $localKeys = [regex]::Matches($xamlText, 'x:Key="([^"]+)"') | ForEach-Object { $_.Groups[1].Value }
        $availableKeys = [System.Collections.Generic.HashSet[string]]::new([string[]]($appKeys + $localKeys))
        $usedKeys = [regex]::Matches($xamlText, 'StaticResource\s+([A-Za-z0-9_]+)') |
            ForEach-Object { $_.Groups[1].Value } | Select-Object -Unique

        foreach ($uk in $usedKeys) {
            $totalResChecked++
            if (-not $availableKeys.Contains($uk)) {
                $missingResErrors.Add("$(Split-Path -Leaf $relXaml) thieu StaticResource '$uk'")
            }
        }
    }

    $sw.Stop()
    $resPassed = ($totalResChecked -gt 0) -and ($missingResErrors.Count -eq 0)
    $resDetail = if ($resPassed) {
        "Du $totalResChecked/$totalResChecked StaticResource tren 3 cua so XAML"
    } else {
        ($missingResErrors -join '; ')
    }
    Add-StepResult -Id 'TC-45' -Name 'XAML StaticResource audit' -Passed $resPassed -Seconds $sw.Elapsed.TotalSeconds -Detail $resDetail

    # =========================================================================
    # BUOC 3: Chay Unit Test .NET xUnit
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $dotnetTestProj = '.\tests\dotnet\LunaMedia.Player.Tests\LunaMedia.Player.Tests.csproj'
    $dotnetRes = Invoke-NativeCapture -FilePath 'dotnet' -Arguments @('test', $dotnetTestProj)
    $dotnetTestExit = $dotnetRes.ExitCode
    $dotnetTestText = $dotnetRes.Output
    $sw.Stop()

    $passedMatch = [regex]::Match($dotnetTestText, 'Passed:\s*(\d+)')
    $failedMatch = [regex]::Match($dotnetTestText, 'Failed:\s*(\d+)')
    $passedCount = if ($passedMatch.Success) { [int]$passedMatch.Groups[1].Value } else { 0 }
    $failedCount = if ($failedMatch.Success) { [int]$failedMatch.Groups[1].Value } else { -1 }
    $dotnetTestOk = ($dotnetTestExit -eq 0) -and ($passedCount -gt 0) -and ($failedCount -eq 0)
    $dotnetTestDetail = if ($dotnetTestOk) {
        "Passed=$passedCount, Failed=$failedCount"
    } else {
        $tail = ($dotnetTestText -split "`r?`n" | Select-Object -Last 8) -join ' | '
        "Exit=$dotnetTestExit, Passed=$passedCount, Failed=$failedCount :: $tail"
    }
    Add-StepResult -Id 'xUnit' -Name '.NET Unit Tests (LunaMedia.Player.Tests)' -Passed $dotnetTestOk -Seconds $sw.Elapsed.TotalSeconds -Detail $dotnetTestDetail

    # =========================================================================
    # BUOC 4: Chay Unit/Integration Test Python (unittest)
    # =========================================================================
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $pyRes = Invoke-NativeCapture -FilePath 'python' -Arguments @('-m', 'unittest', 'discover', '-s', 'tests/python', '-v')
    $pyExit = $pyRes.ExitCode
    $pyText = $pyRes.Output
    $sw.Stop()

    $ranMatch = [regex]::Match($pyText, 'Ran\s+(\d+)\s+test')
    $ranCount = if ($ranMatch.Success) { [int]$ranMatch.Groups[1].Value } else { 0 }
    $pyOk = ($pyExit -eq 0) -and ($ranCount -gt 0) -and ($pyText -match '\bOK\b')
    $pyDetail = if ($pyOk) {
        "Ran $ranCount tests -> OK"
    } else {
        $tail = ($pyText -split "`r?`n" | Select-Object -Last 8) -join ' | '
        "Exit=$pyExit, Ran=$ranCount :: $tail"
    }
    Add-StepResult -Id 'PyTest' -Name 'Python Unittest Suite (tests/python)' -Passed $pyOk -Seconds $sw.Elapsed.TotalSeconds -Detail $pyDetail
}
finally {
    # =========================================================================
    # XUAT BAO CAO TONG HOP UTF-8
    # =========================================================================
    $reportDir = Join-Path $RepoRoot 'tests\reports'
    if (-not (Test-Path $reportDir)) {
        New-Item -ItemType Directory -Path $reportDir -Force | Out-Null
    }

    $reportPath = Join-Path $reportDir 'latest_report.md'
    $nowStr = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz')
    $overallBadge = if ($overallSuccess) { 'PASS (Dat toan bo)' } else { 'FAIL (Co muc khong dat)' }

    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine('# Báo Cáo Kiểm Thử Tự Động LunaMedia')
    [void]$sb.AppendLine('')
    [void]$sb.AppendLine("- **Thời gian chạy**: $nowStr")
    [void]$sb.AppendLine("- **Kết quả tổng**: **$overallBadge**")
    [void]$sb.AppendLine('')
    [void]$sb.AppendLine('| Bước / Mã TC | Hạng mục | Trạng thái | Thời gian (s) | Chi tiết |')
    [void]$sb.AppendLine('| :--- | :--- | :---: | :---: | :--- |')
    foreach ($r in $results) {
        $safeDetail = ($r.Detail -replace '\|', '/').Trim()
        [void]$sb.AppendLine("| ``$($r.Id)`` | $($r.Name) | **$($r.Status)** | $($r.Seconds) | $safeDetail |")
    }

    $failedItems = @($results | Where-Object { $_.Status -ne 'PASS' })
    if ($failedItems.Count -gt 0) {
        [void]$sb.AppendLine('')
        [void]$sb.AppendLine('## Tóm Tắt Lỗi Cần Xử Lý')
        foreach ($f in $failedItems) {
            [void]$sb.AppendLine("- **$($f.Id) ($($f.Name))**: $($f.Detail)")
        }
    }

    [System.IO.File]::WriteAllText($reportPath, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    Write-Host "`nBao cao da duoc luu tai: $reportPath" -ForegroundColor Cyan
    Pop-Location
}

if (-not $overallSuccess) {
    exit 1
}
exit 0
