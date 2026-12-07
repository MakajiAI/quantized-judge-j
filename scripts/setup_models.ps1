# setup_models.ps1
# Download research models (BF16 originals) and create self-made quantizations.
# Project: quantized-judge-j  (measuring Youden's J of quantized LLM judges)
# Quantization: llama.cpp b11284, llama-quantize default rules, NO imatrix.
# Safe to re-run: finished downloads/quantizations are skipped, partial downloads resume.

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root    = Join-Path $env:USERPROFILE 'Projects\quantized-judge-j'
$LMS     = Join-Path $env:USERPROFILE '.lmstudio\models'
$Quant   = Join-Path $Root 'tools\llama-b11284-win-cpu\llama-quantize.exe'
$LogDir  = Join-Path $Root 'logs'
$Log     = Join-Path $LogDir 'setup_models.log'
$QLogDir = Join-Path $LogDir 'quantize'
$Threads = 16
New-Item -ItemType Directory -Force -Path $LogDir, $QLogDir | Out-Null

function Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $Log -Value $line -Encoding UTF8
}

function Get-HfTree([string]$repo) {
    return Invoke-RestMethod -UseBasicParsing -Uri ("https://huggingface.co/api/models/{0}/tree/main" -f $repo)
}

function Get-HfFile([string]$repo, $entry, [string]$destDir) {
    $path = $entry.path
    $size = [int64]$entry.size
    $sha  = $null
    if ($entry.lfs) { $sha = $entry.lfs.oid }
    $dest = Join-Path $destDir $path
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    $have = 0
    if (Test-Path $dest) { $have = (Get-Item $dest).Length }
    if ($have -eq $size) {
        Log ("skip download (complete): {0}" -f $dest)
    } else {
        Log ("download: {0}/{1}  ({2:N2} GB)" -f $repo, $path, ($size / 1GB))
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & curl.exe -L --fail --retry 10 --retry-delay 5 -C - -o $dest ("https://huggingface.co/{0}/resolve/main/{1}" -f $repo, $path)
        $code = $LASTEXITCODE; $ErrorActionPreference = $prev
        if ($code -ne 0) { throw ("curl failed ({0}): {1}" -f $code, $path) }
    }
    $actual = (Get-Item $dest).Length
    if ($actual -ne $size) { throw ("size mismatch: {0} got {1} expected {2}" -f $dest, $actual, $size) }
    if ($sha) {
        $marker = $dest + '.sha256ok'
        if (-not (Test-Path $marker)) {
            Log ("verify sha256: {0}" -f $path)
            $h = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLower()
            if ($h -ne $sha.ToLower()) { throw ("sha256 mismatch: {0}" -f $dest) }
            Set-Content -Path $marker -Value $h -Encoding ASCII
        }
    }
    Log ("ok: {0}" -f $dest)
}

# ---------- 1. Downloads ----------
Log '===== setup_models.ps1 start ====='
if (-not (Test-Path $Quant)) { throw "llama-quantize.exe not found: $Quant" }

$ggufSources = @(
    @{ repo = 'unsloth/Qwen3.5-4B-GGUF';      file = 'Qwen3.5-4B-BF16.gguf' },
    @{ repo = 'unsloth/Qwen3.5-9B-GGUF';      file = 'Qwen3.5-9B-BF16.gguf' },
    @{ repo = 'unsloth/gemma-4-E4B-it-GGUF';  file = 'gemma-4-E4B-it-BF16.gguf' }
)
foreach ($s in $ggufSources) {
    $tree  = Get-HfTree $s.repo
    $entry = $tree | Where-Object { $_.path -eq $s.file }
    if (-not $entry) { throw ("file not found on HF: {0}/{1}" -f $s.repo, $s.file) }
    Get-HfFile $s.repo $entry (Join-Path $LMS $s.repo.Replace('/', '\'))
}

$hfRepos = @('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B')
foreach ($r in $hfRepos) {
    $raw  = Get-HfTree $r
    $tree = $raw | Where-Object { $_.type -eq 'file' -and $_.path -ne '.gitattributes' }
    $dir  = Join-Path $Root ('models\hf\' + $r.Split('/')[1])
    foreach ($e in $tree) { Get-HfFile $r $e $dir }
}

# ---------- 2. Quantization (no imatrix) ----------
$jobs = @(
    @{ name = 'Qwen3.5-4B';     src = (Join-Path $LMS 'unsloth\Qwen3.5-4B-GGUF\Qwen3.5-4B-BF16.gguf');         types = @('Q8_0','Q6_K','Q5_K_M','Q4_K_M','Q3_K_M','Q2_K') },
    @{ name = 'Qwen3.5-9B';     src = (Join-Path $LMS 'unsloth\Qwen3.5-9B-GGUF\Qwen3.5-9B-BF16.gguf');         types = @('Q8_0','Q4_K_M','Q3_K_M') },
    @{ name = 'gemma-4-E4B-it'; src = (Join-Path $LMS 'unsloth\gemma-4-E4B-it-GGUF\gemma-4-E4B-it-BF16.gguf'); types = @('Q8_0','Q4_K_M','Q2_K') }
)
foreach ($j in $jobs) {
    $outDir = Join-Path $LMS ('research\' + $j.name + '-selfquant')
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    foreach ($t in $j.types) {
        $dst  = Join-Path $outDir ('{0}-{1}.gguf' -f $j.name, $t)
        $done = $dst + '.done'
        if ((Test-Path $dst) -and (Test-Path $done)) { Log ("skip quantize (done): {0}" -f $dst); continue }
        $qlog = Join-Path $QLogDir ('{0}-{1}.log' -f $j.name, $t)
        Log ("quantize: {0} -> {1}" -f $j.name, $t)
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $qargs = @(('"{0}"' -f $j.src), ('"{0}"' -f $dst), $t, $Threads)
        $p = Start-Process -FilePath $Quant -ArgumentList $qargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput ($qlog + '.out') -RedirectStandardError $qlog
        if ($p.ExitCode -ne 0) { throw ("llama-quantize failed ({0}) for {1} {2}; see {3}" -f $p.ExitCode, $j.name, $t, $qlog) }
        $sw.Stop()
        Set-Content -Path $done -Value ('{0:N0}s' -f $sw.Elapsed.TotalSeconds) -Encoding ASCII
        Log ("ok: {0}  ({1:N2} GB, {2:N0}s)" -f $dst, ((Get-Item $dst).Length / 1GB), $sw.Elapsed.TotalSeconds)
    }
}

# ---------- 3. Manifest ----------
$manifest = Join-Path $Root 'models\MANIFEST.md'
$lines = @('# Model manifest', '', ('Generated: {0}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')), 'Quantizer: llama.cpp b11284 (llama-quantize, default rules, no imatrix)', '', '| file | bytes | sha256 |', '|---|---|---|')
$files = @()
$files += Get-ChildItem -Path (Join-Path $LMS 'unsloth') -Recurse -Filter '*-BF16.gguf'
$files += Get-ChildItem -Path (Join-Path $LMS 'research') -Recurse -Filter '*.gguf'
foreach ($f in $files) {
    Log ("hash for manifest: {0}" -f $f.Name)
    $h = (Get-FileHash -Algorithm SHA256 -Path $f.FullName).Hash.ToLower()
    $lines += ('| {0} | {1} | {2} |' -f $f.FullName.Replace($env:USERPROFILE, '~'), $f.Length, $h)
}
Set-Content -Path $manifest -Value $lines -Encoding UTF8
Log ("manifest written: {0}" -f $manifest)
Log '===== SETUP COMPLETE ====='
