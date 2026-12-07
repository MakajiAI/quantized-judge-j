# 段階A：採点係の健康診断（採点係ごとに llama.cpp のサーバーを入れ替えて、判定セットを判定させる）
#   -Mode smoke        : 動作確認（採点係1つ × 判定のしかた2つ × 16件）
#   -Mode pilot        : 予備実験（学習用60問、1,064件 × 採点係3つ × 判定のしかた2つ）【完了】
#   -Mode check        : 本番の前の確認（本番の採点係12個がすべて動くか。すぐ判定 × 8件ずつ）
#   -Mode main-verdict : 本番1晩目（予備実験以外の学習用240問、4,277件 × 採点係11個 × すぐ判定）
#   -Mode main-verify  : 本番2晩目（同じ4,277件 × 採点係3つ × 検算してから判定）
#   途中で止めても、もう一度実行すれば終わった分を飛ばして続きから再開する
param(
    [ValidateSet('smoke', 'pilot', 'check', 'main-verdict', 'main-verify')] [string]$Mode = 'smoke',
    [string[]]$Judges = @(),
    [string[]]$JudgeModes = @(),
    [int]$Port = 8092,
    [int]$Parallel = 8,
    [int]$Ctx = 0              # 0 なら判定のしかたに合わせて決める（下の説明）
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$Root   = Split-Path -Parent $PSScriptRoot
$Tools  = Join-Path $Root 'tools'
$LogDir = Join-Path $Root 'logs'
$Stamp  = Get-Date -Format 'yyyyMMdd-HHmmss'
$Log    = Join-Path $LogDir ("judge-{0}-{1}.log" -f $Mode, $Stamp)
New-Item -ItemType Directory -Force -Path $LogDir, (Join-Path $Root 'data\judge') | Out-Null

# 採点係の名前 → モデルファイル（~\.lmstudio\models からの場所）
$ModelsRoot = Join-Path $env:USERPROFILE '.lmstudio\models'
$JudgeModels = [ordered]@{
    'qwen4b-bf16'      = 'unsloth\Qwen3.5-4B-GGUF\Qwen3.5-4B-BF16.gguf'
    'qwen4b-q8_0'      = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q8_0.gguf'
    'qwen4b-q6_k'      = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q6_K.gguf'
    'qwen4b-q5_k_m'    = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q5_K_M.gguf'
    'qwen4b-q4_k_m'    = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q4_K_M.gguf'
    'qwen4b-q3_k_m'    = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q3_K_M.gguf'
    'qwen4b-q2_k'      = 'research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q2_K.gguf'
    'qwen9b-q8_0'      = 'research\Qwen3.5-9B-selfquant\Qwen3.5-9B-Q8_0.gguf'
    'qwen9b-q4_k_m'    = 'research\Qwen3.5-9B-selfquant\Qwen3.5-9B-Q4_K_M.gguf'
    'qwen9b-q3_k_m'    = 'research\Qwen3.5-9B-selfquant\Qwen3.5-9B-Q3_K_M.gguf'
    'gemma-e4b-q8_0'   = 'research\gemma-4-E4B-it-selfquant\gemma-4-E4B-it-Q8_0.gguf'
    'gemma-e4b-q4_k_m' = 'research\gemma-4-E4B-it-selfquant\gemma-4-E4B-it-Q4_K_M.gguf'
    'gemma-e4b-q2_k'   = 'research\gemma-4-E4B-it-selfquant\gemma-4-E4B-it-Q2_K.gguf'
}

# 本番で使う採点係（docs/findings.md）
#   qwen4b-q2_k    : 予備実験で判定の行をほぼ書けなかったので除く
#   gemma-e4b-q2_k : 本番の前の確認（2026-10-16）で判定の行を1件も書けなかった（意味のない文を出力）ので除く
$MainJudges = @('qwen4b-bf16', 'qwen4b-q8_0', 'qwen4b-q6_k', 'qwen4b-q5_k_m', 'qwen4b-q4_k_m', 'qwen4b-q3_k_m',
                'qwen9b-q8_0', 'qwen9b-q4_k_m', 'qwen9b-q3_k_m', 'gemma-e4b-q8_0', 'gemma-e4b-q4_k_m')
$VerifyJudges = @('qwen4b-q8_0', 'qwen4b-q4_k_m', 'qwen9b-q4_k_m')
switch ($Mode) {
    'smoke'        { $SetName = 'pilot'; $Limit = 16; $OutName = 'smoke'; $J = @('qwen4b-q8_0'); $M = @('verdict', 'verify') }
    'pilot'        { $SetName = 'pilot'; $Limit = 0;  $OutName = 'pilot'; $J = @('qwen4b-q8_0', 'qwen4b-q2_k', 'qwen9b-q4_k_m'); $M = @('verdict', 'verify') }
    'check'        { $SetName = 'main';  $Limit = 8;  $OutName = 'check'; $J = $MainJudges;   $M = @('verdict') }
    'main-verdict' { $SetName = 'main';  $Limit = 0;  $OutName = 'main';  $J = $MainJudges;   $M = @('verdict') }
    'main-verify'  { $SetName = 'main';  $Limit = 0;  $OutName = 'main';  $J = $VerifyJudges; $M = @('verify') }
}
if (-not $Judges)     { $Judges = $J }
if (-not $JudgeModes) { $JudgeModes = $M }
# 文脈の長さ（8つ同時に処理するので、1枠あたりはこの8分の1）
#   すぐ判定だけ : 49,152（1枠 6,144 ＝ 見積書 約550 ＋ 回答 最長約4,100 ＋ 指示 約250 ＋ 出力 64）
#   検算を含む   : 65,536（1枠 8,192 ＝ 上に加えて検算の出力 上限2,048）
#   小さくするほどGPUに載る層が増えるので、大きいモデル（9B Q8_0 など）が速くなる
if ($Ctx -le 0) { $Ctx = if ($JudgeModes -contains 'verify') { 65536 } else { 49152 } }

function Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $Log -Value $line -Encoding UTF8
}

function Invoke-Download([string]$url, [string]$dest, [string]$sha) {
    if ((Test-Path $dest) -and $sha) {
        if ((Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLower() -eq $sha) { return }
        Remove-Item $dest -Force
    }
    Log ("ダウンロード: {0}" -f $url)
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & curl.exe -L --fail --retry 5 --retry-delay 3 -o $dest $url
    $code = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($code -ne 0) { throw ("ダウンロードに失敗しました ({0}): {1}" -f $code, $url) }
    if ($sha) {
        $h = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLower()
        if ($h -ne $sha) { Remove-Item $dest -Force; throw ("SHA256 が一致しません: {0}" -f $dest) }
        Log 'SHA256 照合 OK'
    }
}

# ---- 1. llama.cpp のサーバー（CUDA版、量子化と同じ b11284）を用意 ----
function Get-LlamaServer {
    $dir = Join-Path $Tools 'llama-b11284-win-cuda12'
    $exe = Join-Path $dir 'llama-server.exe'
    if (Test-Path $exe) { return $exe }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $base = 'https://github.com/ggml-org/llama.cpp/releases/download/b11284/'
    $files = @(
        @{ name = 'llama-b11284-bin-win-cuda-12.4-x64.zip';  sha = '5045d2f8f85337208c8528d03e7368f73c3f118fc127a52f9f129178bbb2cab0' },
        @{ name = 'cudart-llama-bin-win-cuda-12.4-x64.zip';  sha = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6' }
    )
    foreach ($f in $files) {
        $zip = Join-Path $Tools $f.name
        Invoke-Download ($base + $f.name) $zip $f.sha
        Log ("展開: {0}" -f $f.name)
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & tar.exe -xf $zip -C $dir
        $code = $LASTEXITCODE; $ErrorActionPreference = $prev
        if ($code -ne 0) { throw ("展開に失敗しました: {0}" -f $zip) }
    }
    if (-not (Test-Path $exe)) { throw 'llama-server.exe が見つかりません' }
    return $exe
}

# ---- 2. Python（3.9以上）を探す。なければ持ち運び版を用意 ----
function Get-Python {
    $cands = @()
    $c = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($c) { $cands += @{ exe = $c.Source; pre = @('-3') } }
    $c = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($c -and ($c.Source -notmatch 'WindowsApps')) { $cands += @{ exe = $c.Source; pre = @() } }
    foreach ($p in $cands) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $v = & $p.exe @($p.pre + @('-c', 'import sys;print(sys.version_info[0]*100+sys.version_info[1])')) 2>$null
        $code = $LASTEXITCODE; $ErrorActionPreference = $prev
        if ($code -eq 0 -and ("$v".Trim() -match '^\d+$') -and ([int]"$v".Trim() -ge 309)) { return $p }
    }
    $dir = Join-Path $Tools 'python-3.12.10-embed'
    $exe = Join-Path $dir 'python.exe'
    if (-not (Test-Path $exe)) {
        Log 'Python 3.9 以上が見つからないため、持ち運び版の Python 3.12.10 を用意します'
        $zip = Join-Path $Tools 'python-3.12.10-embed-amd64.zip'
        Invoke-Download 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' $zip $null
        Expand-Archive -Path $zip -DestinationPath $dir -Force
    }
    return @{ exe = $exe; pre = @() }
}

function Invoke-Python($py, [string[]]$pyArgs) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $py.exe @($py.pre + $pyArgs) 2>&1 | ForEach-Object {
        $s = "$_"
        Write-Host $s
        Add-Content -Path $Log -Value $s -Encoding UTF8
    }
    $code = $LASTEXITCODE; $ErrorActionPreference = $prev
    return $code
}


function Start-Judge([string]$exe, [string]$model, [string]$tag) {
    $out = Join-Path $LogDir ("llama-server-judge-{0}-{1}.out.log" -f $tag, $Stamp)
    $err = Join-Path $LogDir ("llama-server-judge-{0}-{1}.err.log" -f $tag, $Stamp)
    # -ngl は指定しない：GPUに載りきらない大きいモデルは、llama.cpp が自動で一部をCPUに置く（--fit。b11284 の既定）
    $a = @('-m', ('"{0}"' -f $model), '-c', "$Ctx", '-np', "$Parallel",
           '--host', '127.0.0.1', '--port', "$Port", '--reasoning-budget', '0')
    Log ("サーバー起動: llama-server {0}" -f ($a -join ' '))
    $p = Start-Process -FilePath $exe -ArgumentList $a -WorkingDirectory (Split-Path $exe) `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(600)
    while ($true) {
        if ($p.HasExited) {
            Log '[エラー] サーバーが終了しました。ログの最後:'
            Get-Content $err -Tail 15 | ForEach-Object { Log $_ }
            return $null
        }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $Port) -TimeoutSec 5
            if ($r.StatusCode -eq 200) { break }
        } catch { }
        if ((Get-Date) -gt $deadline) { Log '[エラー] 10分以内に準備が終わりませんでした'; Stop-Process -Id $p.Id -Force; return $null }
        Start-Sleep -Seconds 3
    }
    $off = Select-String -Path $err -Pattern 'offloaded \d+/\d+ layers' | Select-Object -Last 1
    if ($off) { Log ("GPUに載せた層: {0}" -f $off.Matches[0].Value) }
    return $p
}

# スリープ防止（このスクリプトが動いている間だけ。PCの設定は変えない）
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)

$proc = $null
$failed = @()
try {
    Log ("===== 段階A：採点係の健康診断（{0}） =====" -f $Mode)
    $srv = Get-LlamaServer
    $py  = Get-Python
    Log ("サーバー: {0}" -f $srv)
    Log ("Python: {0} {1}" -f $py.exe, ($py.pre -join ' '))

    $pilotItems = Join-Path $Root 'data\judge\judge_pilot.jsonl'
    if (-not (Test-Path $pilotItems)) {
        Log '予備実験の判定セットを作ります'
        $code = Invoke-Python $py @((Join-Path $Root 'scripts\make_judge_set.py'), '--n-per-level', '12', '--out', $pilotItems)
        if ($code -ne 0) { throw ("make_judge_set.py がエラーで終了しました ({0})" -f $code) }
    }
    $items = Join-Path $Root ("data\judge\judge_{0}.jsonl" -f $SetName)
    if (-not (Test-Path $items)) {
        Log '本番の判定セットを作ります（予備実験の60問を除く240問）'
        $code = Invoke-Python $py @((Join-Path $Root 'scripts\make_judge_set.py'), '--n-per-level', '0',
                                     '--exclude-from', $pilotItems, '--out', $items)
        if ($code -ne 0) { throw ("make_judge_set.py がエラーで終了しました ({0})" -f $code) }
    }
    Log ("採点係: {0}" -f ($Judges -join ', '))
    Log ("判定のしかた: {0}／文脈の長さ: {1}" -f ($JudgeModes -join ', '), $Ctx)
    Log ("判定セット: {0}" -f $items)
    $outDir = Join-Path $Root ("data\judge\{0}" -f $OutName)
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null

    try {
        $null = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $Port) -TimeoutSec 2
        throw ("ポート {0} はすでに使われています。前回のサーバーが残っている可能性があります" -f $Port)
    } catch [System.Net.WebException] { }

    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    foreach ($j in $Judges) {
        if (-not $JudgeModels.Contains($j)) { Log ("[注意] 知らない採点係です（飛ばします）: {0}" -f $j); $failed += $j; continue }
        $model = Join-Path $ModelsRoot $JudgeModels[$j]
        if (-not (Test-Path $model)) { Log ("[注意] モデルが見つかりません（飛ばします）: {0}" -f $model); $failed += $j; continue }
        Log ("----- 採点係: {0} -----" -f $j)
        $t0 = Get-Date
        $proc = Start-Judge $srv $model $j
        if (-not $proc) { $failed += $j; continue }
        if ($smi) { Log ("GPU（読み込み後）: {0}" -f (& $smi.Source --query-gpu=memory.used,memory.total --format=csv,noheader)) }
        foreach ($m in $JudgeModes) {
            $out = Join-Path $outDir ("{0}__{1}.jsonl" -f $j, $m)
            $pyArgs = @((Join-Path $Root 'scripts\judge_eval.py'), '--items', $items, '--judge', $j, '--mode', $m,
                        '--out', $out, '--base-url', ("http://127.0.0.1:{0}/v1" -f $Port), '--concurrency', "$Parallel")
            if ($Limit -gt 0) { $pyArgs += @('--limit', "$Limit") }
            $code = Invoke-Python $py $pyArgs
            if ($code -ne 0) { Log ("[注意] judge_eval.py がエラーで終了しました ({0})" -f $code); $failed += ("{0}/{1}" -f $j, $m) }
        }
        Stop-Process -Id $proc.Id -Force
        $proc = $null
        Log ("サーバーを停止しました（{0} の所要時間 {1:N0} 分）" -f $j, ((Get-Date) - $t0).TotalMinutes)
        Start-Sleep -Seconds 3
    }
    $summary = Join-Path $Root ("data\judge\{0}_summary.md" -f $OutName)
    $anArgs = @((Join-Path $Root 'scripts\analyze_judge.py'), '--results', $outDir, '--out', $summary)
    if ($SetName -eq 'main') { $anArgs += @('--tune-results', (Join-Path $Root 'data\judge\pilot')) }
    $code = Invoke-Python $py $anArgs
    if ($code -ne 0) { throw ("analyze_judge.py がエラーで終了しました ({0})" -f $code) }
    if ($failed) { Log ("[注意] うまくいかなかったもの: {0}" -f ($failed -join ', ')) }
    Log ("===== 完了: まとめは {0} =====" -f $summary)
}
catch {
    Log ("[エラー] {0}" -f $_.Exception.Message)
    Log ("ログ: {0}" -f $Log)
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force
        Log 'サーバーを停止しました'
    }
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483648)
}
