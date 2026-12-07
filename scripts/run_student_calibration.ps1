# 生徒AIに問題を解かせて正解率を測る（llama.cpp のサーバーを自動で起動・停止する）
#   -Mode smoke : 動作確認（20問 × 2回）
#   -Mode full  : 本番（全問 × 8回）。途中で止めても、もう一度実行すれば続きから再開する
#   -Set pilot  : パイロット400問（難しさ調整。完了済み）
#   -Set main   : 本番セットの候補1,380問。full のときは、最後に学習用・評価用を選ぶ（select_sets.py）
param(
    [ValidateSet('smoke', 'full')] [string]$Mode = 'smoke',
    [ValidateSet('pilot', 'main')] [string]$Set = 'main',
    [string]$Model = (Join-Path $env:USERPROFILE '.lmstudio\models\research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q8_0.gguf'),
    [int]$Port = 8091,
    [int]$Parallel = 8,
    [int]$Ctx = 49152,          # 1枠あたり 49152/8 = 6144 トークン（問題文 約550 ＋ 出力の上限 4096 が収まる）
    [string]$Tag = '',
    [string]$Data = '',
    [int]$MaxTokens = 4096      # 正しい回答の最長は約2,000トークン（パイロット）。その2倍
)
if (-not $Tag)  { $Tag  = @{ pilot = 'student_v2'; main = 'student_main' }[$Set] }
if (-not $Data) { $Data = @{ pilot = 'data\pilot_v2.jsonl'; main = 'data\main_candidates.jsonl' }[$Set] }

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$Root   = Split-Path -Parent $PSScriptRoot
$Tools  = Join-Path $Root 'tools'
$LogDir = Join-Path $Root 'logs'
$Stamp  = Get-Date -Format 'yyyyMMdd-HHmmss'
$Log    = Join-Path $LogDir ("calibration-{0}-{1}-{2}.log" -f $Set, $Mode, $Stamp)
New-Item -ItemType Directory -Force -Path $LogDir, (Join-Path $Root 'data\calib') | Out-Null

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

# スリープ防止（このスクリプトが動いている間だけ。PCの設定は変えない）
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

$proc = $null
try {
    Log ("===== 生徒AIの測定（{0} / {1}） =====" -f $Set, $Mode)
    if (-not (Test-Path $Model)) { throw ("モデルが見つかりません: {0}" -f $Model) }
    Log ("生徒AI: {0}" -f $Model)

    $srv = Get-LlamaServer
    $py  = Get-Python
    Log ("サーバー: {0}" -f $srv)
    Log ("Python: {0} {1}" -f $py.exe, ($py.pre -join ' '))

    $data = Join-Path $Root $Data
    if (-not (Test-Path $data)) {
        if ($Set -ne 'main') { throw ("問題ファイルが見つかりません: {0}" -f $data) }
        Log '候補問題を作ります（30秒ほど）'
        $code = Invoke-Python $py @((Join-Path $Root 'scripts\make_candidates.py'), '--out', $data)
        if ($code -ne 0) { throw ("make_candidates.py がエラーで終了しました ({0})" -f $code) }
    }
    Log ("問題: {0}" -f $data)

    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $g = "$(& $smi.Source --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader)"
            Log ("GPU: {0}" -f $g)
            $used = [int](($g -split ',')[2] -replace '[^\d]', '')
            if ($used -gt 4000) { Log '[注意] すでにGPUメモリが多く使われています。LM Studio などでモデルを読み込んでいる場合は、取り出してから実行してください' }
        } catch { Log 'GPUの情報を取得できませんでした（続行します）' }
    }

    try {
        $null = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $Port) -TimeoutSec 2
        throw ("ポート {0} はすでに使われています。前回のサーバーが残っている可能性があります" -f $Port)
    } catch [System.Net.WebException] { }

    $srvOut = Join-Path $LogDir ("llama-server-{0}.out.log" -f $Stamp)
    $srvErr = Join-Path $LogDir ("llama-server-{0}.err.log" -f $Stamp)
    $srvArgs = @('-m', ('"{0}"' -f $Model), '-ngl', '99', '-c', "$Ctx", '-np', "$Parallel",
                 '--host', '127.0.0.1', '--port', "$Port", '--reasoning-budget', '0')
    Log ("サーバー起動: llama-server {0}" -f ($srvArgs -join ' '))
    $proc = Start-Process -FilePath $srv -ArgumentList $srvArgs -WorkingDirectory (Split-Path $srv) `
        -RedirectStandardOutput $srvOut -RedirectStandardError $srvErr -PassThru -WindowStyle Hidden

    Log 'モデルの読み込みを待っています…'
    $deadline = (Get-Date).AddSeconds(300)
    while ($true) {
        if ($proc.HasExited) {
            Log '[エラー] サーバーが終了しました。ログの最後:'
            Get-Content $srvErr -Tail 25 | ForEach-Object { Log $_ }
            throw 'サーバーの起動に失敗しました'
        }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $Port) -TimeoutSec 5
            if ($r.StatusCode -eq 200) { break }
        } catch { }
        if ((Get-Date) -gt $deadline) { throw 'サーバーの準備が5分以内に終わりませんでした' }
        Start-Sleep -Seconds 3
    }
    Log 'サーバーの準備ができました'
    if ($smi) { Log ("GPU（読み込み後）: {0}" -f (& $smi.Source --query-gpu=memory.used,memory.total --format=csv,noheader)) }

    $calib = Join-Path $Root 'scripts\calibrate_student.py'
    $anal  = Join-Path $Root 'scripts\analyze_calibration.py'
    if ($Mode -eq 'smoke') {
        $out = Join-Path $Root ("data\calib\{0}-smoke.jsonl" -f $Tag)
        $extra = @('--limit', '20', '--samples', '2')
    } else {
        $out = Join-Path $Root ("data\calib\{0}.jsonl" -f $Tag)
        $extra = @('--samples', '8')
    }
    $code = Invoke-Python $py (@($calib, '--data', $data, '--out', $out, '--base-url', ("http://127.0.0.1:{0}/v1" -f $Port),
                                 '--concurrency', "$Parallel", '--max-tokens', "$MaxTokens") + $extra)
    if ($code -ne 0) { throw ("calibrate_student.py がエラーで終了しました ({0})" -f $code) }
    $code = Invoke-Python $py @($anal, '--data', $data, '--results', $out)
    if ($code -ne 0) { throw ("analyze_calibration.py がエラーで終了しました ({0})" -f $code) }
    if ($Set -eq 'main' -and $Mode -eq 'full') {
        Log '学習用・評価用のセットを選びます'
        $code = Invoke-Python $py @((Join-Path $Root 'scripts\select_sets.py'), '--candidates', $data, '--results', $out,
                                     '--out-prefix', (Join-Path $Root 'data\main'))
        if ($code -ne 0) { throw ("select_sets.py がエラーで終了しました ({0})" -f $code) }
        Log ("選んだセット: data\main_train.jsonl / data\main_eval.jsonl / data\main_reserve.jsonl（まとめは data\main_sets_summary.md）")
    }
    Log ("===== 完了: 結果は {0} とその _summary.md =====" -f $out)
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
