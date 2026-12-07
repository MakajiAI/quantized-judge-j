# 段階B：重みを変えない自己改善ループを回す（llama.cpp のサーバーを自動で起動・停止する）
#   -Mode smoke : 動作確認（学習用・評価用 各16問、お手本ありのラウンド2回。20〜30分）
#   -Mode full  : 本番（-Config の設定どおり。B0 は約8,100回答・5〜6時間、B1 は約38,700回答・約26時間）
#   途中で止めても（ウィンドウを閉じても）、もう一度実行すれば続きから再開する。何晩かに分けて回してよい
#
# サーバーの設定
#   - 8枠（-np 8）× 1枠 16,384 トークン（-c 131072）。お手本8個（約9,000）＋ 解く問題（約500）＋ 出力の上限 4,096 が収まる
#   - 会話の記憶（KVキャッシュ）は q8_0（-Kv auto のとき。GPUメモリに余裕を残すため）。起動できなければ f16 で再挑戦する
#     段階Bの中では同じ設定にそろえる（使った設定は data\loop\<名前>\meta.json と結果のまとめに記録する）
#   - -cram 0：RAM への退避は使わない。お手本の部分は、枠ごとに「最後の問題の直前」で状態を保存して使い回す
#
# 止まったときの備え（2026-10-22 追加）
#   - 始める前に GPU メモリがすでに -MaxGpuUsedMiB（4,000 MiB）より多く使われていたら、始めない（ほかのアプリを閉じてもらう）
#   - サーバーが止まったら、run_loop.py はすぐに終わる。このスクリプトがサーバーを起動し直し、続きから再開する（-MaxRestarts 回まで）
#
# 本物の採点係（設定の judge.kind が llm。2026-11-18、B2③）
#   - run_loop.py は、本物の採点係の判定が要る所を飛ばして解けるだけ解き、終了コード 5 で終わる（data\loop\<名前>\need_judge.json）
#   - このスクリプトが生徒AIのサーバーを止め、採点係ごとにサーバーを立てて（段階Aと同じ設定：-c 49152 -np 8、KVキャッシュは既定）
#     run_loop.py --judge-only で判定させ、止めてから生徒AIのサーバーを起動し直して続きを解かせる。ラウンドごとにこれをくり返す
param(
    [ValidateSet('smoke', 'full')] [string]$Mode = 'smoke',
    [string]$Config = 'configs\b0.json',
    [string]$Model = (Join-Path $env:USERPROFILE '.lmstudio\models\research\Qwen3.5-4B-selfquant\Qwen3.5-4B-Q8_0.gguf'),
    [int]$Port = 8091,
    [int]$Parallel = 8,
    [int]$Ctx = 131072,
    [ValidateSet('auto', 'q8_0', 'f16')] [string]$Kv = 'auto',
    [int]$MaxTokens = 4096,
    [int]$MaxRestarts = 3,
    [int]$MaxGpuUsedMiB = 4000,
    [int]$JudgePort = 8092,
    [int]$JudgeCtx = 49152,
    [int]$JudgeParallel = 8,
    [int]$MaxCycles = 40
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
$CfgPath = Join-Path $Root $Config
$CfgName = 'loop'
try { $CfgName = (Get-Content -Raw -Encoding UTF8 -Path $CfgPath | ConvertFrom-Json).name } catch { }
$Log    = Join-Path $LogDir ("loop-{0}-{1}-{2}.log" -f $CfgName, $Mode, $Stamp)
New-Item -ItemType Directory -Force -Path $LogDir, (Join-Path $Root 'data\loop') | Out-Null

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

function Get-GpuMemory {
    # 戻り値: @(使用中MiB, 全体MiB)。取れなければ $null
    if (-not $script:smi) { return $null }
    try {
        $s = "$(& $script:smi.Source --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)"
        $parts = $s.Split(',') | ForEach-Object { [int]($_.Trim()) }
        return @($parts[0], $parts[1])
    } catch { return $null }
}

# ---- 3. 生徒AIのサーバーを起動。失敗したら $null ----
function Start-Student([string]$kvType, [int]$try = 0) {
    $suffix = if ($try -gt 0) { "-re$try" } else { '' }
    if ($script:cycleNo -gt 0) { $suffix += ("-c{0}" -f $script:cycleNo) }
    $script:srvErr = Join-Path $LogDir ("llama-server-loop-{0}-{1}{2}.err.log" -f $kvType, $Stamp, $suffix)
    $srvOut = Join-Path $LogDir ("llama-server-loop-{0}-{1}{2}.out.log" -f $kvType, $Stamp, $suffix)
    $a = @('-m', ('"{0}"' -f $Model), '-ngl', '99', '-c', "$Ctx", '-np', "$Parallel",
           '--host', '127.0.0.1', '--port', "$Port", '--reasoning-budget', '0', '-cram', '0')
    if ($kvType -eq 'q8_0') { $a += @('-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0') }
    $script:srvArgsText = ($a -join ' ')
    Log ("サーバー起動: llama-server {0}" -f $script:srvArgsText)
    $p = Start-Process -FilePath $script:srv -ArgumentList $a -WorkingDirectory (Split-Path $script:srv) `
        -RedirectStandardOutput $srvOut -RedirectStandardError $script:srvErr -PassThru -WindowStyle Hidden
    Log 'モデルの読み込みを待っています…'
    $deadline = (Get-Date).AddSeconds(300)
    while ($true) {
        if ($p.HasExited) {
            Log ('[注意] サーバーが終了しました（KVキャッシュ {0}）。ログの最後:' -f $kvType)
            Get-Content $script:srvErr -Tail 15 | ForEach-Object { Log ("    " + $_) }
            return $null
        }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $Port) -TimeoutSec 5
            if ($r.StatusCode -eq 200) { return $p }
        } catch { }
        if ((Get-Date) -gt $deadline) {
            Stop-Process -Id $p.Id -Force
            Log '[注意] サーバーの準備が5分以内に終わりませんでした'
            return $null
        }
        Start-Sleep -Seconds 3
    }
}

# ---- 4. 本物の採点係のサーバーを起動（段階Aと同じ設定）。失敗したら $null ----
$ModelsRoot = Join-Path $env:USERPROFILE '.lmstudio\models'
function Start-Judge([string]$model, [string]$tag) {
    $out = Join-Path $LogDir ("llama-server-judge-{0}-{1}.out.log" -f $tag, $Stamp)
    $script:judgeErr = Join-Path $LogDir ("llama-server-judge-{0}-{1}.err.log" -f $tag, $Stamp)
    # -ngl は指定しない（段階Aと同じ。b11284 の既定で、載りきらなければ一部をCPUに置く）
    $a = @('-m', ('"{0}"' -f $model), '-c', "$JudgeCtx", '-np', "$JudgeParallel",
           '--host', '127.0.0.1', '--port', "$JudgePort", '--reasoning-budget', '0')
    Log ("採点係のサーバー起動: llama-server {0}" -f ($a -join ' '))
    $p = Start-Process -FilePath $script:srv -ArgumentList $a -WorkingDirectory (Split-Path $script:srv) `
        -RedirectStandardOutput $out -RedirectStandardError $script:judgeErr -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(600)
    while ($true) {
        if ($p.HasExited) {
            Log '[注意] 採点係のサーバーが終了しました。ログの最後:'
            Get-Content $script:judgeErr -Tail 15 | ForEach-Object { Log ("    " + $_) }
            return $null
        }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $JudgePort) -TimeoutSec 5
            if ($r.StatusCode -eq 200) { break }
        } catch { }
        if ((Get-Date) -gt $deadline) { Log '[注意] 採点係のサーバーの準備が10分以内に終わりませんでした'; Stop-Process -Id $p.Id -Force; return $null }
        Start-Sleep -Seconds 3
    }
    $off = Select-String -Path $script:judgeErr -Pattern 'offloaded \d+/\d+ layers' | Select-Object -Last 1
    if ($off) { Log ("GPUに載せた層: {0}" -f $off.Matches[0].Value) }
    return $p
}

# 採点係 1つぶんの判定（サーバーが止まったら -MaxRestarts 回まで起動し直す）
function Invoke-JudgePass($py, [string]$runLoop, $j, [string[]]$limitArgs) {
    $model = Join-Path $ModelsRoot $j.model
    if (-not (Test-Path $model)) { throw ("採点係のモデルが見つかりません: {0}" -f $model) }
    $jtry = 0
    while ($true) {
        $script:jproc = Start-Judge $model ("{0}-c{1}-t{2}" -f $j.name, $script:cycleNo, $jtry)
        if (-not $script:jproc) { throw ("採点係 {0} のサーバーを起動できませんでした" -f $j.name) }
        $g = Get-GpuMemory
        if ($g) { Log ("GPU（採点係 {0} の読み込み後）: {1} MiB / {2} MiB" -f $j.name, $g[0], $g[1]) }
        $t0 = Get-Date
        $code = Invoke-Python $py (@($runLoop, '--config', $CfgPath, '--judge-only', $j.name,
                                     '--judge-base-url', ("http://127.0.0.1:{0}/v1" -f $JudgePort)) + $limitArgs)
        if (-not $script:jproc.HasExited) { Stop-Process -Id $script:jproc.Id -Force }
        $script:jproc = $null
        Start-Sleep -Seconds 5
        Log ("採点係 {0} のサーバーを止めました（{1:N1} 分）" -f $j.name, ((Get-Date) - $t0).TotalMinutes)
        if ($code -eq 0) { return }
        if ((@(3, 4) -contains $code) -and $jtry -lt $MaxRestarts) {
            $jtry += 1
            Log ("採点係の判定が終了コード {0} で止まりました。15秒待ってから起動し直します（{1}/{2}回目）" -f $code, $jtry, $MaxRestarts)
            Start-Sleep -Seconds 15
            continue
        }
        throw ("採点係 {0} の判定がエラーで終了しました ({1})" -f $j.name, $code)
    }
}

# スリープ防止（このスクリプトが動いている間だけ。PCの設定は変えない）
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

$proc = $null
$script:jproc = $null
$script:cycleNo = 0
try {
    Log ("===== 段階B 自己改善ループ（{0} / {1}） =====" -f $CfgName, $Mode)
    if (-not (Test-Path $CfgPath)) { throw ("設定ファイルが見つかりません: {0}" -f $CfgPath) }
    if (-not (Test-Path $Model)) { throw ("モデルが見つかりません: {0}" -f $Model) }
    foreach ($f in @('data\main_train.jsonl', 'data\main_eval.jsonl')) {
        if (-not (Test-Path (Join-Path $Root $f))) { throw ("問題ファイルが見つかりません: {0}" -f $f) }
    }
    Log ("設定: {0}" -f $CfgPath)
    Log ("生徒AI: {0}" -f $Model)

    $script:srv = Get-LlamaServer
    $py = Get-Python
    Log ("サーバー: {0}" -f $script:srv)
    Log ("Python: {0} {1}" -f $py.exe, ($py.pre -join ' '))

    # 前回ウィンドウを閉じたときにサーバーが残っていれば止める（このフォルダの llama-server だけ）
    $leftover = @(Get-Process -Name llama-server -ErrorAction SilentlyContinue |
                  Where-Object { $_.Path -and $_.Path.StartsWith($Tools, [StringComparison]::OrdinalIgnoreCase) })
    if ($leftover.Count -gt 0) {
        $leftover | Stop-Process -Force
        Log ('前回のサーバーが残っていたので止めました（{0}個）' -f $leftover.Count)
        Start-Sleep -Seconds 5
    }

    $script:smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($script:smi) {
        try { Log ("GPU: {0}" -f "$(& $script:smi.Source --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader)") } catch { }
        $g = Get-GpuMemory
        if ($g -and $g[0] -gt $MaxGpuUsedMiB) {
            $msg = ("始める前から GPU メモリが {0} MiB 使われています（目安は {1} MiB 以下。動作確認のときは 2,105 MiB）。" -f $g[0], $MaxGpuUsedMiB)
            $msg += '生徒AIの分（約8GB）が入りきらず、途中で遅くなって止まるおそれがあります。LM Studio・ゲーム・動画など GPU を使うアプリを閉じてから、もう一度実行してください'
            throw $msg
        }
    }

    foreach ($pt in @($Port, $JudgePort)) {
        try {
            $null = Invoke-WebRequest -UseBasicParsing -Uri ("http://127.0.0.1:{0}/health" -f $pt) -TimeoutSec 2
            throw ("ポート {0} はすでに使われています。前回のサーバーが残っている可能性があります" -f $pt)
        } catch [System.Net.WebException] { }
    }

    $runLoop = Join-Path $Root 'scripts\run_loop.py'
    $anal    = Join-Path $Root 'scripts\analyze_loop.py'
    $outName = $CfgName
    $limitArgs = @()
    if ($Mode -eq 'smoke') {
        $limitArgs = @('--limit', '16', '--rounds', '2')
        $outName = $CfgName + '-smoke'
    }
    $outDir = Join-Path $Root ("data\loop\{0}" -f $outName)
    Log '今あるファイルの状態と、残りの回答数:'
    $null = Invoke-Python $py (@($runLoop, '--config', $CfgPath, '--check') + $limitArgs)

    $kvType = if ($Kv -eq 'auto') { 'q8_0' } else { $Kv }
    $try = 0
    $cycles = 0
    while ($true) {
        $proc = Start-Student $kvType $try
        if (-not $proc -and $try -eq 0 -and $Kv -eq 'auto' -and $kvType -eq 'q8_0') {
            Log 'KVキャッシュ q8_0 で起動できなかったため、f16 で再挑戦します'
            $kvType = 'f16'
            Start-Sleep -Seconds 3
            $proc = Start-Student $kvType $try
        }
        if (-not $proc) { throw 'サーバーの起動に失敗しました' }
        Log ("サーバーの準備ができました（KVキャッシュ {0}）" -f $kvType)
        $g = Get-GpuMemory
        if ($g) {
            Log ("GPU（読み込み後）: {0} MiB / {1} MiB" -f $g[0], $g[1])
            if ($g[0] -gt $g[1] - 1000) { Log '[注意] GPUメモリの余裕が 1,000 MiB を切っています。走らせているうちに足りなくなるおそれがあります' }
        }

        # 記録用のメモ（引用符を含めない。Windows PowerShell 5.1 は引数の中の引用符をうまく渡せない）
        $note   = ("llama-server b11284 | {0} | -c {1} -np {2} -ngl 99 -cram 0 | KVキャッシュ {3}" -f (Split-Path -Leaf $Model), $Ctx, $Parallel, $kvType)
        $pyArgs = @($runLoop, '--config', $CfgPath, '--base-url', ("http://127.0.0.1:{0}/v1" -f $Port),
                    '--slots', "$Parallel", '--max-tokens', "$MaxTokens", '--server-note', $note) + $limitArgs
        $code = Invoke-Python $py $pyArgs
        if ($code -eq 0) { break }

        if ($code -eq 5) {
            # 本物の採点係の出番：生徒AIのサーバーを止めて、採点係ごとに判定させる
            if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
            $proc = $null
            Start-Sleep -Seconds 5
            $cycles += 1
            if ($cycles -gt $MaxCycles) { throw ("サーバーの入れ替えが {0} 回を超えました。同じ所で止まっている可能性があります" -f $MaxCycles) }
            $needPath = Join-Path $outDir 'need_judge.json'
            $script:cycleNo = $cycles
            $need = Get-Content -Raw -Encoding UTF8 -Path $needPath | ConvertFrom-Json
            Log ("生徒AIのサーバーを止めました。本物の採点係に入れ替えます（{0}回目）：{1}" -f $cycles, (($need | ForEach-Object { $_.name }) -join '、'))
            foreach ($j in $need) { Invoke-JudgePass $py $runLoop $j $limitArgs }
            Log '生徒AIのサーバーに戻します'
            continue
        }

        $state = if ($proc.HasExited) { '止まっている' } else { '動いているが応答しない' }
        Log ("run_loop.py が終了コード {0} で止まりました（サーバーは{1}）。サーバーのログの最後:" -f $code, $state)
        Get-Content $script:srvErr -Tail 6 | ForEach-Object { Log ("    " + $_) }
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
        $proc = $null
        if ((@(2, 3, 4) -contains $code) -and $try -lt $MaxRestarts) {
            $try += 1
            Log ("15秒待ってから、サーバーを起動し直して続きから再開します（{0}/{1}回目）" -f $try, $MaxRestarts)
            Start-Sleep -Seconds 15
            $g = Get-GpuMemory
            if ($g) { Log ("GPU（起動し直す前）: {0} MiB / {1} MiB" -f $g[0], $g[1]) }
            continue
        }
        throw ("run_loop.py がエラーで終了しました ({0})" -f $code)
    }
    if ($g) {
        $g2 = Get-GpuMemory
        if ($g2) { Log ("GPU（終了時）: {0} MiB / {1} MiB" -f $g2[0], $g2[1]) }
    }
    $code = Invoke-Python $py @($anal, '--config', $CfgPath, '--dir', $outDir)
    if ($code -ne 0) { throw ("analyze_loop.py がエラーで終了しました ({0})" -f $code) }
    Log ("===== 完了: 結果のまとめは data\loop\{0}\summary.md =====" -f $outName)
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
    if ($script:jproc -and -not $script:jproc.HasExited) {
        Stop-Process -Id $script:jproc.Id -Force
        Log '採点係のサーバーを停止しました'
    }
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483648)
}
