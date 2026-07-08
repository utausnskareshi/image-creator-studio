# Image Creator Studio - リリース同梱物 準備スクリプト
#
# 役割:
#   クリーンWindowsでの初回起動時に backend-venv を自動構築するため、同梱する
#   uv.exe(固定版) と ics_backend wheel を生成/取得して所定の同梱先へ配置する。
#   出力先: apps/desktop/src-tauri/resources/backend-bootstrap/
#
# 実行タイミング:
#   apps/desktop/package.json の tauri:prebuild 経由で tauri.conf.json の
#   beforeBuildCommand から自動実行される(手動実行も可)。
#   ネットワーク接続が必要(uv本体の取得・wheelビルド時の依存解決)。

$ErrorActionPreference = "Stop"

# backend/src/ics_backend/bootstrap.py の UV_VERSION と一致させる
# (実行時に取得/使用する uv と同一版を同梱し、挙動差をなくす)。
$UvVersion = "0.11.16"

# スクリプト自身の位置を解決する($PSScriptRoot が未設定な呼び出し方にも対応)。
$ScriptDir = $PSScriptRoot
if (-not $ScriptDir) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
}
# scripts/ の親 = リポジトリルート
$RepoRoot = Split-Path -Parent $ScriptDir
$BackendDir = Join-Path $RepoRoot "backend"
$DistDir = Join-Path $BackendDir "dist"
$DestDir = Join-Path $RepoRoot "apps\desktop\src-tauri\resources\backend-bootstrap"

New-Item -ItemType Directory -Force -Path $DestDir | Out-Null

$UvExe = Join-Path $DestDir "uv.exe"

# --- 1) uv.exe(固定版)を用意する。既に同一版があれば再取得しない。 ---
$needUv = $true
if (Test-Path $UvExe) {
    try {
        $current = & $UvExe --version
        if ($current -match [regex]::Escape($UvVersion)) { $needUv = $false }
    } catch {
        $needUv = $true
    }
}
if ($needUv) {
    Write-Output "uv $UvVersion を取得しています…"
    $zipUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    $tmpZip = Join-Path $env:TEMP "ics_uv_$UvVersion.zip"
    $tmpDir = Join-Path $env:TEMP "ics_uv_$UvVersion"
    Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip -UseBasicParsing
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force
    Copy-Item -Path (Join-Path $tmpDir "uv.exe") -Destination $UvExe -Force
    Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
Write-Output "uv: $UvExe ($(& $UvExe --version))"

# --- 2) ics_backend wheel をビルドする(同梱 uv を使用し PATH 依存を避ける)。 ---
if (Test-Path $DistDir) {
    Get-ChildItem -Path $DistDir -Filter *.whl -ErrorAction SilentlyContinue | Remove-Item -Force
}
Write-Output "ics_backend wheel をビルドしています…"
& $UvExe build $BackendDir --wheel --out-dir $DistDir
if (-not $?) { throw "wheel のビルドに失敗しました" }

# 生成した wheel を同梱先へコピー(旧 wheel は掃除して単一に保つ)。
Get-ChildItem -Path $DestDir -Filter *.whl -ErrorAction SilentlyContinue | Remove-Item -Force
$wheel = Get-ChildItem -Path $DistDir -Filter *.whl | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($null -eq $wheel) { throw "ビルド済み wheel が見つかりません" }
Copy-Item -Path $wheel.FullName -Destination $DestDir -Force

Write-Output "同梱物を準備しました: $DestDir"
Get-ChildItem -Path $DestDir | Select-Object Name, Length | Format-Table -AutoSize
