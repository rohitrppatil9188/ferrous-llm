<#
.SYNOPSIS
  Reproducible head-to-head benchmark script comparing ferrous-llm vs. llama.cpp
  using identical GGUF model files, prompt, context (1024), threads, and greedy sampling (temp=0).
  Emits standardized summary.md + summary.json + per-run logs matching benchmarks/reproduce.sh.

.EXAMPLE
  .\benchmarks\reproduce.ps1 -ModelsDir "F:\llm_models" -FerrousExe ".\target\release\ferrous-llm.exe" -LlamaDir "C:\tools\llama.cpp"
#>
param(
    [string]$ModelsDir  = ".\models",
    [string]$FerrousExe = ".\target\release\ferrous-llm.exe",
    [string]$LlamaDir   = "",
    [int]$Threads       = 6,
    [int]$Ctx           = 1024,
    [string]$OutDir     = ".\benchmarks\results"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Prompt = "Explain what a Mixture of Experts neural network is in 3 concise sentences."
$CodePrompt = "Write a clean Python function to check if a number is prime, with docstring and example usage."

$Lfm8b    = Join-Path $ModelsDir "LFM2.5-8B-A1B-Q6_K.gguf"
$Qwen3Q2  = Join-Path $ModelsDir "Qwen3-30B-A3B-Q2_K.gguf"
$Qwen3Q6  = Join-Path $ModelsDir "Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf"
$Qwen4P1  = Join-Path $ModelsDir "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"

$Timestamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$HostInfo  = [System.Runtime.InteropServices.RuntimeInformation]::OSDescription
$SummaryMd = Join-Path $OutDir "summary.md"
$SummaryJson = Join-Path $OutDir "summary.json"
$Results = @()

$MdLines = @(
    "# FerrousLLM Benchmark Summary",
    "",
    "- Timestamp: ``$Timestamp``",
    "- Host: ``$HostInfo``",
    "- Threads: ``$Threads`` | Context: ``$Ctx``",
    "",
    "| Model | Mode | Status | Log |",
    "|---|---|---|---|"
)

function Invoke-Bench {
    param(
        [string]$Label,
        [string]$Mode,
        [string]$LogName,
        [string]$Exe,
        [string[]]$ArgList
    )
    $LogPath = Join-Path $OutDir "$LogName.log"
    Write-Host ">>> [$Label] ($Mode)" -ForegroundColor Cyan
    & $Exe @ArgList *> $LogPath
    $Status = if ($LASTEXITCODE -eq 0) { "ok" } else { "failed" }
    $Display = $Status.ToUpper()
    $script:MdLines += "| $Label | $Mode | $Display | ``$LogName.log`` |"
    $script:Results += [ordered]@{
        model  = $Label
        mode   = $Mode
        status = $Status
        log    = "$LogName.log"
    }
}

Write-Host "=== 1. ferrous-llm Benchmarks ===" -ForegroundColor Cyan
if (Test-Path $Lfm8b) {
    Invoke-Bench "LFM2.5-8B-A1B-Q6_K" "bench" "lfm8b_ferrous" $FerrousExe @(
        "bench", "--model", $Lfm8b, "--prompt", $Prompt, "--max-tokens", "64", "--ctx", "$Ctx", "--ram-mb", "4000", "--runs", "3", "--chat", "--threads", "$Threads"
    )
}
if (Test-Path $Qwen3Q2) {
    Invoke-Bench "Qwen3-30B-A3B-Q2_K" "bench" "qwen3_q2_ferrous" $FerrousExe @(
        "bench", "--model", $Qwen3Q2, "--prompt", $Prompt, "--max-tokens", "64", "--ctx", "$Ctx", "--ram-mb", "0", "--runs", "2", "--chat", "--threads", "$Threads"
    )
}
if (Test-Path $Qwen3Q6) {
    Invoke-Bench "Qwen3-30B-A3B-Q6_K" "bench" "qwen3_q6_ferrous" $FerrousExe @(
        "bench", "--model", $Qwen3Q6, "--prompt", $Prompt, "--max-tokens", "32", "--ctx", "$Ctx", "--ram-mb", "7000", "--runs", "2", "--chat", "--threads", "$Threads"
    )
}
if (Test-Path $Qwen4P1) {
    Invoke-Bench "Qwen4-35B-A3B-UD-Q6_K" "mtp-k2" "qwen4_k2_ferrous" $FerrousExe @(
        "bench", "--model", $Qwen4P1, "--prompt", $Prompt, "--max-tokens", "64", "--ctx", "$Ctx", "--ram-mb", "7200", "--runs", "2", "--chat", "--no-think", "--spec", "mtp", "--spec-k", "2", "--threads", "$Threads"
    )
    Invoke-Bench "Qwen4-35B-A3B-UD-Q6_K" "code-mtp-k3" "qwen4_k3_ferrous" $FerrousExe @(
        "bench", "--model", $Qwen4P1, "--prompt", $CodePrompt, "--max-tokens", "80", "--ctx", "$Ctx", "--ram-mb", "0", "--runs", "2", "--chat", "--no-think", "--spec", "mtp", "--spec-k", "3", "--threads", "$Threads"
    )
}

if ($LlamaDir -and (Test-Path (Join-Path $LlamaDir "llama-bench.exe"))) {
    Write-Host "`n=== 2. llama.cpp Tuned CUDA + FlashAttention Benchmarks ===" -ForegroundColor Yellow
    $lb = Join-Path $LlamaDir "llama-bench.exe"
    if (Test-Path $Lfm8b) {
        Invoke-Bench "LFM2.5-8B-A1B-Q6_K" "llama-bench" "lfm8b_llama" $lb @(
            "-m", $Lfm8b, "-fitt", "256", "-fitc", "$Ctx", "-fa", "1", "-t", "$Threads", "-p", "38", "-n", "64", "-r", "3"
        )
    }
    if (Test-Path $Qwen3Q2) {
        Invoke-Bench "Qwen3-30B-A3B-Q2_K" "llama-bench" "qwen3_q2_llama" $lb @(
            "-m", $Qwen3Q2, "-fitt", "256", "-fitc", "$Ctx", "-fa", "1", "-t", "$Threads", "-p", "43", "-n", "64", "-r", "3"
        )
    }
    if (Test-Path $Qwen3Q6) {
        Invoke-Bench "Qwen3-30B-A3B-Q6_K" "llama-bench" "qwen3_q6_llama" $lb @(
            "-m", $Qwen3Q6, "-ngl", "99", "-ncmoe", "44,48", "-fa", "1", "-t", "$Threads", "-p", "39", "-n", "32", "-r", "2"
        )
    }
}

$MdLines | Set-Content -Path $SummaryMd -Encoding UTF8
$JsonObj = [ordered]@{
    timestamp = $Timestamp
    host      = $HostInfo
    threads   = $Threads
    ctx       = $Ctx
    results   = $Results
}
$JsonObj | ConvertTo-Json -Depth 5 | Set-Content -Path $SummaryJson -Encoding UTF8

Write-Host "Saved summary to $SummaryMd and $SummaryJson" -ForegroundColor Green
