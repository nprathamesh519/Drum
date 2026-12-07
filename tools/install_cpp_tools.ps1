# Run this script in an Administrator PowerShell window to install CMake
# and Visual Studio 2022 Build Tools (C++ workload), then build the
# standalone JUCE audio engine, OSC-MIDI bridge, and VST3 plugin.

$ErrorActionPreference = "Stop"

Write-Host "[1/3] Installing CMake..." -ForegroundColor Cyan
winget install --id Kitware.CMake --accept-package-agreements --accept-source-agreements

Write-Host "[2/3] Installing Visual Studio 2022 Build Tools (C++ Desktop)..." -ForegroundColor Cyan
winget install --id Microsoft.VisualStudio.2022.BuildTools --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

Write-Host "[3/3] Building C++ Audio Engine, Bridge, and VST3 Plugin..." -ForegroundColor Cyan
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    cmake -B build -G "Visual Studio 17 2022" -A x64
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure
} finally {
    Pop-Location
}
