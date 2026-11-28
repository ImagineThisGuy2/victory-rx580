# Builds a self-contained Old Wolf release folder (+ zip):
#   OldWolf.exe ...            launcher
#   victory\victory.exe        rx580-main-fps runtime (diag profile: live switches + overlay)
#   victory\D3D12\             Agility SDK (D3D12Core.dll)
#   rx580\amd_skip.txt         pipelines the AMD compiler crashes on
#   rx580\live.txt             live switch defaults (editable while the game runs)
#   fidelityfx\                FSR DLLs (without them some RX 580s show a black 3D screen)
# No game files, saves or caches are ever copied.
param(
    [string]$VictoryExe = "$env:LOCALAPPDATA\RpfViewer\devtools\ext\victory\target\main-fps\victory.exe",
    [string]$D3D12Dir   = "$env:LOCALAPPDATA\XCL\D3D12",
    [string]$SkipFile   = "$env:LOCALAPPDATA\RpfViewer\boot\victory_amd_skip.txt",
    [string]$LiveFile   = "$env:LOCALAPPDATA\RpfViewer\boot\live_mainfps.txt",
    [string]$FfxDir     = "$env:LOCALAPPDATA\RpfViewer\fidelityfx",
    [string]$Out        = "$PSScriptRoot\dist\OldWolf-rx580",
    [switch]$Zip
)
$ErrorActionPreference = 'Stop'

foreach ($p in @($VictoryExe, "$D3D12Dir\D3D12Core.dll", $SkipFile, $LiveFile, "$FfxDir\amd_fidelityfx_upscaler_dx12.dll")) {
    if (-not (Test-Path $p)) { throw "missing: $p" }
}

dotnet publish "$PSScriptRoot\ViRuntimeLauncher.csproj" -c Release -r win-x64 --self-contained false -o "$Out" | Out-Host
if ($LASTEXITCODE -ne 0) { throw "launcher build failed" }

New-Item -ItemType Directory -Force "$Out\victory\D3D12", "$Out\rx580", "$Out\fidelityfx" | Out-Null
Copy-Item $VictoryExe "$Out\victory\victory.exe" -Force
Copy-Item "$D3D12Dir\*" "$Out\victory\D3D12\" -Force
Copy-Item $SkipFile "$Out\rx580\amd_skip.txt" -Force
Copy-Item "$FfxDir\*.dll" "$Out\fidelityfx\" -Force

# live file: our tested values, English header instead of the local notes
$keys = Get-Content $LiveFile | Where-Object { $_ -match '^\s*[a-z0-9_]+\s*=' }
@(
    '# Old Wolf live switches (rx580-main-fps).'
    '# Edit and save while the game runs: changes apply within ~1 s.'
    '# Ctrl+Alt+1..9 in game toggles the switches shown in the overlay box, Ctrl+Alt+0 hides it.'
) + $keys | Set-Content "$Out\rx580\live.txt" -Encoding utf8

Copy-Item "$PSScriptRoot\README.md" "$Out\README-launcher.md" -Force

if ($Zip) {
    $zipPath = "$Out.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path "$Out\*" -DestinationPath $zipPath
    Write-Host "zip: $zipPath"
}
Write-Host "package: $Out"
