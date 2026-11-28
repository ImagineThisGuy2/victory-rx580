# VIctory RX 580 (Old Wolf)

**Old GPUs still hunt.** A fork of [VIctory](https://github.com/Marvisak/VIctory)
that runs the Xbox Series build of Grand Theft Auto VI on GPUs **without mesh
shaders**. It is developed and tested on an AMD **RX 580 8 GB** (Polaris / GCN).

> **Status, 2026-11-28: experimental, not playable yet.** The game boots, loads
> the world and draws the full city on an RX 580, at about **2 fps** in busy
> streets. Crashes and visual bugs are still common. Bring your own legally
> obtained game files; nothing from the game is in this repository or its
> releases.

![Old Wolf launcher](docs/img/oldwolf.png)

## Quick start (release package)

1. Install the [.NET 8 Desktop Runtime](https://dotnet.microsoft.com/download/dotnet/8.0) (x64).
2. Download the release zip and unpack it anywhere.
3. Run `OldWolf.exe`, press **Change** and pick the folder that holds
   `game_scarlett_master.exe`.
4. First time only: press **Prepare**. It translates the game's shaders for
   your GPU. It takes a long time (tens of minutes) and is needed only once.
5. Press **Play**.

Do not run the launcher as administrator. It watches your RAM and closes the
game before the PC runs out of memory.

### Requirements

- Windows 10 or 11, x64, Direct3D 12 GPU (mesh shaders **not** needed)
- CPU with AVX2
- 8 GB VRAM and about 20-24 GB of free RAM (page file on) for the city
- Tested: RX 580 8 GB, 6-core Intel CPU. Other GPUs are untested here.

## Measured on RX 580 8 GB

Diagnostic build, Series S profile, 720p window, FSR ultra performance, no
frame generation.

| Scene | Draws per frame | Frame time | FPS |
|-------|----------------:|-----------:|----:|
| Looking at the ground, city | ~1,650 | ~250 ms | ~4 |
| Lucia / Jason street | ~6,000 | ~470-560 ms | ~2 |

The CPU side (preparing and submitting each frame) is now the main limit, not
the GPU.

## What this fork adds

- **Mesh shaders without mesh shader hardware.** Each mesh program runs as a
  compute shader that writes its vertices, indices and per-primitive data to a
  scratch buffer; a pass of ours clamps the title's indirect arguments on the
  GPU and turns them into `ExecuteIndirect` dispatches and draws. Based on the
  VIctory mesh fallback (issue #3, PR #961).
- **Fewer GPU commands.** On GCN about 93 % of the mesh fallback time was a
  fixed cost per indirect record, not shader work. `ei_merge` and `ei_flat`
  join records into one dispatch and one draw per pipeline run (city GPU time
  ~340 ms -> ~200 ms).
- **GCN fixes:** wave32 operations split into two halves on wave64 hardware,
  no `SV_Barycentrics` path, a skip list for pipelines the AMD compiler crashes
  on, compiler-crash tolerance.
- **Lighting stand-in** for the ray-traced GI the RX 580 cannot run.
- **Texture fixes:** re-bound textures are stamped as fresh, on-screen textures
  are not evicted near the VRAM limit (wrong-colour flicker).
- **CPU work:** sharded page guards, multi-flight submit, list and allocator
  pools.
- **In-game switch box** (top right): fps, frame time, draws, RAM/VRAM.
  `Ctrl+Alt+1..9` toggles switches, `Ctrl+Alt+0` hides the box. All switches
  live in `rx580\live.txt` and apply about one second after you save the file.
- **Old Wolf launcher** (`launcher/`): game folder picker, shader preparation,
  Play, RAM watchdog.

## Known issues

- Pink or purple vegetation in some scenes; Lucia scenes are sometimes
  desaturated.
- Occasional title crash (`0xC0000005`) while walking or loading.
- Entering a new area can stall for several seconds while it streams in.
- AMD keeps about 4 GB of compiled shaders per app. If that cache fills up,
  the next start recompiles for a long time (black screen).
- Ray tracing, RT shadows and RT GI are not drawn.

## Building from source

Rust (see `rust-toolchain.toml`), MSVC build tools, a Windows SDK and the
.NET 8 SDK.

```powershell
# runtime, the profile all numbers above come from
cargo build --profile diag -p victory --features diagnostics

# launcher + release folder (paths are parameters of package.ps1)
cd launcher
.\package.ps1 -VictoryExe ..\target\diag\victory.exe -Zip
```

`package.ps1` also needs the Agility SDK (`D3D12Core.dll`) and the FidelityFX
FSR DLLs; see its parameters.

## Branches

- `rx580-main-fps`: this branch, the one to use.
- `rx580-main`: older baseline.

## Credits

VIctory by Marvisak and its contributors. Ideas and code from community
forks: avatarmanz, Belobug, fxceless, RAZDA4A-XEN, VIctory-LITE, the write
watch PR #3615, and the RX 580 testers on the Old Wolf Discord. Developed with
help from Claude and Gemini.

The upstream README is in [docs/upstream-README.md](docs/upstream-README.md).

## License

GPL-3.0-or-later, like VIctory. See [LICENSE](LICENSE).
