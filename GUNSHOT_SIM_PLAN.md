# Gunshot simulator: implementation plan

## Goal

A **standalone C++ tool** that generates gunshot audio assets from the physical settings of a gun: cartridge, powder charge, bullet and barrel. The first gun is a .308 bolt-action sniper rifle.

Assisi, a separate C++ game engine, will load the exported files and use them in its ray traced audio. The two projects share **only a file format**: the tool doesn't link to Assisi, and Assisi contains no simulation code.

The exported layers must be **dry and separate**, with no reflections, because Assisi adds the environment. The tool also needs a simple test environment for previewing, because a dry gunshot can't be judged by ear alone (see "Listening").

### Not in scope

- Any change to Assisi. Its side of the format is described under "What Assisi does with the assets", for later work in that repo.
- Ray tracing or game reverb. The test environment is for previewing and is never baked into exported assets.
- Real-time simulation. Generating a gun can take seconds or minutes.
- Mechanical sounds (bolt, trigger, casing). They can be added later as another layer.

## Project setup

- A new repository with three parts: `core` (simulator library, standard library only), `cli` (command-line tool) and later `gui`.
- C++20, CMake, building on Windows and Linux (Fedora).
- Keep `core` free of file, audio device and UI code so it stays easy to test.
- Before writing code, propose the folder layout, test framework and any third-party libraries, and wait for approval.

## Pipeline

```
GunConfig
   |
   1. Interior ballistics    burn -> pressure, muzzle velocity, gas state at bullet exit
   |
   2. Barrel + blast flow    1D gas dynamics from the breech out to 3 m
   |
   +--> 3. blast layer       pressure at a probe, scaled to 1 m
   +--> 4. jet layer         turbulence noise driven by the simulated outflow
   |
   5. crack layer            from bullet speed and miss distance
   |
   6. test environment       ground, trees, hills, microphone (preview only)
```

Exported: 3, 4, 5 and a metadata file. Never exported as game assets: 6.

## API sketch

Internal to the tool. Names are suggestions.

```cpp
struct GunConfig {
    double bore_diameter_m;
    double barrel_travel_m;      // distance the bullet travels
    double chamber_volume_m3;
    double charge_kg;
    double bullet_mass_kg;
    double bullet_length_m;
    double burn_coefficient;     // tuned, see stage 1
    double jet_gain;             // tuned by ear
    uint32_t seed;
};

struct Layer {
    std::vector<float> samples;  // mono, normalized to a peak of 1
    double sample_rate;
    double peak_pascals;         // multiply samples by this for pressure at 1 m
    double onset_seconds;        // time from file start to first arrival
};

struct Shot {
    Layer blast;
    Layer jet;
    double muzzle_velocity;
    double peak_chamber_pressure;
    double muzzle_pressure;
};

struct CrackEvent {              // for one listener position
    bool audible;
    double emission_x;           // distance along the trajectory
    double arrival_seconds;
    double peak_pascals;
    double duration_seconds;
};
```

Use double precision in the solver and float for output. The same config and seed must give identical output in the same build.

## Stage 1: interior ballistics

Treat the space behind the bullet as one volume of gas (a lumped model) and step through time with `dt = 1e-7 s`.

State: burned fraction `z`, bullet position `x`, bullet speed `v`.

```
V  = V0 + A*x - C*(1 - z)/rho_solid - C*z*b
E  = C*z*f/(g - 1) - (1 + loss) * 0.5 * (1.05*m + C/3) * v^2
P  = (g - 1) * E / V
dz = B * (P / 1e8)^n * sqrt(max(0.05, 1 - 0.6*z)) * dt
dv = A * P_base / (1.05*m) * dt
```

`P_base = P / (1 + C/(3*m))`. The bullet starts to move once P exceeds the engraving pressure, which keeps resisting for the first 10 mm. Start at `z = 0.01`.

| Parameter | .308 starting value |
|---|---|
| Bore area `A` | pi/4 * (7.82 mm)^2 * 0.98 |
| Chamber volume `V0` | 3.5 cm^3 |
| Charge `C` | 2.85 g |
| Bullet mass `m` | 10.9 g (168 grain) |
| Barrel travel | 0.559 m |
| Powder energy `f` | 1.0e6 J/kg |
| Ratio of specific heats `g` | 1.24 |
| Covolume `b` | 1.0e-3 m^3/kg |
| Solid density `rho_solid` | 1600 kg/m^3 |
| Flame temperature | 2900 K |
| Loss factor `loss` | 0.25 |
| Pressure exponent `n` | 0.85 |
| Engraving pressure | 25 MPa |
| Burn coefficient `B` | 620 |

`B` is tuned to give plausible pressure and speed. It is not a measured powder property.

A prototype with `B = 600` gave a 377 MPa peak, 789 m/s, 60 MPa at the muzzle, 1645 K gas and 97% burned in 1.29 ms. `B = 800` gave 575 MPa, which is too high.

**Done when:** the default rifle lands at 350 to 430 MPa peak and 770 to 830 m/s, and a shorter barrel gives lower speed and higher muzzle pressure.

## Stage 2: barrel and blast flow

Solve the 1D compressible Euler equations through one duct with varying cross-section. The barrel is a constant-area tube, then the duct opens as a sphere. This gives the barrel venting, the shock front, the negative phase and the decay from one solver.

- **Area:** `A` inside the barrel, `4*pi*(r0 + r)^2` outside, with `r0 = sqrt(A/(4*pi))` so it is continuous at the muzzle. Use exact cell volumes outside.
- **Geometry term:** add `p * (A_right - A_left)` to the momentum equation.
- **Scheme:** finite volume, HLLC fluxes, minmod-limited reconstruction, CFL 0.45. Clamp to positive pressure and density.
- **Two gases:** powder gas is 1.24, air is 1.4. Transport `1/(g - 1)` with the flow **as a non-conserved quantity**, or false pressure waves appear where the gases meet.
- **Start:** at bullet exit, fill the barrel with the stage 1 gas state, with gas speed rising linearly from 0 at the breech to `v` at the muzzle. Outside is still air.
- **Boundaries:** reflecting breech, open outer edge.
- **Probe:** record pressure at 1 m and 3 m for 22 ms. Low-pass before resampling to the output rate.

Prototype results with `B = 620`:

| Cell size | Peak at 1 m | Peak at 3 m | Positive phase at 3 m |
|---|---|---|---|
| 2 mm | 168.4 dB | 157.2 dB | 0.48 ms |
| 1 mm | 169.1 dB | 157.9 dB | 0.48 ms |

The spectrum at 3 m peaked near 530 Hz. The prototype took about 1.4 s at 2 mm on one core. `gunshot_prototype.cpp` has this working. Use it as a reference for behavior, not style.

**Known limit:** the duct model is the same in all directions, but real muzzle blast is louder in front than behind. Export the blast without direction applied. Assisi can apply a gain and low-pass by angle, and the preview should do the same with tunable values.

**Done when:**
- The solver passes the Sod shock tube test against the exact solution.
- A uniform still gas stays still in the expanding duct.
- Halving the cell size changes the 3 m peak by less than 1.5 dB.
- The blast shows a sharp rise, a fast decay and a negative phase, with no manually drawn envelope.

## Stage 3: blast layer

Take the 1 m probe and trim the travel time, leaving 1 ms before the onset. Fade the end smoothly to zero. Store peak pressure separately so no level information is lost.

At longer distances, Assisi handles spreading, air absorption and delay. Do not bake any of them in.

## Stage 4: jet layer

A 1D solver can't produce turbulence, so this layer is modeled.

- Record mass flow and gas speed at the muzzle from stage 2.
- Generate seeded noise with loudness following the outflow, delayed slightly behind the shock.
- Set its center frequency to about `0.2 * U / D`, where `U` is jet speed and `D` is jet width. The jet is much wider than the bore, so start `D` at 8 cm and make it tunable.
- Let the frequency fall as the jet slows and widens.

**Risk:** too much steady high-frequency noise sounds like a hi-hat. An earlier attempt that layered filtered noise under a drawn envelope failed this way. Start with the jet 20 dB below the blast and raise it only by ear.

## Stage 5: crack layer

A supersonic bullet drags a shock cone, heard as an N-shaped pulse. For bullet speed `v`, sound speed `c`, Mach number `M = v/c`, bullet diameter `d` and length `l`, and a listener `x` m downrange and `y` m off the path:

```
arrival  = x/v + (y/c) * sqrt(1 - 1/M^2)
emission = x - y * tan(asin(1/M))
peak     = 0.53 * P0 * (M^2 - 1)^(1/8) * d / (y^(3/4) * l^(1/4))
duration = 1.82 * M * d / (c * (M^2 - 1)^(3/8)) * (y/l)^(1/4)
```

There is a crack only if the emission point lies between the muzzle and the impact, and the bullet is still supersonic there. Slow the bullet with distance using `v = v0 * exp(-x/k)`, with `k` near 1000 m. Clamp `y` to at least 0.5 m.

Oversample when generating the pulse, since its edges are nearly instant.

**Done when** these match, at a constant 800 m/s, `c = 343`, `d = 7.82 mm`, `l = 31 mm`:

| Case | Expected |
|---|---|
| Crack arrival, x = 200, y = 10 | 0.2763 s |
| Muzzle blast arrival, same point | 0.5838 s |
| Peak at y = 10 | 214 Pa |
| Duration at y = 10 | 235 microseconds |
| Listener behind the shooter | No crack |

## Stage 6: test environment

Preview only. Each part can be switched off.

- **Ground:** mirror-image reflection with a soft-ground low-pass. With both at 1.6 m height and 50 m apart, the bounce arrives 0.30 ms late.
- **Forest:** several thousand tree trunks at seeded random positions, each a weak delayed copy. Gain follows `1/(d1*d2)`. Trunks scatter high frequencies better than low.
- **Hills:** a few distant clusters of diffuse, low-passed echoes from 300 to 1500 m away, for the long rumble.
- **Air absorption:** ISO 9613-1, by path length.
- **Microphone:** level control into soft clipping, then a fast limiter. Real gun recordings are usually overloaded and compressed, which raises the tail relative to the shot.

Presets: `dry`, `open_field`, `forest`, `valley`. Listener positions: at the shooter, 50 m to the side, 300 m downrange, 1 km away.

## Exported assets

One folder per gun:

```
rifle_308/
  gun.json
  blast_00.wav ... blast_07.wav
  jet_00.wav   ... jet_07.wav
  crack_1m.wav  crack_3m.wav  crack_10m.wav  crack_30m.wav  crack_100m.wav
```

- **WAV:** mono, 32-bit float, 48 kHz by default, each normalized to a peak of 1.
- **Variants:** 8 by default, with small changes in charge (about 1%), burn coefficient and seed so repeated shots differ. `blast_03` and `jet_03` come from the same simulated shot and must be played together.
- **Aligned starts:** a blast and its jet share one start time, so playing both at once keeps their timing.
- **Crack files:** one per miss distance, because the pulse gets longer with distance.

`gun.json` example (peaks and speed are illustrative):

```json
{
  "format_version": 1,
  "tool_version": "0.1.0",
  "name": "rifle_308",
  "sample_rate": 48000,
  "reference_distance_m": 1.0,
  "onset_seconds": 0.001,
  "bullet": {
    "muzzle_velocity_mps": 800.0,
    "diameter_m": 0.00782,
    "length_m": 0.031,
    "speed_decay_distance_m": 1000.0
  },
  "shots": [
    {
      "blast": { "file": "blast_00.wav", "peak_pa": 5235.0 },
      "jet":   { "file": "jet_00.wav",   "peak_pa": 520.0 }
    }
  ],
  "cracks": [
    { "file": "crack_10m.wav", "miss_distance_m": 10.0, "peak_pa": 214.0 }
  ],
  "source_config": {}
}
```

`source_config` holds every input and seed, so any asset can be regenerated. Loaders must reject an unknown `format_version`.

**Done when:** exporting the same config twice with one build gives identical files, and a test reads the folder back and recovers the original pressures.

## Interfaces

1. **Command line (first):** `export` takes a gun config and writes an asset folder. `preview` takes a gun, environment and listener position and writes a mixed WAV plus separate layers. Because it's scriptable, assets can be rebuilt in one command.
2. **Desktop window (after gate B):** Dear ImGui with sliders for the gun, environment and listener, a fire button, waveform view, layer mute/solo, preset save/load and export. Simulate on a worker thread. Use a coarse 4 mm grid while dragging sliders and the full grid for export.

## Listening

An AI can't hear the result, and passing tests won't prove it sounds like a gun. **Stop at each gate and ask Francisco to listen. Don't tune past a gate on spectrum plots alone.**

- A muzzle blast lasts only a few milliseconds. Dry, it will sound like a hard pop **even when correct**. Judge it in `open_field` or `forest`.
- Use headphones or full-range speakers. Laptop and phone speakers drop the low end and leave mostly hiss.
- Compare with real recordings at matched loudness. The Free Firearm Sound Library on OpenGameArt is CC0: https://opengameart.org/content/the-free-firearm-sound-library
- If it sounds wrong, solo each layer to find the cause before changing any parameter.

## Order of work

| Phase | Work | Stop for |
|---|---|---|
| 0 | Project layout and library proposal | Approval |
| 1 | Stage 1, command-line skeleton, tests | |
| 2 | Stages 2 and 3, tests | |
| 3 | Stage 6 and the `preview` command | **Gate A:** does blast plus environment read as a gun? |
| 4 | Stages 4 and 5 | **Gate B:** does it read as a sniper rifle, near and far? |
| 5 | `export` command and asset format, tests | Approval of the format |
| 6 | Desktop window | Approval of the workflow |
| 7 | More presets: 12 gauge pump, .45 pistol | Listening |

If gate A fails after a reasonable effort, stop and discuss it. The fallback is to let the tool import a trimmed real recording as the blast layer and keep everything else.

## What Assisi does with the assets

Reference for later. Nothing here is built in this project.

- Pick a random shot variant and play its blast and jet together from the muzzle, through the ray traced audio.
- Play the crack as a **separate source at its emission point**. Compute whether it's heard, where from and when, using the stage 5 formulas and the `bullet` values. Choose the crack file closest to the miss distance and scale it to the exact peak.
- Apply delay, distance loss, air absorption, direction and reflections at runtime. The files contain none of them.
- A rifle at 1 m is near 169 dB and won't fit a game mix. Keep pascals in the simulation and compress to a playable range in the mixer.
- In multiplayer, each player computes their own crack from the shared shot data.
- Decide whether animals hear a shot with gameplay rules, not from audio output.
