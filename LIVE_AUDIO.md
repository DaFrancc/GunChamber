# Live gun audio

How the live version works, what is worth borrowing for a game engine, and what is not ready.

## Files

| File | What it is |
|---|---|
| `gunsound_prototype.cpp` | The whole simulator, the file export and the live playback. Build lines are at the top. |
| `tools/bench_live.cpp` | Times loading, moving an echo, and each block of sound. |
| `tools/export_live.cpp` | Writes the prepared guns and places for the web page. |
| `web/live.js`, `web/range.html` | The same live mixing in a browser, and the listening page. |

To hear it in a browser:

    g++ -std=c++20 -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp-simd -pthread -o export_live tools/export_live.cpp
    ./export_live web
    python3 -m http.server -d web        # then open /range.html

Only the page's live style works this way. Its other styles need clips that are not in this repository.

## How a shot is made

1. **Once per gun (`prepare`, giving a `LiveGun`):** simulate the gas, finish a whole shot, and keep what every shot shares,
   four examples of what differs, and what goes into the echo. The overload and the gun's tone are already in them. This is
   the slow part, so the result can be saved to a file and loaded instead.
2. **Per shot (`LiveShot`):** blend two of the examples at random over the shared part. No physics.
3. **Per place (`Scene`, `LiveEcho`):** turn a list of reflections into one echo that every shot goes through.
4. **Per block (`LiveMixer`):** add up the shots, run the echo, and level the result.

## Worth borrowing

- **Save what was slow to make (`LiveGun::save` and `load`).** The game loads small files and never runs the simulation.
- **Do the slow work at load, and only blend when it plays.** This gained more than all the faster code together.
- **Most of the noise belongs to the gun (`kOwn`, `kNew`).** With new noise for every shot, two shots of one gun differed as
  much as two guns, so nobody could learn them. Now about 81% of the noise is the same every time.
- **Tone after overload (`toned`).** Overload flattens whatever tone goes into it, which makes every gun alike.
- **Nothing on the audio thread allocates, locks or waits.** `LiveMixer` has a fixed set of shots, and every buffer is
  made before playing.
- **An exact start inside the block.** `LiveShot::start` takes how far into the block the trigger was pulled. Starting
  sounds only on a block or frame boundary makes automatic fire uneven.
- **Echo in short and long pieces (`LiveEcho`).** Short pieces make it answer at once. Long pieces are far cheaper, and
  their work is spread over eight blocks so that no block is much slower than the rest.
- **Skip what is silent.** Air takes the treble out of the late echo, so those pieces stop at the highest pitch that is
  left (120 dB down). An echo that has rung out costs almost nothing until the next shot.
- **Keep the surroundings, redo only the paths (`Scene::move`).** Runs on a background thread.
- **Loops the compiler can run on many values at once.** Plain arrays, no branches, `#pragma omp simd`, and `fast_exp`,
  `fast_log` and `fast_tanh` in place of the library's.
- **Flush numbers too small to hear to zero.** They made some blocks four times slower.

- **Two resonances per gun (`Character`'s voice), kept low.** Air removes treble first. In a test that named the gun from
  one shot, guns told apart by treble were lost in woods and streets even at 100 m.

## How the game style is tuned

Weaker guns are higher and fade sooner. Stronger guns are lower and fade later. Shotguns are deep but over quickly. All of
it is in `kCharacters`. The shells `shotgun_12_slug` and `shotgun_12_bird` are guns of their own there and in `kGuns`.

A program compared 150 shots in five places, with some added noise, against each gun learned at 5 m in the open field.
It named 142 correctly from 100 m and 139 from 300 m, against 100 and 95 before this tuning. That is a program, not a
person: it says the guns differ enough, not that they sound good.

## Before copying

- This is a prototype in one file, with short names and few checks. Take the ideas and rewrite them in the engine's style.
- `fast_exp`, `fast_log` and `fast_sin_turns` rely on exact floating-point order. Do not build them with `-ffast-math`
  or `/fp:fast`.
- It has been built with GCC and Clang on Linux only. Without `-fopenmp-simd` it still works, but may be much slower.
- Live guns use coarser gas cells late in the shot. That must wait until the pressure at the muzzle has dropped. Going by
  time alone added false bass to the .50s.
- A block is 512 samples (`kBlock`). A mixer that works in smaller pieces, such as Assisi's 256, needs that changed.

## Not ready

- The overload and compression are baked in for a listener close to the gun. They should come after distance and echo.
- Swapping in a new echo cuts off the one that is ringing. It needs a crossfade. The web page has one, the C++ does not.
- There is no limiter, so many loud guns at once can go past full scale.
- When all 256 shots are playing, new ones are dropped rather than replacing the quietest.
  Each gun firing at 800 rounds a minute uses about ten, so roughly 25 at once fill it.
- The places are random stand-ins, not a real map. `Scene::add` takes one reflection at a time: direction out, direction
  in, distance travelled and strength.

## Loading

On one core of a 2.1 GHz server:

| | Time |
|---|---|
| Load a saved gun (0.5 to 1.6 MB, about 11 MB for all twelve), once the system has the file in memory | 0.3 ms on average, 0.9 ms at worst |
| Prepare a gun from its settings | 80 to 160 ms, and about 400 ms for the .50s |
| The field that guns are prepared in, once for all of them | about 140 ms |

`./gunsound OUT_DIR all field live` writes the twelve `.gun` files. A file from another version is refused, so change
`kMagic` whenever the layout changes.

## Measured

One core of a 2.1 GHz server, 10.7 ms blocks, from `tools/bench_live.cpp` with the 5.56 carbine in the field:

| | Mean per block |
|---|---|
| Nothing playing | 0.004 ms |
| 1 gun at 800 rounds a minute | 0.05 ms |
| 10 guns | 0.05 to 0.07 ms |
| 50 guns | 0.07 to 0.09 ms |

The slowest block in the last runs took 1.5 ms, and 3.7 ms in earlier ones on this shared server. Moving the listener
takes about 30 ms on a background thread.
