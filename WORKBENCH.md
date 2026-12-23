# Tuning guns by ear

`web/index.html` is a page of sliders that runs the whole simulator in the browser. To open it:

    python3 -m http.server -d web

Every sound is described by one line of text, a recipe. Anything not named stays normal, and a bare gun name is the
realistic sound:

    rifle_308 punch=7 weight=3 length=0.10 echo=2

The page can save what you hear as WAV files. It can also leave out the echo or the drop-off, for a game that makes its own.
To turn recipes into WAV files from the command line, at distances from 0 to 1,200 m, as far as each gun carries, put them in a file, one per line, and run:

    ./gunsound OUT_DIR recipe FILE [field|forest|valley|urban|indoor]

The controls, their ranges and the starting points are `kKnobs` and `kStarts` in `gunsound_prototype.cpp`. The page reads
them from there. After changing the simulator, rebuild `web/gunchamber.js` with the line at the top of
`tools/workbench.cpp` (needs Emscripten).

`Workbench` keeps the gas simulation and the echoes until something that affects them changes, so most sliders take about
50 ms. Powder and barrel length run the gas again, which takes up to about a second.

## Distance

`faded` in `gunsound_prototype.cpp` decides how much quieter a shot is, in three stages: it drops a little in the first 50 m
(`drop`), slowly after that while the sound changes character (`fade`), and goes to nothing over the last 40% of its range. `carry`
is that range in metres. `kFalloff` has each gun's own three numbers: weaker guns drop faster as well as carrying less far. `world` stretches all of it, so a new map size is one number.
Beyond its range a gun is silent, so a game can skip the sound altogether.

Not in it yet: the crack of a passing bullet, full auto, and the other guns' starting points.
