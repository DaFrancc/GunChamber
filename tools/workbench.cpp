// The workbench page's engine: the whole simulator, compiled for the browser, so its sliders change the real thing.
//
// Build: em++ -std=c++20 -O3 -msimd128 -fno-math-errno -fno-trapping-math -fopenmp-simd -sSINGLE_FILE -sMODULARIZE
//        -sEXPORT_NAME=GunChamber -sALLOW_MEMORY_GROWTH -sENVIRONMENT=worker,node -sEXPORTED_RUNTIME_METHODS=cwrap,UTF8ToString,HEAPF32
//        -sEXPORTED_FUNCTIONS=_malloc,_free --no-entry -o web/gunchamber.js tools/workbench.cpp
#include <bit>
#ifndef __cpp_lib_bit_cast  // older Emscripten libraries lack it
namespace std { template <class To, class From> constexpr To bit_cast(const From& x) { return __builtin_bit_cast(To, x); } }
#endif

#define main gunsound_main
#include "../gunsound_prototype.cpp"
#undef main

#include <emscripten.h>

extern "C" {

// The controls and the starting points, so the page never has its own copy.
EMSCRIPTEN_KEEPALIVE const char* gc_setup() {
    static std::string s;
    s = "{\"knobs\":{";
    char line[256];
    for (auto& k : kKnobs) {
        snprintf(line, sizeof line, "%s\"%s\":[%g,%g,%g]", &k == &kKnobs[0] ? "" : ",", k.name, k.low, k.high, k.normal);
        s += line;
    }
    s += "},\"starts\":[";
    for (auto& start : kStarts) {
        snprintf(line, sizeof line, "%s[\"%s\",\"%s\"]", &start == &kStarts[0] ? "" : ",", start.name, start.recipe);
        s += line;
    }
    s += "],\"own\":{";
    for (auto& [gun, own] : kFalloff) {
        snprintf(line, sizeof line, "%s\"%s\":{\"carry\":%g,\"drop\":%g,\"fade\":%g,\"body\":%g}", gun == kFalloff.begin()->first ? "" : ",", gun.c_str(), own.carry, own.drop, own.fade, body_of(gun, {}));
        s += line;
    }
    return (s += "}}").c_str();
}

static std::vector<float> sound;
static double facts[3];

// Every `seed` is another shot of the same gun, with a slightly different charge. 1 is the one the sliders play.
// Returns the number of samples per ear, or 0 if the recipe is not understood. The left ear comes first, then the right.
EMSCRIPTEN_KEEPALIVE int gc_render(const char* recipe, const char* place, double metres, int seed) {
    static Workbench bench;
    std::string gun;
    Direction d;
    if (!read_recipe(recipe, gun, d) || std::find(kEnvironments.begin(), kEnvironments.end(), place) == kEnvironments.end()) return 0;
    const auto mix = bench.render(*std::find_if(kGuns.begin(), kGuns.end(), [&](auto& g) { return g.name == gun; }), d, place, metres, std::max(1, seed));
    sound.clear();
    for (auto& ear : mix) sound.insert(sound.end(), ear.begin(), ear.end());
    facts[0] = bench.facts.velocity; facts[1] = bench.facts.muzzle_pressure; facts[2] = bench.facts.blast;
    return int(mix[0].size());
}
// How many dB quieter this recipe is at a distance. Infinite once it is out of earshot, -1 if the recipe is not understood.
EMSCRIPTEN_KEEPALIVE double gc_faded(const char* recipe, double metres) {
    std::string gun;
    Direction d;
    return read_recipe(recipe, gun, d) ? faded(metres, falloff_of(gun, d)) : -1;
}
EMSCRIPTEN_KEEPALIVE const float* gc_sound() { return sound.data(); }
EMSCRIPTEN_KEEPALIVE double gc_fact(int which) { return which >= 0 && which < 3 ? facts[which] : 0; }

}
