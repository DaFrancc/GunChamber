// Listening prototype: physical gun settings -> finished gunshot audio, for many guns and environments.
// Follows gunshot_prototype.cpp (stages 1 and 2) and adds what that one lacks: a jet derived from the simulated
// outflow, directivity, dense scattering environments, action sounds and a recording chain.
//
// Build: g++ -std=c++20 -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp-simd -pthread -o gunsound gunsound_prototype.cpp
// Run:   ./gunsound OUT_DIR [gun|all] [environment|all] [position|all|assisi|live] [seed] [variants] [realistic|game]
//
// Writes OUT_DIR/<gun>_<environment>_<position>_{natural,produced}.wav (finished stereo mixes) and dry mono layers
// OUT_DIR/<gun>_dry_{blast,jet,action}.wav. All 48 kHz, 32-bit float. Extra variants of a shot end in _v2, _v3, ...
// Full-auto guns also get a 10-round burst, OUT_DIR/<gun>_<environment>_<position>_burst_<mix>.wav.
// The game style trades realism for guns that are easy to tell apart. It writes one mix, ..._game.wav,
// without any action sounds.
//
// Run:   ./gunsound OUT_DIR recipe FILE [environment]
// Renders sounds tuned on the workbench page. Every line of FILE is one recipe, such as "rifle_308 punch=6 weight=4".
//
// Position "assisi" writes parts for a game engine that places sounds itself, in OUT_DIR/<gun>/:
//   shot_1.wav ...   mono and dry: no echo, distance, air or direction. The engine adds those.
//   crack.wav        mono: the bullet's supersonic crack passing 10 m away. Its source is out along the bullet's path.
//   tail_<env>.wav   stereo: only the echoes, for as long as the engine has none of its own.
// Shot and tail share one start time and are already balanced: played together at the same volume they make the full sound.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kAtm = 101325.0;
constexpr double kSound = 343.0;
constexpr double kRate = 48000.0;
constexpr int kOver = 4;                    // source layers are generated at kRate * kOver
constexpr double kHiRate = kRate * kOver;
using Signal = std::vector<double>;
using Rng = std::mt19937;

double uniform(Rng& r) { return (r() + 0.5) / 4294967296.0; }
double gaussian(Rng& r) {
    const double size = std::sqrt(-2 * std::log(uniform(r)));  // drawn in this order by every compiler
    return size * std::cos(2 * kPi * uniform(r));
}

// ---------------------------------------------------------------- guns

enum class Action { Manual, Slide, Gas };

// Versions of exp, log, sin and tanh the compiler can run on several values at once. Good to about 1e-12.
inline double fast_exp(double x) {
    const double k = x * 1.4426950408889634 + 6755399441055744.0, n = k - 6755399441055744.0;
    const double r = (x - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10;
    double p = 1.0 / 39916800;
    for (double c : {1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0}) p = p * r + c;
    return p * std::bit_cast<double>((std::bit_cast<uint64_t>(k) + 1023) << 52);
}
inline double fast_log(double x) {
    const uint64_t b = std::bit_cast<uint64_t>(x) - 0x3fe6a09e667f3bcdull;
    const double n = std::bit_cast<double>(((b >> 52) ^ 0x800) | 0x4330000000000000ull) - (4503599627370496.0 + 2048);
    const double m = std::bit_cast<double>((b & 0x000fffffffffffffull) + 0x3fe6a09e667f3bcdull), t = (m - 1) / (m + 1), z = t * t;
    double p = 1.0 / 17;
    for (double c : {1.0 / 15, 1.0 / 13, 1.0 / 11, 1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3, 1.0}) p = p * z + c;
    return n * 0.6931471805599453 + 2 * t * p;
}
inline double fast_sin_turns(double u) {  // sin(2 pi u)
    const double k = 2 * u + 6755399441055744.0, x = (u - 0.5 * (k - 6755399441055744.0)) * 2 * kPi, z = x * x;
    double p = -1.0 / 1307674368000.0;
    for (double c : {1.0 / 6227020800.0, -1.0 / 39916800, 1.0 / 362880, -1.0 / 5040, 1.0 / 120, -1.0 / 6, 1.0}) p = p * z + c;
    return std::bit_cast<double>(std::bit_cast<uint64_t>(x * p) ^ (std::bit_cast<uint64_t>(k) << 63));
}
inline double fast_tanh(double x) {
    const double c = x > 20 ? 20 : x < -20 ? -20 : x;
    return 1 - 2 / (fast_exp(2 * c) + 1);
}
inline float fast_exp(float x) {  // single precision, for x between -80 and 80
    const float k = x * 1.44269504f + 12582912.f, n = k - 12582912.f, r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float p = 1.f / 720;
    for (float c : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = p * r + c;
    return p * std::bit_cast<float>((std::bit_cast<uint32_t>(k) + 127) << 23);
}
inline float fast_log(float x) {
    const uint32_t b = std::bit_cast<uint32_t>(x) - 0x3f3504f3u;
    const float n = float(int32_t(b) >> 23), m = std::bit_cast<float>((b & 0x7fffffu) + 0x3f3504f3u), t = (m - 1) / (m + 1), z = t * t;
    return n * 0.69314718f + 2 * t * (1 + z * (1.f / 3 + z * (1.f / 5 + z * (1.f / 7 + z / 9))));
}
inline float fast_tanh(float x) {
    const float c = x > 9.f ? 9.f : x < -9.f ? -9.f : x;
    return 1 - 2 / (fast_exp(2 * c) + 1);
}
// The same numbers as calling gaussian(r) n times.
std::vector<double> gaussians(Rng& r, size_t n) {
    std::vector<double> a(n), b(n);
    for (size_t i = 0; i < n; ++i) { a[i] = uniform(r); b[i] = uniform(r); }
    double *__restrict x = a.data(), *__restrict y = b.data();
#pragma omp simd
    for (size_t i = 0; i < n; ++i) x[i] = std::sqrt(-2 * fast_log(x[i])) * fast_sin_turns(y[i] + 0.25);
    return a;
}

struct Gun {
    std::string name;
    double bore, travel, chamber, charge, mass;  // SI units
    double muzzle_velocity;                      // target; the burn coefficient is solved to reach it
    double engraving_pressure;
    Action action;
    double action_size;                          // 1 = rifle-sized moving parts
    double bullet_length;
    double rounds_per_minute = 0;                // 0 = not full auto
    double brake = 0;                            // 0..1, how much a muzzle brake turns the blast sideways and back
};

const std::vector<Gun> kGuns = {
    {"rifle_308",    7.82e-3, 0.559, 3.50e-6, 2.85e-3, 10.9e-3, 790, 25e6, Action::Manual, 1.0, 31e-3},
    {"carbine_556",  5.70e-3, 0.340, 1.90e-6, 1.68e-3,  4.0e-3, 880, 25e6, Action::Gas,    0.8, 23e-3, 800},
    {"sniper_50",   12.95e-3, 1.000, 18.0e-6, 15.0e-3, 42.8e-3, 860, 25e6, Action::Gas,    1.8, 58e-3, 0, 1},
    {"shotgun_12",  18.50e-3, 0.660, 8.00e-6, 1.70e-3, 35.0e-3, 400,  4e6, Action::Manual, 1.1, 18e-3},
    {"shotgun_12_slug", 18.50e-3, 0.660, 8.00e-6, 2.30e-3, 28.0e-3, 490, 4e6, Action::Manual, 1.1, 20e-3},
    {"shotgun_12_bird", 18.50e-3, 0.660, 8.00e-6, 1.50e-3, 32.0e-3, 365, 4e6, Action::Manual, 1.1, 18e-3},
    {"pistol_9mm",   9.02e-3, 0.095, 0.60e-6, 0.40e-3,  8.0e-3, 360, 12e6, Action::Slide,  0.6, 15e-3},
    {"pistol_45",   11.48e-3, 0.108, 1.00e-6, 0.42e-3, 14.9e-3, 255,  8e6, Action::Slide,  0.75, 17e-3},
    {"rifle_ak",     7.87e-3, 0.370, 2.00e-6, 1.60e-3,  8.0e-3, 715, 25e6, Action::Gas,    1.0,  26e-3, 640},
    {"smg_9mm",      9.02e-3, 0.205, 0.60e-6, 0.40e-3,  8.0e-3, 400, 12e6, Action::Slide,  0.7,  15e-3, 800},
    {"gpmg_762",     7.82e-3, 0.580, 3.50e-6, 2.95e-3,  9.5e-3, 840, 25e6, Action::Gas,    1.3,  29e-3, 720},
    {"hmg_50",      12.95e-3, 1.040, 18.0e-6, 15.0e-3, 42.8e-3, 870, 25e6, Action::Gas,    2.2,  58e-3, 520},
};

// ---------------------------------------------------------------- game style

// Real guns are hard to tell apart. The game style keeps the complete simulated shot and adds layers to it. Each gun owns
// its own mix of four things people hear at once: how high it speaks, how long it lasts, how it starts (crack, boom or
// thud), and how clean or rough it is. Every gun keeps some middle, because small speakers play nothing else.
struct Character {
    double scale;                          // stretches the shot in time: above 1 is lower and bigger
    double snap_level, snap_ms;            // a hard supersonic-style crack on the front, relative to the blast peak
    double pellets, pellet_ms;             // how many cracks share it, and how long they take to pass: 1 is one bullet or slug
    double weight_scale, weight_level;     // a slowed-down copy underneath: chest and low end
    double roar_scale, roar_level;         // the burning gas, slowed down: a rough, fiery body after the attack
    double thump_hz, thump_level, thump_seconds;  // pitched body
    double boom_delay;                     // seconds the weight, roar and thump wait behind the crack
    double hold, fall;                     // the body stays up for `hold` seconds, then dies away with this time constant
    double grit_hz, grit;                  // a rasp: how fast the body flutters, and how deeply (0 to 1)
    double drive_db;                       // overload: more is denser and longer, less is cleaner
    // The gun's own tone. It is applied after the overload, which would otherwise flatten it and make all guns alike.
    double low_hz, low_db, high_hz, high_db;      // raises or lowers everything below and above
    // Its voice: two resonances, which is also how people tell vowels apart. Kept low enough to survive distance and walls.
    double tone_hz, tone_db, tone_q, voice_hz, voice_db;
    double tail_db, tail_seconds;          // echo level and an extra decay time (0 = leave alone)
    double loudness_db;                    // loudness above 250 Hz over the first 0.4 s, which sets the order of power
    double attack_db;                      // extra punch in the first few milliseconds of every round
};
struct NamedCharacter { std::string gun; Character c; };
const std::vector<NamedCharacter> kCharacters = {
    // Strongest first. The rule games teach: less power is higher and fades sooner, more power is lower and fades later.
    // Shotguns break it: deep, but over quickly. On top of the rule, every gun has a voice and a texture of its own.
    //                  size  snap        pellets  weight     roar        thump              late   hold,fall      grit      drive  low          high            voice                           tail        loud   attack
    {"sniper_50",      {1.1,  1.5, 0.45,  1, 0,  2.2, 0.8,  9, 1,  46, 0.25, 0.2,  0.055,  0.1, 0.4,  0, 0,  6,  150, 0.728,  1300, -15,  150, 6, 1.2, 620, 5,  -14, 0,  -15,  4}},
    {"hmg_50",         {1.4,  0.4, 0.4,  1, 0,  1.9, 0.7,  4.5, 0.9,  58, 0.22, 0.159,  0,  0.0898, 0.27,  30, 0.7,  8,  150, 4.19,  1000, -12,  170, 9, 1.8, 440, 7,  -14, 2.4,  -15.5,  3}},
    {"shotgun_12_slug",{1.6,  1, 0.35,  1, 0,  2, 0.9,  5.45, 1.1,  58, 0.22, 0.123,  0,  0.0749, 0.139,  0, 0,  9,  150, 1.25,  1000, -11,  240, 8, 1.2, 520, 3,  -9.51, 1.8,  -15,  3}},
    {"shotgun_12",     {1.5,  0.35, 0.16,  9, 4,  1.8, 0.6,  5.09, 2,  70, 0.05, 0.0981,  0,  0.0867, 0.113,  0, 0,  11,  150, 3.94,  900, -14,  210, 7, 0.6, 520, 3,  -17, 1.6,  -15.5,  0}},
    {"shotgun_12_bird",{1.25,  0.9, 0.07,  60, 14,  1.6, 0.4,  4.58, 2,  90, 0.08, 0.108,  0,  0.0915, 0.128,  0, 0,  10,  150, 1.71,  1900, -9.89,  700, 2, 0.5, 2600, 3,  -12.5, 1.4,  -16.5,  0}},
    {"gpmg_762",       {1.25,  0.2, 0.28,  1, 0,  1.6, 0.6,  4.34, 0.6,  88, 0.22, 0.13,  0,  0.0781, 0.256,  52, 0.75,  7,  150, -2,  1100, -6.05,  330, 13, 2.2, 760, 11,  -14, 2.2,  -17,  2}},
    {"rifle_308",      {1.05,  1.2, 0.35,  1, 0,  1.8, 0.45,  4.11, 0.35,  92, 0.15, 0.14,  0.022,  0.0493, 0.27,  0, 0,  4,  150, -3,  1600, -5,  430, 8, 1.6, 1900, 6,  -7.34, 0,  -17,  4}},
    {"rifle_ak",       {1.1,  0.2, 0.28,  1, 0,  1.6, 0.45,  6.4, 0.9,  110, 0.16, 0.159,  0,  0.1, 0.341,  72, 0.8,  9,  150, 1,  1500, -5.5,  700, 12, 2.2, 1200, 8,  -14, 2,  -17.5,  1}},
    {"carbine_556",    {0.85,  0.9, 0.2,  1, 0,  1.6, 0.4,  4.29, 0.5,  140, 0.14, 0.128,  0,  0.0585, 0.247,  0, 0,  6,  150, -5,  2500, 5.4,  1450, 12, 2.2, 250, 7,  -8.78, 2.2,  -18,  3}},
    {"pistol_45",      {1.15,  0, 0.25,  1, 0,  1.7, 0.5,  5.53, 0.4,  150, 0.28, 0.0947,  0,  0.035, 0.137,  0, 0,  6,  150, -10,  1500, 4,  900, 14, 2.8, 300, 6,  -14, 1.8,  -19,  2}},
    {"smg_9mm",        {0.95,  0, 0.2,  1, 0,  1.6, 0.45,  4.49, 0.7,  190, 0.14, 0.0859,  0,  0.045, 0.125,  105, 0.95,  7,  150, -5,  2200, 0.371,  1500, 14, 2.8, 600, 6,  -12.8, 1.4,  -20,  1}},
    {"pistol_9mm",     {0.8,  0.6, 0.18,  1, 0,  1.6, 0.45,  4.61, 0.45,  210, 0.16, 0.0893,  0,  0.05, 0.15,  0, 0,  5,  150, -7,  2500, 8,  2100, 13, 2.4, 1100, 8,  -4.54, 1.6,  -19.5,  2}},
};

// ---------------------------------------------------------------- stage 1: interior ballistics

struct Exit { double peak_pressure, velocity, pressure, density, burned; };
constexpr double kGasGamma = 1.24;

Exit interior(const Gun& g, double area, double burn) {
    constexpr double f = 1.0e6, covolume = 1e-3, solid = 1600, loss = 0.25, dt = 1e-7;
    double x = 0, v = 0, z = 0.01, peak = 0;
    const double C = g.charge, m = g.mass;
    auto energy = [&] { return C * z * f / (kGasGamma - 1) - (1 + loss) * 0.5 * (1.05 * m + C / 3) * v * v; };
    for (double t = 0; x < g.travel && t < 0.02; t += dt) {
        const double V = g.chamber + area * x - C * (1 - z) / solid - C * z * covolume;
        const double P = std::max(1e5, (kGasGamma - 1) * energy() / V);
        peak = std::max(peak, P);
        const double base = P / (1 + C / (3 * m));
        z = std::min(1.0, z + dt * burn * std::pow(P / 1e8, 0.85) * std::sqrt(std::max(0.05, 1 - 0.6 * z)));
        if (P > g.engraving_pressure || v > 0)
            v = std::max(0.0, v + dt * area * (base - (x < 0.01 ? g.engraving_pressure : 0)) / (1.05 * m));
        x += v * dt;
    }
    const double V = g.chamber + area * g.travel;
    return {peak, v, std::max(2e5, (kGasGamma - 1) * energy() / (V - C * covolume)), C / V, z};
}

// `quick` stops within 0.05 m/s of the muzzle velocity, which is far closer than real ammunition gets.
double solve_burn(const Gun& g, double area, bool quick = false) {
    double lo = 20, hi = 20000;
    if (quick) {
        // Aims for where a straight line between the two ends crosses the target, once both ends give a real speed.
        double below = -g.muzzle_velocity, above = 0, mid = 0;
        int same = 0;
        for (int i = 0; i < 22; ++i) {
            const double a = std::log(lo), b = std::log(hi);
            mid = std::exp(above > 0 && below > -0.5 * g.muzzle_velocity ? a + (b - a) * below / (below - above) : 0.5 * (a + b));
            const double off = interior(g, area, mid).velocity - g.muzzle_velocity;
            if (std::fabs(off) < 0.05) break;
            // An end that stays put twice counts half, or the other end would creep towards the target.
            if (off < 0) { lo = mid; below = off; if (same < 0) above *= 0.5; same = -1; }
            else { hi = mid; above = off; if (same > 0) below *= 0.5; same = 1; }
        }
        return mid;
    }
    for (int i = 0; i < 22; ++i) {
        const double mid = std::sqrt(lo * hi);
        (interior(g, area, mid).velocity < g.muzzle_velocity ? lo : hi) = mid;
    }
    return std::sqrt(lo * hi);
}

// ---------------------------------------------------------------- stage 2: barrel and blast flow

struct Outflow { double rho, u, p, gamma; };
struct Flow {
    Signal pressure_1m;            // Pa over ambient at kHiRate
    std::vector<Outflow> muzzle;   // state at the muzzle face at kHiRate
};

// The grid is even up to just past the 1 m probe, then stretches, so the far end is cheap and too distant to echo back.
// Every loop is free of branches so the compiler can work on several cells at once.
// `quick` doubles the cell size twice, once the pressure at the muzzle has nearly gone: below 2 atmospheres, then below 1.3.
// Going by time alone is not safe. A .50 still holds 33 atmospheres after 4 ms, and merging then adds bass that is not real.
Flow blast_flow(const Gun& g, double A, const Exit& ex, double dx, double duration, bool quick = false) {
    const double tube = g.travel + g.chamber / A * 0.35;  // chamber is wider than the bore, so shorter than V/A
    int nb = quick ? 4 * std::lround(tube / dx / 4) : std::lround(tube / dx);  // cells that merge have to end at the muzzle
    const int even = nb + int(1.2 / dx);
    std::vector<double> edge{-nb * dx};
    for (int i = 1; i <= even; ++i) edge.push_back((i - nb) * dx);
    for (double step = dx; edge.back() < 3.3 || (quick && edge.size() % 4 != 1);) edge.push_back(edge.back() + (step *= 1.04));
    int n = int(edge.size()) - 1;
    const double r0 = std::sqrt(A / (4 * kPi));
    // Cell i is stored at i + 1; the cells at both ends are ghosts: a closed breech and open air.
    using Cell = float;
    using V = std::vector<Cell>;
    V face(n + 1), ivol(n + 2), idx(n + 2), q(n + 2), mo(n + 2), e(n + 2), G(n + 2), p(n + 2), u(n + 2), Gn(n + 2), sq(n + 2), su(n + 2), sp(n + 2);
    V F0(n + 1), F1(n + 1), F2(n + 1), us(n + 1);
    for (int i = 0; i <= n; ++i) face[i] = i <= nb ? A : 4 * kPi * (r0 + edge[i]) * (r0 + edge[i]);
    for (int i = 0; i < n; ++i) {
        const bool in = i < nb;
        idx[i + 1] = 1 / (edge[i + 1] - edge[i]);
        ivol[i + 1] = 1 / (in ? A * dx : 4 * kPi / 3 * (std::pow(r0 + edge[i + 1], 3) - std::pow(r0 + edge[i], 3)));
        const double rho = in ? ex.density : 1.204, vel = in ? ex.velocity * (i + 0.5) / nb : 0;
        const double pr = in ? ex.pressure : kAtm;
        G[i + 1] = in ? 1 / (kGasGamma - 1) : 2.5;
        q[i + 1] = rho; mo[i + 1] = rho * vel; e[i + 1] = pr * G[i + 1] + 0.5 * rho * vel * vel;
    }
    Flow out;
    const int samples = int(duration * kHiRate);
    int probe = nb + int(1.0 / dx) + 1;
    out.pressure_1m.reserve(samples + 1); out.muzzle.reserve(samples + 1);
    double t = 0, integral = 0, window_start = 0;
    int live = std::min(n, nb + 16);  // cells past this are still untouched air
    auto slopes = [](const Cell* __restrict w, Cell* __restrict d, int m) {
        for (int i = 2; i < m; ++i) {
            const Cell a = w[i] - w[i - 1], b = w[i + 1] - w[i], least = std::fabs(a) < std::fabs(b) ? a : b;
            d[i] = a * b <= 0 ? Cell(0) : Cell(0.5) * least;
        }
    };
    auto merge = [&] {  // every two cells into one, keeping mass, momentum and energy
        for (int i = 1; i <= n / 2; ++i) {
            const int a = 2 * i - 1, b = 2 * i;
            const Cell va = 1 / ivol[a], vb = 1 / ivol[b], all = 1 / (va + vb);
            for (V* v : {&q, &mo, &e, &G}) (*v)[i] = ((*v)[a] * va + (*v)[b] * vb) * all;
            ivol[i] = all; idx[i] = 1 / (1 / idx[a] + 1 / idx[b]); face[i] = face[2 * i];
        }
        n /= 2; nb /= 2; dx *= 2; probe = (probe + 1) / 2; live = std::min(n, live / 2 + 8);
    };
    int merges = quick ? 0 : 2;
    while (int(out.pressure_1m.size()) < samples) {
        if (merges < 2 && t > (merges ? 0.005 : 0.003) && p[nb] < (merges ? 1.3 : 2.0) * kAtm) { merge(); ++merges; }
        const int m = live;
        Cell fastest = 0;
        {
            const Cell *__restrict Q = q.data(), *__restrict M = mo.data(), *__restrict E = e.data(), *__restrict K = G.data();
            Cell *__restrict U = u.data(), *__restrict P = p.data();
#pragma omp simd reduction(max : fastest)
            for (int i = 1; i <= m; ++i) {
                U[i] = M[i] / Q[i];
                const Cell raw = (E[i] - Cell(0.5) * M[i] * U[i]) / K[i];
                P[i] = raw > Cell(1) ? raw : Cell(1);
                const Cell speed = std::fabs(U[i]) + std::sqrt((1 + 1 / K[i]) * P[i] / Q[i]);
                fastest = fastest > speed ? fastest : speed;
            }
        }
        q[0] = q[1]; u[0] = -u[1]; p[0] = p[1]; G[0] = G[1];
        q[m + 1] = q[m]; u[m + 1] = u[m]; p[m + 1] = p[m]; G[m + 1] = G[m];
        slopes(q.data(), sq.data(), m); slopes(u.data(), su.data(), m); slopes(p.data(), sp.data(), m);
        for (auto* d : {&sq, &su, &sp}) (*d)[m] = 0;
        const Cell dt = Cell(0.45 * dx) / fastest;
        {
            const Cell *__restrict Q = q.data(), *__restrict W = u.data(), *__restrict P_ = p.data(), *__restrict K_ = G.data();
            const Cell *__restrict dq = sq.data(), *__restrict du = su.data(), *__restrict dp = sp.data();
            Cell *__restrict f0 = F0.data(), *__restrict f1 = F1.data(), *__restrict f2 = F2.data(), *__restrict fs = us.data();
#pragma omp simd
            for (int j = 0; j <= m; ++j) {
                const Cell rl = Q[j] + dq[j], ul = W[j] + du[j], pl = P_[j] + dp[j], gl = K_[j];
                const Cell rr = Q[j + 1] - dq[j + 1], ur = W[j + 1] - du[j + 1], pr = P_[j + 1] - dp[j + 1], gr = K_[j + 1];
                const Cell cl = std::sqrt((1 + 1 / gl) * pl / rl), cr = std::sqrt((1 + 1 / gr) * pr / rr);
                const Cell l1 = ul - cl, l2 = ur - cr, h1 = ul + cl, h2 = ur + cr;
                const Cell Sl = l1 < l2 ? l1 : l2, Sr = h1 > h2 ? h1 : h2;
                const Cell Ss = (pr - pl + rl * ul * (Sl - ul) - rr * ur * (Sr - ur)) / (rl * (Sl - ul) - rr * (Sr - ur));
                const bool left = Ss >= 0;
                const Cell R = left ? rl : rr, U = left ? ul : ur, P = left ? pl : pr, K = left ? gl : gr, S = left ? Sl : Sr;
                const Cell E = P * K + Cell(0.5) * R * U * U, k = R * (S - U) / (S - Ss);
                // The star state counts only when the wave on this side has crossed the face.
                const Cell on = (left ? -S : S) > 0 ? S : Cell(0);
                f0[j] = R * U + on * (k - R);
                f1[j] = R * U * U + P + on * (k * Ss - R * U);
                f2[j] = U * (E + P) + on * (k * (E / R + (Ss - U) * (Ss + P / (R * (S - U)))) - E);
                fs[j] = Ss;
            }
        }
        {
            const Cell *__restrict f0 = F0.data(), *__restrict f1 = F1.data(), *__restrict f2 = F2.data(), *__restrict fs = us.data(), *__restrict a = face.data();
            const Cell *__restrict P = p.data(), *__restrict K = G.data(), *__restrict iv = ivol.data(), *__restrict ix = idx.data();
            Cell *__restrict Q = q.data(), *__restrict M = mo.data(), *__restrict E = e.data(), *__restrict N = Gn.data();
#pragma omp simd
            for (int i = 1; i <= m; ++i) {
                const Cell k = dt * iv[i], in = fs[i - 1] > 0 ? fs[i - 1] : Cell(0), back = fs[i] < 0 ? fs[i] : Cell(0);
                N[i] = K[i] - dt * ix[i] * (in * (K[i] - K[i - 1]) + back * (K[i + 1] - K[i]));
                const Cell rho = Q[i] - k * (a[i] * f0[i] - a[i - 1] * f0[i - 1]);
                Q[i] = rho > Cell(1e-6) ? rho : Cell(1e-6);
                M[i] += -k * (a[i] * f1[i] - a[i - 1] * f1[i - 1]) + k * P[i] * (a[i] - a[i - 1]);
                E[i] -= k * (a[i] * f2[i] - a[i - 1] * f2[i - 1]);
            }
        }
        std::copy(Gn.begin() + 1, Gn.begin() + m + 1, G.begin() + 1);
        if (live < n && std::fabs(p[m - 6] - kAtm) > 1e-4) live = std::min(n, live + 16);
        // Average over each output sample, which also acts as the anti-alias filter.
        double left_dt = dt;
        const double value = probe <= m ? p[probe] - kAtm : 0;
        while (left_dt > 0) {
            const double room = window_start + 1 / kHiRate - t;
            const double step = std::min(room, left_dt);
            integral += value * step; t += step; left_dt -= step;
            if (step == room) {
                out.pressure_1m.push_back(integral * kHiRate);
                out.muzzle.push_back({q[nb], u[nb], p[nb], 1 + 1 / G[nb]});
                integral = 0; window_start = out.pressure_1m.size() / kHiRate; t = window_start;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------- stage 4: jet

// Everything here follows from the simulated outflow. The gas is expanded to ambient pressure to get the real jet
// speed and width, which give the sound power (a fraction of the kinetic power) and the typical eddy frequency.
// The noise is a train of random steep-fronted pulses instead of filtered noise: supersonic jets crackle, they do not hiss.
Signal jet_noise(const Flow& flow, double A, Rng& rng) {
    constexpr double efficiency = 0.0025, strouhal = 0.2, overlap = 5;
    Signal out(flow.muzzle.size() + int(0.03 * kHiRate), 0.0);
    double next = 0;
    for (size_t i = 0; i < flow.muzzle.size(); ++i) {
        const Outflow& s = flow.muzzle[i];
        if (s.u < 20) continue;
        const double g = s.gamma, h0 = g / (g - 1) * s.p / s.rho + 0.5 * s.u * s.u;
        const double pr = std::max(s.p, kAtm), rho = s.rho * std::pow(kAtm / pr, 1 / g);
        const double U = std::sqrt(std::max(s.u * s.u, 2 * (h0 - g / (g - 1) * kAtm / rho)));
        const double mdot = s.rho * s.u * A, D = std::sqrt(4 * mdot / (rho * U) / kPi);
        const double mach = U / kSound;
        const double eta = efficiency * std::min(1.0, std::pow(mach / 2, 5));  // falls away fast when subsonic
        const double rms = std::sqrt(eta * 0.5 * mdot * U * U * 1.2 * kSound / (4 * kPi));  // at 1 m
        const double centre = std::clamp(strouhal * U / D, 150.0, 16000.0);
        const double rate = overlap * centre;
        next += rate / kHiRate;
        while (next > 0) {
            next += std::log(uniform(rng));
            const double T = std::exp(0.8 * gaussian(rng)) / (1.4 * centre);
            const double amp = rms * -std::log(uniform(rng)) * std::sqrt(3.0 / (2 * rate * T)) * (uniform(rng) < 0.7 ? 1 : -0.6);
            // Bigger eddies form further downstream, so they arrive later.
            const double start = i + (1.5 * D / U + 1.2 * T * uniform(rng)) * kHiRate;
            const int len = std::max(2, int(T * kHiRate));
            for (int k = 0; k < len && size_t(start) + k < out.size(); ++k)
                out[size_t(start) + k] += amp * (1 - 2 * (k + 0.5) / len);
        }
    }
    return out;
}

// ---------------------------------------------------------------- filters and FFT

// Forward transform with real and imaginary parts in separate arrays (Stockham, radix 4): no reordering pass and simple
// inner loops. Swapping the two arrays gives the inverse, unscaled.
class Fft {
public:
    explicit Fft(size_t n) : n_(n), wr_(n), wi_(n), tr_(n), ti_(n) {
        for (size_t i = 0; i < n; ++i) { wr_[i] = float(std::cos(2 * kPi * i / n)); wi_[i] = float(-std::sin(2 * kPi * i / n)); }
    }
    size_t size() const { return n_; }
    void operator()(std::vector<float>& re, std::vector<float>& im) {
        size_t n = n_, s = 1;
        for (; n >= 4; n /= 4, s *= 4) {
            pass(n / 4, s, re.data(), im.data(), tr_.data(), ti_.data());
            re.swap(tr_); im.swap(ti_);
        }
        if (n == 2) {
            const float *__restrict a = re.data(), *__restrict b = im.data();
            float *__restrict c = tr_.data(), *__restrict d = ti_.data();
            for (size_t i = 0; i < s; ++i) {
                c[i] = a[i] + a[i + s]; c[i + s] = a[i] - a[i + s];
                d[i] = b[i] + b[i + s]; d[i + s] = b[i] - b[i + s];
            }
            re.swap(tr_); im.swap(ti_);
        }
    }

private:
    void pass(size_t m, size_t s, const float* __restrict xr, const float* __restrict xi, float* __restrict yr, float* __restrict yi) const {
        auto butterfly = [&](size_t p, size_t i) __attribute__((always_inline)) {
            const float r1 = wr_[p * s], i1 = wi_[p * s], r2 = wr_[2 * p * s], i2 = wi_[2 * p * s], r3 = wr_[3 * p * s], i3 = wi_[3 * p * s];
            const size_t a = i + s * p, b = a + s * m, c = b + s * m, d = c + s * m, o = i + 4 * s * p;
            const float pr = xr[a] + xr[c], pi = xi[a] + xi[c], mr = xr[a] - xr[c], mi = xi[a] - xi[c];
            const float qr = xr[b] + xr[d], qi = xi[b] + xi[d], jr = xi[d] - xi[b], ji = xr[b] - xr[d];
            const float ur = mr - jr, ui = mi - ji, vr = pr - qr, vi = pi - qi, zr = mr + jr, zi = mi + ji;
            yr[o] = pr + qr; yi[o] = pi + qi;
            yr[o + s] = ur * r1 - ui * i1; yi[o + s] = ur * i1 + ui * r1;
            yr[o + 2 * s] = vr * r2 - vi * i2; yi[o + 2 * s] = vr * i2 + vi * r2;
            yr[o + 3 * s] = zr * r3 - zi * i3; yi[o + 3 * s] = zr * i3 + zi * r3;
        };
        if (s < 16) {
            for (size_t i = 0; i < s; ++i)
#pragma omp simd
                for (size_t p = 0; p < m; ++p) butterfly(p, i);
        } else {
            for (size_t p = 0; p < m; ++p)
#pragma omp simd
                for (size_t i = 0; i < s; ++i) butterfly(p, i);
        }
    }
    size_t n_;
    std::vector<float> wr_, wi_, tr_, ti_;
};

struct Biquad {
    double b0, b1, b2, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    static Biquad make(bool high, double fc, double rate, double Q = 0.7071) {
        const double w = 2 * kPi * std::min(fc, 0.45 * rate) / rate, c = std::cos(w), al = std::sin(w) / (2 * Q), a0 = 1 + al;
        const double k = high ? (1 + c) / 2 : (1 - c) / 2;
        return {k / a0, (high ? -2 : 2) * k / a0, k / a0, -2 * c / a0, (1 - al) / a0};
    }
    double operator()(double x) {
        const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        return y;
    }
};

// Peaking and shelf equalizers (Audio EQ Cookbook).
Signal peaking(Signal x, double fc, double db, double Q) {
    const double A = std::pow(10, db / 40), w = 2 * kPi * fc / kRate, al = std::sin(w) / (2 * Q), c = std::cos(w), a0 = 1 + al / A;
    Biquad f{(1 + al * A) / a0, -2 * c / a0, (1 - al * A) / a0, -2 * c / a0, (1 - al / A) / a0};
    for (auto& v : x) v = f(v);
    return x;
}

Signal shelf(Signal x, bool high, double fc, double db) {
    const double A = std::pow(10, db / 40), w = 2 * kPi * fc / kRate, c = std::cos(w), k = 2 * std::sqrt(A) * std::sin(w) / std::sqrt(2.0), t = high ? -1 : 1;
    const double a0 = (A + 1) + t * (A - 1) * c + k;
    Biquad f{A * ((A + 1) - t * (A - 1) * c + k) / a0, t * 2 * A * ((A - 1) - t * (A + 1) * c) / a0, A * ((A + 1) - t * (A - 1) * c - k) / a0,
             t * -2 * ((A - 1) + t * (A + 1) * c) / a0, ((A + 1) + t * (A - 1) * c - k) / a0};
    for (auto& v : x) v = f(v);
    return x;
}

Signal filtered(Signal x, bool high, double fc, double rate = kRate) {
    Biquad f = Biquad::make(high, fc, rate);
    for (auto& v : x) v = f(v);
    return x;
}

Signal decimate(const Signal& x) {
    constexpr int half = 48;
    static const std::array<double, 2 * half + 1> h = [] {
        std::array<double, 2 * half + 1> taps;
        double sum = 0;
        for (int i = -half; i <= half; ++i) {
            const double w = 0.42 + 0.5 * std::cos(kPi * i / half) + 0.08 * std::cos(2 * kPi * i / half), a = 0.9 * i / kOver;
            sum += taps[i + half] = w * (i ? std::sin(kPi * a) / (kPi * a) : 1.0);
        }
        for (double& v : taps) v /= sum;
        return taps;
    }();
    Signal y(x.size() / kOver);
    const double* taps = h.data();
    for (size_t n = 0; n < y.size(); ++n) {
        const long at = long(n) * kOver, from = std::max(-long(half), -at), to = std::min(long(half), long(x.size()) - 1 - at);
        const double* in = x.data() + at;
        double sum = 0;
#pragma omp simd reduction(+ : sum)
        for (long i = from; i <= to; ++i) sum += in[i] * taps[i + half];
        y[n] = sum;
    }
    return y;
}

// ---------------------------------------------------------------- action: slide, bolt and striker as ringing metal parts

Signal action_sound(const Gun& g, Rng& rng) {
    Signal out(size_t(0.35 * kRate), 0.0);
    auto clack = [&](double at, double level, double low, double high, double decay) {
        const int modes = 26, start = int(at * kRate);
        for (int m = 0; m < modes; ++m) {
            const double f = low * std::pow(high / low, uniform(rng)) / std::sqrt(g.action_size);
            const double tau = decay * std::pow(low / f, 0.4) * (0.5 + uniform(rng)), phase = 2 * kPi * uniform(rng);
            const double a = level * gaussian(rng) / std::sqrt(double(modes));
            for (int i = 0; start + i < int(out.size()) && i < 7 * tau * kRate; ++i)
                out[start + i] += a * std::exp(-i / (tau * kRate)) * std::sin(2 * kPi * f * i / kRate + phase);
        }
        for (int i = 0; i < int(0.004 * kRate); ++i) out[start + i] += level * 0.8 * gaussian(rng) * std::exp(-i / (0.0007 * kRate));
    };
    // Levels in pascals at 1 m; far quieter than the blast, but heard in the gaps.
    if (g.action == Action::Manual) {
        clack(0.0, 2, 900, 6000, 0.012);
    } else {
        const double s = std::sqrt(g.action_size);
        const double lock = g.action == Action::Slide ? 0.002 : 0.006;
        clack(lock, 3, 700, 5000, 0.010);
        clack(lock + 0.022 * s, 7, 500, 5500, 0.016);   // parts hit the rear stop
        clack(lock + 0.058 * s, 9, 600, 7000, 0.020);   // and slam home on the next round
    }
    return out;
}

// ---------------------------------------------------------------- stage 6: environments

struct Vec { double x, y, z; };
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double length(Vec a) { return std::sqrt(dot(a, a)); }

// Gain relative to the all-round blast, in dB, from Maher and Routh's .308 and 9 mm recordings around the gun:
// about 20 dB louder in front than behind, and duller behind.
double directivity(double degrees, double brake) {
    static constexpr double a[] = {0, 30, 60, 90, 120, 150, 180}, bare[] = {6, 6, 5, 0, -4, -10, -14}, braked[] = {3, 4, 6, 6, 4, 0, -4};
    double d[7];
    for (int i = 0; i < 7; ++i) d[i] = bare[i] + brake * (braked[i] - bare[i]);
    for (int i = 0; i < 6; ++i)
        if (degrees <= a[i + 1]) return std::pow(10, (d[i] + (d[i + 1] - d[i]) * (degrees - a[i]) / 30) / 20);
    return std::pow(10, d[6] / 20);
}

// Reflections are sorted by the size of what they hit (small things only scatter high frequencies) and by whether
// they left the gun forwards (bright) or backwards (dull). Each group is a list of delayed copies of the shot.
enum Size { Wall, Trunk, Branch, kSizes };
// A gun also sounds slightly different in every direction, so each reflection gets one of a few takes of the shot.
// With a single take, the notches in its spectrum would colour the whole tail.
constexpr int kTakes = 4;
using Takes = std::array<Signal, kTakes>;
struct Response {
    std::array<std::array<std::vector<std::array<float, 4>>, kSizes>, kTakes> trains;  // [take][size][sample][2 * dull + ear]
};

class Scene {
public:
    Scene(double seconds, Vec gun, Vec ear, bool directional, double brake, double skip = 0) : gun_(gun), ear_(ear), skip_(skip) {
        for (auto& k : r_.trains) for (auto& s : k) s.assign(size_t(seconds * kRate), {});
        for (int i = 0; i <= kAngles; ++i) {
            const double angle = directional ? std::acos(std::clamp(2.0 * i / kAngles - 1, -1.0, 1.0)) * 180 / kPi : 0;
            const double dull = std::clamp((angle - 80) / 80, 0.0, 1.0) * (1 - 0.6 * brake), gain = directional ? directivity(angle, brake) : 1;
            by_angle_[i] = {float(gain * (1 - dull)), float(gain * dull)};
        }
    }
    // A reflection leaving the gun towards `out`, arriving from `in`, after travelling `path` metres.
    void add(Size size, Vec out, Vec in, double path, double gain, int take = 0) {
        const double at = (out.x / length(out) + 1) * 0.5 * kAngles;
        const int cell = std::clamp(int(at), 0, kAngles - 1);
        const double bright = by_angle_[cell][0] + (at - cell) * (by_angle_[cell + 1][0] - by_angle_[cell][0]);
        const double dull = by_angle_[cell][1] + (at - cell) * (by_angle_[cell + 1][1] - by_angle_[cell][1]);
        static const double ahead = std::cos(0.96), aside = std::sin(0.96);
        const double il = 1 / length(in);
        auto& train = r_.trains[take][size];
        for (int ear = 0; ear < 2; ++ear) {  // spaced, angled microphone pair
            const double side = ear ? -1 : 1;
            const double toward = (in.x * ahead + side * in.y * aside) * il;
            const double delay = std::max(0.0, (path - skip_ - side * 0.085 * in.y * il) / kSound * kRate);
            const size_t k = size_t(delay);
            if (k + 1 >= train.size()) continue;
            const double frac = delay - k, amp = gain * (0.65 + 0.35 * toward);
            train[k][ear] += float(amp * bright * (1 - frac)); train[k + 1][ear] += float(amp * bright * frac);
            train[k][2 + ear] += float(amp * dull * (1 - frac)); train[k + 1][2 + ear] += float(amp * dull * frac);
        }
    }
    // Everything that does not depend on where the shot is heard is kept, so moving the gun or the listener only redoes the paths.
    void direct() { const Vec d = ear_ - gun_; const double r = length(d); add(Wall, d, gun_ - ear_, r, 1 / std::max(r, 0.5)); }
    void ground(double reflect) {
        ground_ = reflect;
        const Vec image{gun_.x, gun_.y, -gun_.z}, in = image - ear_;
        const Vec out{ear_.x - gun_.x, ear_.y - gun_.y, -(ear_.z + gun_.z)};
        add(Wall, out, in, length(in), reflect / length(in));
    }
    // One scatterer. A compact one re-radiates as a point, `strength` being its amplitude at 1 m per unit incoming.
    // A tall one (a tree) acts as a line, so its echo fades more slowly; `strength` is then about sqrt(radius / 2).
    void scatter(Size size, Vec at, double strength, double loss_distance, Rng& rng, bool tall = false) {
        const uint32_t take = rng() % kTakes;  // drawn before the level: the order decides the pattern of every place
        const double level = strength * gaussian(rng);
        things_.push_back({float(at.x), float(at.y), float(at.z), float(level), float(1 / loss_distance), tall ? 1.f : 0.f, take * kSizes + size});
    }
    void trace() {
        sort();
        constexpr int kBatch = 512;
        const float gx = gun_.x, gy = gun_.y, gz = gun_.z, ex = ear_.x, ey = ear_.y, ez = ear_.z;
        const float ahead = std::cos(0.96), aside = std::sin(0.96), per_metre = kRate / kSound, skip = skip_;
        std::array<std::array<float, kBatch>, 2> when, amp;
        std::array<float, kBatch> bright, dull;
        const std::array<float, 2>* table = by_angle_.data();
        for (size_t from = 0; from < things_.size(); from += kBatch) {
            const Thing* __restrict t = things_.data() + from;
            const int count = int(std::min<size_t>(kBatch, things_.size() - from));
#pragma omp simd
            for (int i = 0; i < count; ++i) {
                const float ox = t[i].x - gx, oy = t[i].y - gy, oz = t[i].z - gz, ix = t[i].x - ex, iy = t[i].y - ey, iz = t[i].z - ez;
                const float o = std::sqrt(ox * ox + oy * oy + oz * oz), n = std::sqrt(ix * ix + iy * iy + iz * iz);
                const float d1 = o > 1.5f ? o : 1.5f, d2 = n > 1.5f ? n : 1.5f, path = d1 + d2;
                const float compact = d1 * d2, line = std::sqrt(compact * path), fade = -path * t[i].per_loss;
                const float gain = t[i].level / (t[i].tall > 0 ? line : compact) * fast_exp(fade > -60.f ? fade : -60.f);
                const float at = (ox / o + 1) * (0.5f * kAngles) + 0.5f;
                const int cell = int(at);
                const float in = 1 / n, front = ix * ahead * in, side = iy * aside * in, shift = 0.085f * iy * in;
                bright[i] = gain * table[cell][0]; dull[i] = gain * table[cell][1];
                when[0][i] = (path - skip - shift) * per_metre; when[1][i] = (path - skip + shift) * per_metre;
                amp[0][i] = 0.65f + 0.35f * (front + side); amp[1][i] = 0.65f + 0.35f * (front - side);
            }
            for (int i = 0; i < count; ++i) {
                auto& train = r_.trains[t[i].group / kSizes][t[i].group % kSizes];
                for (int ear = 0; ear < 2; ++ear) {
                    const int k = int(when[ear][i]);
                    if (k + 1 >= int(train.size())) continue;
                    const float late = when[ear][i] - k, b = amp[ear][i] * bright[i], d = amp[ear][i] * dull[i];
                    float* a = train[k].data() + ear;
                    a[0] += b * (1 - late); a[2] += d * (1 - late); a[4] += b * late; a[6] += d * late;
                }
            }
        }
    }
    // Heard from somewhere else: the same surroundings, new paths. Left out: the direct sound, which the engine plays itself.
    void move(Vec gun, Vec ear) {
        gun_ = gun; ear_ = ear;
        for (auto& k : r_.trains) for (auto& s : k) std::fill(s.begin(), s.end(), std::array<float, 4>{});
        ground(ground_);
        if (walls_) walls_(*this);
        trace();
    }
    // How to draw the walls again from a new place.
    void walls(std::function<void(Scene&)> draw) { walls_ = std::move(draw); }
    const Response& response() const { return r_; }
    Response take() { trace(); return std::move(r_); }
    Vec gun() const { return gun_; }
    Vec ear() const { return ear_; }

private:
    static constexpr int kAngles = 4096;
    Vec gun_, ear_;
    double skip_;  // metres of travel left out at the start, so a distant shot needs no silence in front of it
    struct Thing { float x, y, z, level, per_loss, tall; uint32_t group; };
    // Neighbours in time end up next to each other, which keeps the echo buffers in the processor's cache.
    void sort() {
        if (sorted_) return;
        sorted_ = true;
        auto key = [](const Thing& t) { return t.group * 512 + std::min(511u, uint32_t(std::sqrt(t.x * t.x + t.y * t.y))); };
        std::vector<uint32_t> start(kTakes * kSizes * 512 + 1);
        for (auto& t : things_) ++start[key(t) + 1];
        for (size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
        std::vector<Thing> out(things_.size());
        for (auto& t : things_) out[start[key(t)]++] = t;
        things_.swap(out);
    }
    std::vector<Thing> things_;
    bool sorted_ = false;
    double ground_ = 0;
    std::function<void(Scene&)> walls_;
    std::array<std::array<float, 2>, kAngles + 1> by_angle_;  // how much leaves the gun in each direction: [bright, dull]
    Response r_;
};

// Trees between two radii around the shooter. Density is effective scatterers per square metre: Hu et al. (MMSP 2021)
// found real forests need far more than one scatterer per tree before the echoes stop sounding sparse.
void trees(Scene& s, double inner, double outer, int count, double strength, double loss, double start_angle, double end_angle, Rng& rng) {
    for (int i = 0; i < count; ++i) {
        const double r = std::sqrt(inner * inner + uniform(rng) * (outer * outer - inner * inner));
        const double a = start_angle + uniform(rng) * (end_angle - start_angle);
        const bool trunk = uniform(rng) < 0.5;
        s.scatter(trunk ? Trunk : Branch, {r * std::cos(a), r * std::sin(a), trunk ? 1.5 + 2 * uniform(rng) : 3 + 12 * uniform(rng)},
                  strength * (trunk ? 1 : 0.7), loss, rng, true);
    }
}

// Single solid things (a truck, a shed, a big trunk, a bench) between two distances. Each gives its own distinct echo,
// smeared over its depth. Without them a tail is as smooth as a reverb plugin; real ones are full of separate slaps.
void objects(Scene& s, double inner, double outer, int count, double strength, double depth, Rng& rng) {
    for (int i = 0; i < count; ++i) {
        const double r = inner * std::pow(outer / inner, uniform(rng)), a = 2 * kPi * uniform(rng), z = 0.3 + 2 * uniform(rng);
        const double level = strength * std::exp(0.7 * gaussian(rng)) / 4;
        for (int k = 0; k < 16; ++k) {
            const double q = r - depth * std::log(uniform(rng)) * 0.4;
            s.scatter(k % 2 ? Wall : Trunk, {q * std::cos(a), q * std::sin(a), z}, level, 1e9, rng);
        }
    }
}

// A hillside: rough ground facing the shooter, with energy spread over its depth.
void ridge(Scene& s, double angle, double width, double distance, double depth, double height, int count, double strength, Rng& rng) {
    for (int i = 0; i < count; ++i) {
        const double a = angle + width * (uniform(rng) - 0.5), up = uniform(rng), r = distance + depth * up * (0.7 + 0.6 * uniform(rng));
        s.scatter(uniform(rng) < 0.3 ? Wall : Trunk, {r * std::cos(a), r * std::sin(a), up * height}, strength * std::sin(kPi * up), 1e9, rng);
    }
}

// Shoebox image sources plus rough-surface scatter. An open top is a missing ceiling.
void box(Scene& s, Vec low, Vec high, double reflect, double end_reflect, bool roof, int order, Rng& rng) {
    const Vec g = s.gun(), e = s.ear();
    for (int i = -order; i <= order; ++i)
        for (int j = -order; j <= order; ++j)
            for (int k = roof ? -order : -1; k <= (roof ? order : 0); ++k) {
                const int bounces = std::abs(i) + std::abs(j) + std::abs(k);
                if (!bounces || (i == 0 && j == 0 && k == -1)) continue;
                auto mirror = [](int n, double lo, double hi, double v) { return n % 2 ? n * (hi - lo) + lo + hi - v : n * (hi - lo) + v; };
                const Vec image{mirror(i, low.x, high.x, g.x), mirror(j, low.y, high.y, g.y), mirror(k, low.z, high.z, g.z)};
                const Vec in = image - e;
                const Vec out{i % 2 ? in.x : -in.x, j % 2 ? in.y : -in.y, k % 2 ? in.z : -in.z};
                // Real walls are not perfect mirrors: spread each bounce into a few nearby arrivals.
                const double d = length(in), gain = std::pow(end_reflect, std::abs(i)) * std::pow(reflect, bounces - std::abs(i)) / d;
                for (int c = 0; c < 6; ++c)
                    s.add(Wall, out, in, d + (c ? 0.35 * bounces * -std::log(uniform(rng)) : 0), gain * (c ? 0.35 * gaussian(rng) : 0.6), int(rng() % kTakes));
            }
}

const std::vector<std::string> kEnvironments = {"dry", "field", "forest", "valley", "urban", "indoor"};

// front: where recordists put a close mic. shooter: the player's own ears. far: 110 m away, in front and to the side.
struct Position { std::string name; Vec ear; };
const std::vector<Position> kPositions = {
    {"front", {1.6, 1.8, 1.5}}, {"shooter", {-0.9, 0.12, 1.62}}, {"far", {95, 55, 1.6}}};

Scene scenery(const std::string& name, Vec gun, Vec ear, bool directional, double brake, Rng& rng, double skip = 0) {
    Scene s(name == "dry" ? 0.5 : name == "valley" ? 5.0 : 3.5, gun, ear, directional, brake, skip);
    s.direct();
    if (name == "dry") return s;
    const double all = 2 * kPi;
    // Rough ground close by: grass, stones, small bumps.
    auto rough_ground = [&](double strength) {
        for (int i = 0; i < 30000; ++i) {
            const double r = 1.5 + 60 * uniform(rng) * uniform(rng), a = all * uniform(rng);
            s.scatter(i % 3 ? Branch : Trunk, {r * std::cos(a), r * std::sin(a), 0}, strength, 60, rng);
        }
    };
    auto walls = [&](Vec low, Vec high, double reflect, double end_reflect, bool roof, int order) {
        s.walls([=, same = rng](Scene& again) { Rng r = same; box(again, low, high, reflect, end_reflect, roof, order, r); });
        box(s, low, high, reflect, end_reflect, roof, order, rng);
    };
    if (name == "field") {
        s.ground(0.75); rough_ground(0.03);
        objects(s, 0.9, 5, 14, 0.25, 0.15, rng);
        // Nothing big stands here, so no echo can be told apart. Thin scrub in every direction, further and further out, lets
        // the shot roll away. A bare plain would give no tail at all, and every gun would sound small.
        trees(s, 25, 590, 200000, 0.35, 130, 0, all, rng);
    } else if (name == "forest") {
        s.ground(0.6); rough_ground(0.03);
        objects(s, 0.9, 5, 14, 0.5, 0.15, rng);
        objects(s, 5, 160, 120, 2.0, 0.8, rng);
        trees(s, 4, 330, 400000, 0.22, 130, 0, all, rng);
        // The low part of a boom goes much further between trunks than the rest, so the deep forest keeps answering quietly.
        // Without it the echo stops dead where the trees above end. The three rings overlap, so the end has no edge.
        trees(s, 60, 360, 60000, 0.2, 350, 0, all, rng);
        trees(s, 180, 480, 60000, 0.2, 350, 0, all, rng);
        trees(s, 260, 590, 60000, 0.2, 350, 0, all, rng);
    } else if (name == "valley") {
        s.ground(0.75); rough_ground(0.03);
        objects(s, 0.9, 5, 14, 0.5, 0.15, rng);
        objects(s, 15, 90, 14, 3.0, 1.0, rng);
        objects(s, 200, 700, 60, 90, 5, rng);
        trees(s, 10, 40, 8000, 0.08, 85, 0, all, rng);
        trees(s, 32, 220, 120000, 0.4, 85, 0, all, rng);
        ridge(s, 1.35, 1.5, 230, 260, 160, 120000, 6, rng);
        ridge(s, -1.5, 1.4, 380, 300, 200, 120000, 9, rng);
        ridge(s, 0.1, 0.7, 700, 250, 220, 100000, 8, rng);
    } else if (name == "urban") {
        s.ground(0.85); rough_ground(0.008);
        objects(s, 1, 9, 16, 0.5, 0.2, rng);
        walls({-60, -9, 0}, {140, 11, 25}, 0.72, 0.2, false, 14);
        for (int i = 0; i < 80000; ++i)  // windows, ledges, parked cars
            s.scatter(i % 2 ? Trunk : Branch, {-60 + 200 * uniform(rng), uniform(rng) < 0.5 ? -9.0 : 11.0, 18 * uniform(rng)}, 0.03, 200, rng);
    } else if (name == "indoor") {
        s.ground(0.85);
        walls({-4, -4, 0}, {26, 4, 3.2}, 0.80, 0.3, true, 16);
    }
    return s;
}

Response environment(const std::string& name, Vec gun, Vec ear, bool directional, double brake, Rng& rng) { return scenery(name, gun, ear, directional, brake, rng).take(); }

// The reflections as impulse responses, one pair of ears per take of the shot.
using Impulses = std::array<std::array<Signal, 2>, kTakes>;  // [take][ear]

// Air absorption grows with distance, so filter the response in overlapping blocks by arrival time. Both ears go
// through one transform, as its real and imaginary part.
// `skip` is the travel left out of the response, and `thick` makes the air take more than it really does.
void absorb(Impulses& all, double skip = 0, double thick = 1) {
    constexpr int N = 1024;
    Fft fft(N);
    std::array<float, N / 2> window;
    for (int i = 0; i < N / 2; ++i) window[i] = float(0.5 * (1 - std::cos(2 * kPi * i / (N / 2))));
    std::array<double, N / 2 + 1> gain, further;  // gain at this distance, and its change from one block to the next
    for (int k = 0; k <= N / 2; ++k) {
        const double khz = k * kRate / N / 1000, db_per_m = (0.004 * khz + 0.00115 * khz * khz) * thick, hop = N / 4 / kRate * kSound;
        further[k] = std::pow(10, -db_per_m * hop / 20);
        gain[k] = skip > 0 ? std::pow(10, -db_per_m * (hop + skip) / 20) : further[k];
    }
    const size_t length = all[0][0].size();
    Impulses y;
    for (auto& take : y) for (auto& ear : take) ear.assign(length + N, 0.0);
    std::vector<float> re(N), im(N), g(N);
    for (size_t at = 0; at < length; at += N / 4) {
        int top = N / 2;
        while (top > 0 && gain[top] < 1e-9) --top;  // nothing audible is left above this
        for (int k = 0; k < N; ++k) { const int f = std::min(k, N - k); g[k] = f <= top ? float(gain[f] / N) : 0.f; }
        for (int k = 0; k <= top; ++k) gain[k] *= further[k];
        for (int take = 0; take < kTakes; ++take) {
            const int count = int(std::min<size_t>(N / 2, length - at));
            std::fill(re.begin(), re.end(), 0.f); std::fill(im.begin(), im.end(), 0.f);
            for (int i = 0; i < count; ++i) { re[i] = float(all[take][0][at + i]) * window[i]; im[i] = float(all[take][1][at + i]) * window[i]; }
            fft(re, im);
            for (int k = 0; k < N; ++k) { re[k] *= g[k]; im[k] *= g[k]; }
            fft(im, re);
            // Zero-phase gains ring slightly before the block; wrap-around is negligible at these slopes.
            double *left = y[take][0].data(), *right = y[take][1].data();
            for (int i = 0; i < N * 3 / 4; ++i) { left[at + i] += re[i]; right[at + i] += im[i]; }
            if (at >= size_t(N / 4)) for (int i = N * 3 / 4; i < N; ++i) { left[at + i - N] += re[i]; right[at + i - N] += im[i]; }
        }
    }
    for (int take = 0; take < kTakes; ++take) for (int ear = 0; ear < 2; ++ear) {
        // The hop leaves the first quarter-block under-weighted, and that is the direct sound: pass it through untouched.
        if (skip <= 0) for (int i = 0; i < N / 4; ++i) y[take][ear][i] += all[take][ear][i] * (1 - window[i]);
        y[take][ear].resize(length);
    }
    all = std::move(y);
}

Impulses impulses(const Response& r, double skip = 0, double thick = 1) {
    Impulses out;
    const double trunk = std::exp(-2 * kPi * 450 / kRate), branch = std::exp(-2 * kPi * 1800 / kRate);
    for (int take = 0; take < kTakes; ++take) {
        const auto& t = r.trains[take];
        const size_t n = t[Wall].size();
        for (auto& ear : out[take]) ear.resize(n);
        // Small things only scatter high frequencies, and what left the gun backwards is dull.
        std::array<double, 4> low_trunk{}, low_branch{};
        std::array<Biquad, 2> soften{Biquad::make(false, 1800, kRate), Biquad::make(false, 1800, kRate)};
        for (size_t i = 0; i < n; ++i) {
            std::array<double, 4> sum;
            for (int c = 0; c < 4; ++c) {
                low_trunk[c] = trunk * low_trunk[c] + (1 - trunk) * t[Trunk][i][c] + 1e-25;
                low_branch[c] = branch * low_branch[c] + (1 - branch) * t[Branch][i][c] + 1e-25;
                sum[c] = t[Wall][i][c] + t[Trunk][i][c] - low_trunk[c] + t[Branch][i][c] - low_branch[c];
            }
            for (int ear = 0; ear < 2; ++ear) out[take][ear][i] = sum[ear] + soften[ear](sum[2 + ear]);
        }
    }
    absorb(out, skip, thick);
    return out;
}

// Game style: make the echoes louder, quieter or shorter, starting shortly after the direct sound.
void shape_tail(Impulses& ir, double direct_seconds, double db, double seconds) {
    Signal gain(ir[0][0].size(), 1.0);
    const double full = std::pow(10, db / 20);
    for (size_t i = 0; i < gain.size(); ++i) {
        const double t = i / kRate - direct_seconds - 0.012;
        if (t <= 0) continue;
        gain[i] = (t < 0.04 ? std::pow(10, db * (t / 0.04) / 20) : full) * (seconds > 0 ? std::exp(-6.9 * t / seconds) : 1);
    }
    for (auto& take : ir) for (auto& ear : take) for (size_t i = 0; i < ear.size(); ++i) ear[i] *= gain[i];
}

Signal slowed(const Signal& x, double scale) {
    Signal y(size_t(x.size() * scale), 0.0);
    for (size_t i = 0; i < y.size(); ++i) {
        const double at = i / scale;
        const size_t j = size_t(at);
        if (j + 1 < x.size()) y[i] = x[j] + (at - j) * (x[j + 1] - x[j]);
    }
    return y;
}

// Game style: layer one simulated shot into its gun's character. `jets` are the takes' jet noise on its own.
// How much of the noise in a shot is the gun's own, the same every time. The rest is new for every round. People learn a gun
// by hearing the same thing again, but copies that match exactly sound like a machine once it fires fast.
constexpr double kOwn = 0.9, kNew = 0.43589;  // the squares add up to 1, so the noise stays as strong

// `own` makes the noise that every shot of this gun shares.
void add_character(Takes& takes, const Takes& jets, const Character& c, Rng& own, Rng& rng, int count = kTakes) {
    auto top = [](const Signal& x) { double p = 1e-12; for (double v : x) p = std::max(p, std::fabs(v)); return p; };
    for (int k = 0; k < count; ++k) {
        const double peak = top(takes[k]);
        Signal x = slowed(takes[k], c.scale);
        const size_t late = size_t(c.boom_delay * kRate);
        auto mix = [&](const Signal& layer, double level) {
            if (level <= 0) return;
            const double g = level * peak / top(layer);
            if (x.size() < late + layer.size()) x.resize(late + layer.size(), 0.0);
            for (size_t i = 0; i < layer.size(); ++i) x[late + i] += g * layer[i];
        };
        mix(slowed(takes[k], c.weight_scale), c.weight_level);
        mix(slowed(jets[k], c.roar_scale), c.roar_level);
        // The crack is an N-shaped pulse like a real one. Shot from a shotgun makes many small ones, which tear instead of snap.
        if (c.snap_level > 0) {
            const double n = c.snap_ms / 1000 * kRate * (0.97 + 0.06 * uniform(rng)), size = c.snap_level * peak / std::sqrt(c.pellets);
            for (int shot = 0; shot < int(c.pellets); ++shot) {
                const size_t at = shot ? size_t(c.pellet_ms / 1000 * kRate * std::pow(uniform(own), 1.5)) : 0;
                const double much = size * (shot ? 0.5 + uniform(own) : 1);
                for (int i = 0; i < n && at + i < x.size(); ++i) x[at + i] += much * (1 - 2 * i / n);
            }
        }
        // The thump starts high and drops. Its pitch wanders and half of it is low noise: a clean tone sounds like a drum machine.
        const size_t body_end = late + size_t(9 * c.thump_seconds * kRate);
        if (x.size() < body_end) x.resize(body_end, 0.0);
        double phase = 0, wander = 0, loud = 1e-12;
        const size_t n = x.size() - late;
        Signal rumble = gaussians(own, n);
        const Signal fresh = gaussians(rng, n);
        for (size_t i = 0; i < n; ++i) rumble[i] = kOwn * rumble[i] + kNew * fresh[i];
        rumble = filtered(filtered(std::move(rumble), false, 1.8 * c.thump_hz), true, 0.5 * c.thump_hz);
        for (double v : rumble) loud += v * v;
        loud = std::sqrt(loud / rumble.size());
        const Signal drift = gaussians(own, n);
        Signal turns(n), body(n);
        double drop = 1, fall = 1;
        const double drop_step = std::exp(-1 / (0.012 * kRate)), fall_step = std::exp(-1 / (c.thump_seconds * kRate));
        for (size_t i = 0; i < n; ++i, drop *= drop_step, fall *= fall_step) {
            wander += 0.02 * drift[i] - wander * 0.002;
            phase += c.thump_hz * (1 + 1.6 * drop) * (1 + 0.5 * wander) / kRate;
            turns[i] = phase;
            body[i] = c.thump_level * peak * std::min(1.0, i / (0.0015 * kRate)) * fall;
        }
#pragma omp simd
        for (size_t i = 0; i < turns.size(); ++i) turns[i] = fast_sin_turns(turns[i]);
        for (size_t i = 0; i < n; ++i) x[late + i] += body[i] * (0.5 * turns[i] + 0.5 * rumble[i] / loud);
        // How long the body lasts, and its rasp.
        const double from = (c.boom_delay + c.hold) * kRate, step = std::exp(-1 / (c.fall * kRate));
        double gain = 1, flutter = 0, rate = 1;
        for (size_t i = 0; i < x.size(); ++i) {
            if (i > from) gain *= step;
            double much = gain;
            if (c.grit > 0) {
                flutter += c.grit_hz * rate / kRate;
                if (flutter >= 1) { flutter -= 1; rate = 1 + 0.2 * gaussian(own); rate = std::clamp(rate, 0.6, 1.5); }
                much *= 1 - c.grit * std::min(1.0, i / (0.012 * kRate)) * flutter;  // jumps up, then sags
            }
            x[i] *= much;
        }
        takes[k] = std::move(x);
    }
}

class Room {
public:
    explicit Room(Impulses ir) : ir_(std::move(ir)) {}
    std::array<Signal, 2> place(const Takes& takes) {
        size_t shot = 0, echo = ir_[0][0].size(), n = 1024;
        for (auto& t : takes) shot = std::max(shot, t.size());
        while (n < shot + echo) n <<= 1;
        if (!fft_ || fft_->size() != n) prepare(n);
        const size_t mask = n - 1;
        std::vector<float> sr(n), si(n), re(n), im(n);
        for (int k = 0; k < kTakes; k += 2) {
            // Two takes share a transform, and so do the two ears, so three transforms do the work of sixteen.
            std::fill(re.begin(), re.end(), 0.f); std::fill(im.begin(), im.end(), 0.f);
            for (size_t i = 0; i < takes[k].size(); ++i) re[i] = float(takes[k][i]);
            for (size_t i = 0; i < takes[k + 1].size(); ++i) im[i] = float(takes[k + 1][i]);
            (*fft_)(re, im);
            const float *__restrict xr = re.data(), *__restrict xi = im.data();
            const float *__restrict ar = spectra_[k][0].data(), *__restrict ai = spectra_[k][1].data(), *__restrict br = spectra_[k + 1][0].data(), *__restrict bi = spectra_[k + 1][1].data();
            float *__restrict yr = sr.data(), *__restrict yi = si.data();
            auto bin = [&](size_t i, size_t j) __attribute__((always_inline)) {
                const float pr = 0.5f * (xr[i] + xr[j]), pi = 0.5f * (xi[i] - xi[j]), qr = 0.5f * (xi[i] + xi[j]), qi = 0.5f * (xr[j] - xr[i]);
                yr[i] += pr * ar[i] - pi * ai[i] + qr * br[i] - qi * bi[i];
                yi[i] += pr * ai[i] + pi * ar[i] + qr * bi[i] + qi * br[i];
            };
            bin(0, 0);
#pragma omp simd
            for (size_t i = 1; i <= mask; ++i) bin(i, n - i);
        }
        (*fft_)(si, sr);
        std::array<Signal, 2> out{Signal(shot + echo), Signal(shot + echo)};
        for (size_t i = 0; i < shot + echo; ++i) { out[0][i] = sr[i]; out[1][i] = si[i]; }
        return out;
    }

private:
    void prepare(size_t n) {
        fft_.emplace(n);
        for (int k = 0; k < kTakes; ++k) {
            auto& [re, im] = spectra_[k];
            re.assign(n, 0.f); im.assign(n, 0.f);
            for (size_t i = 0; i < ir_[k][0].size(); ++i) { re[i] = float(ir_[k][0][i] / n); im[i] = float(ir_[k][1][i] / n); }
            (*fft_)(re, im);
        }
    }
    Impulses ir_;
    std::optional<Fft> fft_;
    std::array<std::array<std::vector<float>, 2>, kTakes> spectra_;
};

struct Crack { bool audible = false; Vec from{}; double delay = 0; Signal pulse; };

Crack crack(const Gun& g, double v0, Vec gun, Vec ear) {
    const double x = ear.x - gun.x, y = std::max(0.5, std::hypot(ear.y - gun.y, ear.z - gun.z));
    const double v = v0 * std::exp(-std::max(0.0, x) / 1000), M = v / kSound;
    Crack c;
    if (x <= 0 || M <= 1.02) return c;
    const double emission = x - y * std::tan(std::asin(1 / M));
    if (emission <= 0) return c;
    const double d = g.bore, l = g.bullet_length;
    const double peak = 0.53 * kAtm * std::pow(M * M - 1, 0.125) * d / (std::pow(y, 0.75) * std::pow(l, 0.25));
    const double T = 1.82 * M * d / (kSound * std::pow(M * M - 1, 0.375)) * std::pow(y / l, 0.25);
    c.audible = true;
    c.from = {gun.x + emission, gun.y, gun.z};
    c.delay = emission / v;
    Signal hi(size_t(0.004 * kHiRate), 0.0);
    for (int i = 0; i < T * kHiRate; ++i) hi[200 + i] = 1 - 2 * i / (T * kHiRate);
    c.pulse = decimate(hi);
    for (auto& p : c.pulse) p *= peak * length(ear - c.from);  // the scene divides by distance again
    return c;
}

// ---------------------------------------------------------------- recording chain

// Gunshots overload microphones and preamps, and engineers then pull the tail up. That is the sound people know.
struct Recorder { std::string name; double overload_db, ratio, threshold, release, high_pass, low_pass, weight_db, finish_db; };
const Recorder kGameRecorder = {"game", 24, 3.6, 0.06, 0.11, 28, 8500, 0, 16};  // punchy, but leaves room for each gun's tone
const std::vector<Recorder> kRecorders = {
    {"natural",  12, 2.5, 0.08, 0.16, 35, 9000, 0, 11},   // close to an untreated field recording
    {"produced", 26, 4.0, 0.05, 0.11, 30, 5500, 7, 20},   // driven hard, tail pulled up, extra low end: the film and game sound
};

// The mixes were tuned on the .308. Anything louder than that hits the same microphone harder by `extra_db`: more
// overload, a bigger body and tail behind the peak, and in the produced mix more low end.
constexpr double kReferenceBlast = 5200;  // Pa at 1 m

using Parts = std::vector<std::array<Signal, 2>>;

// `parts`, if given, are the ingredients of x. They get the same levels and follow x's compressor, so played together they
// make nearly the same sound, but each is softly clipped on its own so it is also clean when heard alone.
// What the recorder did to a sound, for playing the same treatment back live.
struct Chain { double drive = 0, finish = 0, level = 0, loudness = 0; Signal gain, punch; };

void record(std::array<Signal, 2>& x, const Recorder& r, double extra_db, double drive_db = 0, Parts* parts = nullptr, Chain* chain = nullptr) {
    // The produced mix is already near its limit, so there most of the extra goes into low end: more overload would
    // flatten the attack and blur automatic fire.
    const bool produced = r.weight_db > 0;
    const double weight_db = produced ? r.weight_db + extra_db : 0, overload_db = r.overload_db + (produced ? 0.4 : 1) * extra_db + drive_db;
    double peak = 0;
    for (auto& c : x) {
        c = filtered(std::move(c), true, r.high_pass);
        if (weight_db > 0) {
            const Signal low = filtered(c, false, 140);
            for (size_t i = 0; i < c.size(); ++i) c[i] += (std::pow(10, weight_db / 20) - 1) * low[i];
        }
        for (double v : c) peak = std::max(peak, std::fabs(v));
    }
    if (parts) for (auto& part : *parts) for (auto& c : part) {
        c = filtered(std::move(c), true, r.high_pass);
        if (weight_db > 0) {
            const Signal low = filtered(c, false, 140);
            for (size_t i = 0; i < c.size(); ++i) c[i] += (std::pow(10, weight_db / 20) - 1) * low[i];
        }
    }
    const double drive = std::pow(10, overload_db / 20) / peak;
    // Overload, then the top end is lost.
    auto overload = [&](Signal& c) {
        const double rest = std::tanh(0.12);
#pragma omp simd
        for (size_t i = 0; i < c.size(); ++i) c[i] = fast_tanh(c[i] * drive + 0.12) - rest;
        c = filtered(std::move(c), false, r.low_pass);
    };
    for (auto& c : x) overload(c);
    if (parts) for (auto& part : *parts) for (auto& c : part) overload(c);
    double level = 0, loudest = 0;
    const double attack = std::exp(-1 / (0.0015 * kRate)), release = std::exp(-1 / (r.release * kRate)), threshold = r.threshold, slope = 1 / r.ratio - 1;
    Signal gain(x[0].size());
    for (size_t i = 0; i < gain.size(); ++i) {
        const double in = std::max(std::fabs(x[0][i]), std::fabs(x[1][i]));
        level = in > level ? attack * level + (1 - attack) * in : release * level + (1 - release) * in;
        gain[i] = level;
    }
#pragma omp simd
    for (size_t i = 0; i < gain.size(); ++i) { const double over = gain[i] / threshold; gain[i] = fast_exp(slope * fast_log(over > 1 ? over : 1.0)); }
    for (auto& c : x) for (size_t i = 0; i < gain.size(); ++i) { c[i] *= gain[i]; loudest = std::max(loudest, std::fabs(c[i])); }
    if (parts) for (auto& part : *parts) for (auto& c : part) for (size_t i = 0; i < gain.size(); ++i) c[i] *= gain[i];
    // The first shock is too fast for the compressor, so a final soft clip brings it down to the level of the body.
    // Without this one spike sets the peak level and the rest of the shot sounds small.
    const double finish = std::pow(10, r.finish_db / 20) / loudest;
    loudest = std::tanh(finish * loudest);
    const size_t n = x[0].size(), fade = std::min(n, size_t(0.4 * kRate));
    auto clip = [&](Signal& c) {
#pragma omp simd
        for (size_t i = 0; i < n; ++i) c[i] = fast_tanh(finish * c[i]) * (0.89 / loudest);
        for (size_t i = n - fade; i < n; ++i) c[i] *= 0.5 - 0.5 * std::cos(kPi * double(n - i) / fade);
    };
    for (auto& c : x) clip(c);
    if (parts) for (auto& part : *parts) for (auto& c : part) clip(c);
    if (chain) { chain->drive = drive; chain->finish = finish; chain->level = 0.89 / loudest; chain->gain = std::move(gain); }
}

// ---------------------------------------------------------------- output

void write_wav(const std::filesystem::path& path, const std::vector<const Signal*>& channels) {
    std::ofstream f(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    const uint32_t n = channels[0]->size(), c = channels.size(), bytes = n * c * 4;
    f.write("RIFF", 4); u32(36 + bytes); f.write("WAVEfmt ", 8); u32(16); u16(3); u16(c);
    u32(uint32_t(kRate)); u32(uint32_t(kRate) * c * 4); u16(c * 4); u16(32); f.write("data", 4); u32(bytes);
    for (uint32_t i = 0; i < n; ++i)
        for (auto* ch : channels) { const float v = float((*ch)[i]); f.write(reinterpret_cast<const char*>(&v), 4); }
}

Signal normalized(Signal x) {
    double peak = 1e-12;
    for (double v : x) peak = std::max(peak, std::fabs(v));
    for (double& v : x) v /= peak;
    return x;
}

// Cut the travel time, leaving 5 ms before the first arrival.
void trim_start(std::array<Signal, 2>& x) {
    double peak = 0;
    for (auto& c : x) for (double v : c) peak = std::max(peak, std::fabs(v));
    size_t first = x[0].size();
    for (auto& c : x) for (size_t i = 0; i < first; ++i) if (std::fabs(c[i]) > 0.02 * peak) { first = i; break; }
    const size_t cut = first > size_t(0.005 * kRate) ? first - size_t(0.005 * kRate) : 0;
    for (auto& c : x) c.erase(c.begin(), c.begin() + cut);
}

std::mutex print_mutex;

double peak_of(const Signal& s) {
    double p = 0;
    for (double v : s) p = std::max(p, std::fabs(v));
    return p;
}

void add_at(Signal& to, const Signal& from, size_t at, double gain = 1) {
    if (to.size() < at + from.size()) to.resize(at + from.size(), 0.0);
    for (size_t i = 0; i < from.size(); ++i) to[at + i] += gain * from[i];
}

// One simulated round. Every seed gives a slightly different charge, burn rate, jet and action.
struct Shot { Takes takes, jets; Signal blast, jet, action; Exit exit; Flow flow; };

// Where the blast reaches the 1 m probe, so the jet can be lined up just behind the shock.
size_t onset_of(const Signal& blast) {
    size_t onset = 0;
    while (blast[onset] < 0.1 * peak_of(blast)) ++onset;
    return onset > 4 ? onset - 4 : 0;
}

// Blast and jet together, the blast stretched in time.
Signal join(const Signal& blast, size_t onset, const Signal& noise, double stretch) {
    Signal out(noise.size(), 0.0);
    for (size_t i = 0; i < noise.size(); ++i) {
        const double at = onset + i / stretch;
        const size_t j = size_t(at);
        if (j + 1 < blast.size()) out[i] = blast[j] + (at - j) * (blast[j + 1] - blast[j]);
        out[i] += i > 6 ? noise[i - 6] : 0;
    }
    return out;
}

// `alike`: most of the gas noise is the gun's own, so that its shots sound like one gun. Without it every shot is all new.
// `voice` picks the noise. Left at zero it comes from the gun's name, but differently with every standard library.
Shot fire(const Gun& g, double A, double nominal_burn, uint32_t seed, bool quick = false, bool alike = false, uint32_t voice = 0) {
    const bool portable = voice != 0;
    if (!portable) voice = uint32_t(std::hash<std::string>{}(g.name));
    Rng rng(seed * 7919 + voice);
    const double burn = nominal_burn * (seed == 1 ? 1 : 1 + 0.015 * gaussian(rng));
    Gun loaded = g;
    if (seed != 1) loaded.charge *= 1 + 0.01 * gaussian(rng);
    Shot s;
    s.exit = interior(loaded, A, burn);
    const Flow flow = blast_flow(g, A, s.exit, 0.002, 0.030, quick);
    s.blast = decimate(flow.pressure_1m);
    Rng own(voice + 77);
    auto jet = [&, count = 0u]() mutable {
        // One pulse more or less must not shift the numbers of every jet after it, or two compilers would disagree.
        if (portable) { rng.seed(seed * 7919 + voice + ++count * 65537); own.seed(voice + count * 65537); }
        Signal fresh = decimate(jet_noise(flow, A, rng));
        if (!alike) return fresh;
        Signal same = decimate(jet_noise(flow, A, own));
        for (size_t i = 0; i < same.size(); ++i) same[i] = kOwn * same[i] + kNew * fresh[i];
        return same;
    };
    s.jet = jet();
    if (!quick) s.action = action_sound(g, rng);  // live guns have no bolt
    const size_t onset = onset_of(s.blast);
    constexpr std::array<double, kTakes> stretch = {1.0, 0.82, 1.17, 1.38};  // measured blast length varies this much with angle
    for (int k = 0; k < kTakes; ++k) {
        const Signal noise = k ? jet() : s.jet;
        s.takes[k] = join(s.blast, onset, noise, stretch[k]);
        s.jets[k] = noise;
    }
    s.flow = flow;
    return s;
}

struct Round { const Shot* shot; size_t start; };

constexpr int kBurstRounds = 10;

// Energy above 250 Hz between two times, per channel: bass carries energy but little loudness, so measure without it.
double heard_level(const std::array<Signal, 2>& x, double from, double to) {
    double energy = 0;
    const size_t begin = size_t(from * kRate), end = size_t(to * kRate);
    for (auto& c : x) {
        const Signal heard = filtered(c, true, 250);
        for (size_t i = begin; i < end && i < c.size(); ++i) energy += heard[i] * heard[i];
    }
    return std::sqrt(energy / (2.0 * (end - begin)));
}

void round_off_peaks(std::array<Signal, 2>& x, double gain) {
    for (auto& c : x) for (double& v : c) {
        const double y = v * gain, m = std::fabs(y);
        v = m < 0.6 ? y : std::copysign(0.6 + 0.38 * std::tanh((m - 0.6) / 0.38), y);
    }
}

// The gun's own tone, for after the overload.
Signal toned(Signal x, const Character& c) {
    x = shelf(shelf(std::move(x), false, c.low_hz, c.low_db), true, c.high_hz, c.high_db);
    return peaking(peaking(std::move(x), c.tone_hz, c.tone_db, c.tone_q), c.voice_hz, c.voice_db, c.tone_q);
}

void finish_game(std::array<Signal, 2>& mix, const Character& c, const std::vector<Round>& rounds, Parts* parts = nullptr, Chain* chain = nullptr) {
    record(mix, kGameRecorder, 0, c.drive_db, parts, chain);
    // Extra punch at the start of every round.
    const double boost = std::pow(10, c.attack_db / 20) - 1;
    Signal punch(mix[0].size(), 1.0);
    for (const Round& r : rounds)
        for (size_t i = 0; i < size_t(0.05 * kRate); ++i)
            if (const size_t at = r.start + size_t(0.004 * kRate) + i; at < punch.size()) punch[at] += boost * std::exp(-double(i) / (0.007 * kRate));
    auto apply = [&](std::array<Signal, 2>& x) { for (auto& ear : x) { for (size_t i = 0; i < punch.size(); ++i) ear[i] *= punch[i]; ear = toned(std::move(ear), c); } };
    apply(mix);
    // Set the gun's place in the order of power. Peaks that no longer fit are rounded off.
    const double gain = std::pow(10, c.loudness_db / 20) / heard_level(mix, 0.005, 0.405);
    round_off_peaks(mix, gain);
    if (parts) for (auto& part : *parts) { apply(part); round_off_peaks(part, gain); }
    if (chain) { chain->loudness = gain; chain->punch = std::move(punch); }
}

// Cut the silence at the end, and fade so the engine never hears a step.
void trim_end(std::array<Signal, 2>& x) {
    const double floor = 0.0003 * std::max(peak_of(x[0]), peak_of(x[1]));
    size_t end = std::max(x[0].size(), x[1].size());
    for (auto& c : x) c.resize(end, 0.0);
    while (end > 1 && std::fabs(x[0][end - 1]) < floor && std::fabs(x[1][end - 1]) < floor) --end;
    const size_t fade = std::min(end / 8, size_t(0.03 * kRate));
    for (auto& c : x) { c.resize(end); for (size_t i = 0; i < fade; ++i) c[end - 1 - i] *= double(i) / fade; }
}

constexpr double kPartLevel = 0.65;  // headroom: shot and tail together must not pass full scale in a mixer without a limiter

// Split a gun into parts for an engine that adds distance, direction and echoes itself.
void export_parts(const Gun& g, const std::vector<Shot>& shots, int variants, const std::vector<std::string>& envs, const Character* character, double extra_db, const std::filesystem::path& out) {
    std::filesystem::create_directories(out);
    const Vec muzzle{0, 0, 1.5}, ear = kPositions[0].ear;
    const double direct = length(ear - muzzle) / kSound;
    // Finish the whole sound in one place, split into the direct shot and everything that comes back.
    struct Place { Room first, echoes; };
    auto visit = [&](const std::string& env) {
        Rng rng(1234);
        Impulses echoes = impulses(environment(env, muzzle, ear, true, g.brake, rng));
        if (character) shape_tail(echoes, direct, character->tail_db, character->tail_seconds);
        Impulses first = echoes;
        for (int k = 0; k < kTakes; ++k) for (int side = 0; side < 2; ++side)
            for (size_t i = 0; i < first[k][side].size(); ++i) {
                const double keep = std::clamp((direct + 0.002 - i / kRate) / 0.0005, 0.0, 1.0);
                first[k][side][i] *= keep;
                echoes[k][side][i] *= 1 - keep;
            }
        return Place{Room(std::move(first)), Room(std::move(echoes))};
    };
    auto split = [&](const Shot& s, Place& at) {
        Parts parts{at.first.place(s.takes), at.echoes.place(s.takes)};
        size_t length = 0;
        for (auto& part : parts) for (auto& c : part) length = std::max(length, c.size());
        for (auto& part : parts) for (auto& c : part) c.resize(length, 0.0);
        std::array<Signal, 2> whole = parts[0];
        for (int side = 0; side < 2; ++side) add_at(whole[side], parts[1][side], 0);
        trim_start(whole);
        for (auto& part : parts) for (auto& c : part) c.erase(c.begin(), c.begin() + (length - whole[0].size()));
        if (character) finish_game(whole, *character, {{&s, 0}}, &parts); else record(whole, kRecorders[1], extra_db, 0, &parts);
        return parts;
    };
    Place field = visit("field");
    double reference = 0;
    for (int i = 0; i < variants; ++i) {
        auto shot = split(shots[i], field)[0];
        if (!i) reference = heard_level(shot, 0.005, 0.025);
        trim_end(shot);
        for (double& v : shot[0]) v *= kPartLevel;
        write_wav(out / ("shot_" + std::to_string(i + 1) + ".wav"), {&shot[0]});
    }
    for (const auto& env : envs) {
        if (env == "dry") continue;
        std::optional<Place> other;
        if (env != "field") other = visit(env);
        Parts parts = split(shots[0], other ? *other : field);
        const double gain = reference / heard_level(parts[0], 0.005, 0.025);  // the same shot file serves every place
        for (auto& c : parts[1]) for (double& v : c) v *= gain * kPartLevel;
        trim_end(parts[1]);
        write_wav(out / ("tail_" + env + ".wav"), {&parts[1][0], &parts[1][1]});
    }
    const Crack c = crack(g, shots[0].exit.velocity, muzzle, {60, 10, 1.5});
    if (c.audible) {
        std::array<Signal, 2> pulse = {c.pulse, c.pulse};
        trim_start(pulse);
        round_off_peaks(pulse, kPartLevel / peak_of(pulse[0]));
        trim_end(pulse);
        write_wav(out / "crack.wav", {&pulse[0]});
    }
    std::lock_guard lock(print_mutex);
    printf("%-12s emitter: minDistance %3.0f  rearVolume %.2f  crack %s, bullet %.0f m/s\n", g.name.c_str(), std::max(20.0, 100 * std::pow(10, extra_db / 20) * std::min(1.0, peak_of(shots[0].blast) / kReferenceBlast)),
           directivity(180, g.brake) / directivity(0, g.brake), c.audible ? "yes" : "no", shots[0].exit.velocity);
}

// ---------------------------------------------------------------- live playback

// For playing guns inside a game. Everything slow happens once when a gun or a place loads. After that the audio thread
// asks for one block at a time, and nothing here allocates, locks or waits.
constexpr int kBlock = 512;
// The recorder's final settings, the same for every gun: what it arrives at for the .308 in an open field.
constexpr float kLiveFinish = 6.78540945f, kLiveLoudness = 0.66419214f;

// The echo of one place, shared by every gun. The first 0.17 s runs in short pieces so it answers at once; the rest runs
// in long pieces, which is far cheaper, with the work of each spread over eight blocks. It has two inputs: one rings as
// long as the place does, the other dies away sooner, for smaller guns.
class LiveEcho {
public:
    static constexpr double kShortEcho = 2.6;  // seconds to fall 60 dB, on top of the place's own fading
    LiveEcho() : head_(kBlock, 16), tail_(8 * kBlock, 1) {}
    // Turns a traced place into spectra. Runs on a background thread, into a LiveEcho that is not playing yet.
    void build(const Response& r) {
        const size_t n = r.trains[0][0].size();
        for (auto& take : ir_) for (auto& ear : take) ear.assign(n, 0.f);
        const float trunk = std::exp(-2 * kPi * 450 / kRate), branch = std::exp(-2 * kPi * 1800 / kRate);
        const Biquad soft = Biquad::make(false, 1800, kRate);
        const float b0 = soft.b0, b1 = soft.b1, b2 = soft.b2, a1 = soft.a1, a2 = soft.a2;
        for (int take = 0; take < 2; ++take) {
            const auto &w = r.trains[take], &x = r.trains[take + 2];
            float lt[4]{}, lb[4]{}, z1[2]{}, z2[2]{};
            float *left = ir_[take][0].data(), *right = ir_[take][1].data();
            for (size_t i = 0; i < n; ++i) {
                float sum[4];
#pragma omp simd
                for (int c = 0; c < 4; ++c) {
                    const float t = w[Trunk][i][c] + x[Trunk][i][c], b = w[Branch][i][c] + x[Branch][i][c];
                    lt[c] = trunk * lt[c] + (1 - trunk) * t + 1e-20f; lb[c] = branch * lb[c] + (1 - branch) * b + 1e-20f;
                    sum[c] = w[Wall][i][c] + x[Wall][i][c] + t - lt[c] + b - lb[c];
                }
                for (int e = 0; e < 2; ++e) { const float in = sum[2 + e], out = b0 * in + z1[e]; z1[e] = b1 * in - a1 * out + z2[e]; z2[e] = b2 * in - a2 * out; sum[e] += out; }
                left[i] = sum[0]; right[i] = sum[1];
            }
        }
        // Later echoes are lifted a little, as in the finished sounds, and the second input dies away sooner.
        for (int in = 0; in < 2; ++in) {
            const float step = in ? std::exp(-6.9 / (kShortEcho * kRate)) : 1, lift = std::pow(10, (in ? 3 : 7) / 20.0);
            const int from = int(0.02 * kRate), rise = int(0.04 * kRate);
            for (auto& ear : ir_[in]) {
                float fall = 1;
                for (size_t i = 0; i < n; ++i) {
                    const float x = ear[i] * fall * (1 + (lift - 1) * std::clamp((int(i) - from) / float(rise), 0.f, 1.f));
                    ear[i] = std::fabs(x) < 1e-15f ? 0.f : x;  // silent, but such small numbers slow the processor down a lot
                    fall *= step;
                }
            }
        }
        head_.load(ir_, 0, 16, false);
        const int parts = int((n - 16 * kBlock + 8 * kBlock - 1) / (8 * kBlock));
        tail_.load(ir_, 16 * kBlock, parts, true);
        std::fill(in_[0].begin(), in_[0].end(), 0.f); std::fill(in_[1].begin(), in_[1].end(), 0.f);
        step_ = 0; quiet_ = {kSilent, kSilent};
        length_ = int(n / kBlock) + 24;
    }
    // Forgets what is still ringing.
    void clear() { head_.clear(); tail_.clear(); for (auto& v : in_) std::fill(v.begin(), v.end(), 0.f); step_ = 0; quiet_ = {kSilent, kSilent}; }
    void play(const float* a, const float* b, float* left, float* right) {
        // Once nothing has gone into an input for as long as the echo rings, there is nothing to work out for it.
        const bool idle = quiet_[0] > length_ && quiet_[1] > length_;
        for (int in = 0; in < 2; ++in) {
            const float* x = in ? b : a;
            float loud = 0;
#pragma omp simd reduction(max : loud)
            for (int i = 0; i < kBlock; ++i) { const float m = std::fabs(x[i]); loud = loud > m ? loud : m; }
            if (loud > 0) quiet_[in] = 0; else if (quiet_[in] <= length_) ++quiet_[in];
        }
        const std::array<bool, 2> on{quiet_[0] <= length_, quiet_[1] <= length_};
        if (!on[0] && !on[1]) { std::fill(left, left + kBlock, 0.f); std::fill(right, right + kBlock, 0.f); return; }
        if (idle) { const auto kept = quiet_; clear(); quiet_ = kept; }
        head_.push(a, b); head_.sum(0, head_.parts, on); head_.finish();
        const float *l = head_.out[0].data() + kBlock, *r = head_.out[1].data() + kBlock;
        const float *tl = tail_.ready[0].data() + step_ * kBlock, *tr = tail_.ready[1].data() + step_ * kBlock;
        for (int i = 0; i < kBlock; ++i) { left[i] = l[i] + tl[i]; right[i] = r[i] + tr[i]; }
        // One eighth of the long pieces' work.
        if (step_ == 0) tail_.push(in_[0].data(), in_[1].data());
        else if (step_ < 7) tail_.sum((step_ - 1) * tail_.parts / 6, step_ * tail_.parts / 6, on);
        else {
            tail_.finish();
            for (int e = 0; e < 2; ++e) std::copy(tail_.out[e].begin() + 8 * kBlock, tail_.out[e].end(), tail_.ready[e].begin());
        }
        std::copy(a, a + kBlock, (step_ ? in_[0] : next_[0]).begin() + step_ * kBlock * (step_ ? 1 : 0));
        std::copy(b, b + kBlock, (step_ ? in_[1] : next_[1]).begin() + step_ * kBlock * (step_ ? 1 : 0));
        if (step_ == 0) for (int e = 0; e < 2; ++e) std::copy(next_[e].begin(), next_[e].end(), in_[e].begin());
        step_ = (step_ + 1) % 8;
    }
    size_t bytes() const { return head_.bytes() + tail_.bytes(); }

private:
    // Convolution in equal pieces of `size` samples (overlap-save). Both takes share a transform, and so do both ears.
    struct Pieces {
        Pieces(int size, int reserve) : size(size), bins(size + 1), fft(2 * size), re(2 * size), im(2 * size), parts(reserve) {
            for (auto& o : out) o.assign(2 * size, 0.f);
            for (auto& o : ready) o.assign(size, 0.f);
            for (auto& o : old) o.assign(size, 0.f);
            for (auto& o : acc) o.assign(bins, 0.f);
        }
        void load(const std::array<std::array<std::vector<float>, 2>, 2>& ir, size_t from, int count, bool blend) {
            parts = count; at = 0;
            for (auto& v : room) v.assign(size_t(parts) * bins, 0.f);
            for (auto& v : past) v.assign(size_t(parts) * bins, 0.f);
            clear();
            // Air takes more treble the longer a sound has travelled.
            std::vector<float> loss(bins), g0(bins), g1(bins);
            for (int k = 0; k < bins; ++k) { const float khz = k * kRate / (2 * size) / 1000; loss[k] = -(0.004f * khz + 0.00115f * khz * khz) * 0.1151293f; }
            auto air = [&](std::vector<float>& g, double sample) {
                const float metres = sample / kRate * kSound;
                for (int k = 0; k < bins; ++k) { const float e = loss[k] * metres; g[k] = fast_exp(e > -30.f ? e : -30.f) / (2 * size); }
            };
            for (int p = 0; p < parts; ++p) {
                const size_t start = from + size_t(p) * size;
                if (blend) { air(g0, start); air(g1, start + size); } else air(g0, start + size / 2);
                for (int take = 0; take < 2; ++take)
                    for (int half = 0; half < (blend ? 2 : 1); ++half) {  // long pieces fade from the air at their start to the air at their end
                        std::fill(re.begin(), re.end(), 0.f); std::fill(im.begin(), im.end(), 0.f);
                        const int n = int(std::min<size_t>(size, ir[take][0].size() - std::min(start, ir[take][0].size())));
                        for (int i = 0; i < n; ++i) {
                            const float u = !blend ? 1.f : half ? float(i) / size : 1 - float(i) / size;
                            re[i] = u * ir[take][0][start + i]; im[i] = u * ir[take][1][start + i];
                        }
                        fft(re, im);
                        float *lr = room[4 * take].data() + size_t(p) * bins, *li = room[4 * take + 1].data() + size_t(p) * bins, *rr = room[4 * take + 2].data() + size_t(p) * bins, *ri = room[4 * take + 3].data() + size_t(p) * bins;
                        const float* g = half ? g1.data() : g0.data();
                        for (int k = 0; k < bins; ++k) {
                            const int m = k ? 2 * size - k : 0;
                            lr[k] += g[k] * 0.5f * (re[k] + re[m]); li[k] += g[k] * 0.5f * (im[k] - im[m]);
                            rr[k] += g[k] * 0.5f * (im[k] + im[m]); ri[k] += g[k] * 0.5f * (re[m] - re[k]);
                        }
                    }
            }
            // Numbers this small are silent, but slow the processor down a lot.
            float most = 0;
            for (auto& v : room) for (float& x : v) { x = std::fabs(x) < 1e-12f ? 0.f : x; most = std::max(most, std::fabs(x)); }
            // Air has taken the treble of later pieces, so they stop at the highest pitch that is left (120 dB down).
            top.assign(parts, 0);
            for (int p = 0; p < parts; ++p)
                for (auto& v : room) for (int k = top[p]; k < bins; ++k) if (std::fabs(v[size_t(p) * bins + k]) > most * 1e-6f) top[p] = k + 1;
        }
        void clear() {
            at = 0;
            for (auto& v : past) std::fill(v.begin(), v.end(), 0.f);
            for (auto* v : {&out, &ready, &old}) for (auto& o : *v) std::fill(o.begin(), o.end(), 0.f);
            for (auto& o : acc) std::fill(o.begin(), o.end(), 0.f);
        }
        void push(const float* a, const float* b) {
            std::copy(old[0].begin(), old[0].end(), re.begin()); std::copy(old[1].begin(), old[1].end(), im.begin());
            std::copy(a, a + size, re.begin() + size); std::copy(b, b + size, im.begin() + size);
            std::copy(a, a + size, old[0].begin()); std::copy(b, b + size, old[1].begin());
            fft(re, im);
            at = (at + parts - 1) % parts;
            float *ar = past[0].data() + size_t(at) * bins, *ai = past[1].data() + size_t(at) * bins, *br = past[2].data() + size_t(at) * bins, *bi = past[3].data() + size_t(at) * bins;
            for (int k = 0; k < bins; ++k) {
                const int m = k ? 2 * size - k : 0;
                ar[k] = 0.5f * (re[k] + re[m]); ai[k] = 0.5f * (im[k] - im[m]); br[k] = 0.5f * (im[k] + im[m]); bi[k] = 0.5f * (re[m] - re[k]);
            }
            for (auto& o : acc) std::fill(o.begin(), o.end(), 0.f);
        }
        void sum(int first, int last, const std::array<bool, 2>& on) {
            float *__restrict a = acc[0].data(), *__restrict b = acc[1].data(), *__restrict c = acc[2].data(), *__restrict d = acc[3].data();
            for (int p = first; p < last; ++p) {
                const size_t h = size_t(p) * bins, x = size_t((at + p) % parts) * bins;
                const int n = top[p], one = on[0] ? 0 : 1;
                const float *__restrict xr = past[2 * one].data() + x, *__restrict xi = past[2 * one + 1].data() + x;
                const float *__restrict lr = room[4 * one].data() + h, *__restrict li = room[4 * one + 1].data() + h, *__restrict rr = room[4 * one + 2].data() + h, *__restrict ri = room[4 * one + 3].data() + h;
                if (on[0] && on[1]) {
                    const float *__restrict yr = past[2].data() + x, *__restrict yi = past[3].data() + x;
                    const float *__restrict sr = room[4].data() + h, *__restrict si = room[5].data() + h, *__restrict tr = room[6].data() + h, *__restrict ti = room[7].data() + h;
#pragma omp simd
                    for (int k = 0; k < n; ++k) {
                        a[k] += xr[k] * lr[k] - xi[k] * li[k] + yr[k] * sr[k] - yi[k] * si[k];
                        b[k] += xr[k] * li[k] + xi[k] * lr[k] + yr[k] * si[k] + yi[k] * sr[k];
                        c[k] += xr[k] * rr[k] - xi[k] * ri[k] + yr[k] * tr[k] - yi[k] * ti[k];
                        d[k] += xr[k] * ri[k] + xi[k] * rr[k] + yr[k] * ti[k] + yi[k] * tr[k];
                    }
                } else {
#pragma omp simd
                    for (int k = 0; k < n; ++k) {
                        a[k] += xr[k] * lr[k] - xi[k] * li[k]; b[k] += xr[k] * li[k] + xi[k] * lr[k];
                        c[k] += xr[k] * rr[k] - xi[k] * ri[k]; d[k] += xr[k] * ri[k] + xi[k] * rr[k];
                    }
                }
            }
        }
        void finish() {
            for (int k = 0; k < bins; ++k) {
                out[0][k] = acc[0][k] - acc[3][k]; out[1][k] = acc[1][k] + acc[2][k];
                if (k && k < size) { out[0][2 * size - k] = acc[0][k] + acc[3][k]; out[1][2 * size - k] = acc[2][k] - acc[1][k]; }
            }
            fft(out[1], out[0]);
        }
        size_t bytes() const { return (room[0].size() * 8 + past[0].size() * 4) * 4; }
        int size, bins;
        Fft fft;
        std::vector<float> re, im;
        std::array<std::vector<float>, 8> room;  // [take: left re, left im, right re, right im]
        std::vector<int> top;  // per piece: bins above this are silent
        std::array<std::vector<float>, 4> past, acc;
        std::array<std::vector<float>, 2> out, ready, old;
        int parts, at = 0;
    };
    std::array<std::array<std::vector<float>, 2>, 2> ir_;  // [take][ear]
    Pieces head_, tail_;
    std::array<std::vector<float>, 2> in_{std::vector<float>(8 * kBlock), std::vector<float>(8 * kBlock)}, next_{std::vector<float>(kBlock), std::vector<float>(kBlock)};
    int step_ = 0;
    static constexpr int kSilent = 1 << 30;
    std::array<int, 2> quiet_{kSilent, kSilent};  // blocks since something went into each input
    int length_ = 0;                              // blocks the echo rings for
};

// Where every gun is prepared: an open field, heard close to the gun. Made once and shared, also between threads.
class LiveStage {
public:
    double direct = length(kPositions[0].ear - kMuzzle) / kSound;
    LiveEcho echo;
    LiveStage() {
        Scene scene = field(0);
        scene.move(kMuzzle, kPositions[0].ear);
        echo.build(scene.response());
    }
    // The field around a gun with this much muzzle brake, which decides how much goes sideways.
    const Impulses& around(double brake) const {
        const std::lock_guard lock(making_);
        auto& made = fields_[brake];
        if (!made) {
            Scene scene = field(brake);
            Response heard = scene.take();
            // Only about the first second is ever looked at.
            for (auto& take : heard.trains) for (auto& size : take) size.resize(size_t(0.9 * kRate));
            made = std::make_unique<Impulses>(impulses(heard));
        }
        return *made;
    }

private:
    static constexpr Vec kMuzzle{0, 0, 1.5};
    static Scene field(double brake) { Rng rng(1234); return scenery("field", kMuzzle, kPositions[0].ear, true, brake, rng); }
    mutable std::mutex making_;
    mutable std::map<double, std::unique_ptr<Impulses>> fields_;
};

// A gun ready to fire: what every shot shares, and a few examples of what differs between shots.
struct LiveGun {
    static constexpr int kRough = 4;
    std::vector<float> steady;  // what every shot shares, finished
    std::vector<float> echo;    // what goes into the echo
    std::array<std::vector<float>, kRough> rough;  // what differs, added on top
    float send = 1;      // into the echo
    bool rings = false;  // into the long echo of the big guns, or the short one

    LiveGun() = default;
    LiveGun(const Gun& g, const Character& c, uint32_t seed, const LiveStage& stage) {
        rings = c.tail_seconds == 0;
        const double A = kPi / 4 * g.bore * g.bore * 0.98;
        const Shot shot = fire(g, A, solve_burn(g, A, true), seed, true, true);
        const size_t onset = onset_of(shot.blast);
        Rng rng(seed * 104729 + 12), own(seed * 104729 + 11);
        Shot ready = shot;
        add_character(ready.takes, ready.jets, c, own, rng);
        // Finish a whole shot in an open field, and keep what the recorder did.
        Impulses scene = stage.around(g.brake);
        const double direct = stage.direct;
        shape_tail(scene, direct, c.tail_db, c.tail_seconds);
        double near = 0, lag = 0;
        for (size_t i = 0; i < size_t((direct + 0.001) * kRate); ++i) { near += scene[0][0][i]; lag += i * scene[0][0][i]; }
        lag /= near;
        // The first moments are the shot itself, short enough to work out directly. The rest is the echo.
        const size_t split = size_t((direct + 0.002) * kRate);
        std::array<std::array<std::vector<double>, 2>, kTakes> first;
        for (int k = 0; k < kTakes; ++k) for (int ear = 0; ear < 2; ++ear) {
            auto& side = scene[k][ear];
            first[k][ear].assign(side.begin(), side.begin() + split);
            std::fill(side.begin(), side.begin() + split, 0.0);
        }
        Parts parts{Room(std::move(scene)).place(ready.takes)};
        auto whole = parts[0];
        double least = 0;  // 100 dB below the direct sound
        for (auto& take : first) for (auto& side : take) least = std::max(least, 1e-5 * peak_of(side));
        for (int k = 0; k < kTakes; ++k) for (int ear = 0; ear < 2; ++ear)
            for (size_t i = 0; i < split; ++i) {
                const double much = first[k][ear][i];
                if (std::fabs(much) < least) continue;
                const double* __restrict from = ready.takes[k].data();
                double* __restrict to = whole[ear].data() + i;
                const size_t n = ready.takes[k].size();
#pragma omp simd
                for (size_t t = 0; t < n; ++t) to[t] += much * from[t];
            }
        Chain chain;
        finish_game(whole, c, {{&ready, size_t(lag)}}, &parts, &chain);
        tail_level = kPartLevel * heard_level(parts[0], 0.15 + lag / kRate, 1.0 + lag / kRate);

        // A few examples of the same shot, each finished the way the whole one was. Only the new part of their noise differs.
        const size_t n = std::min(ready.takes[0].size(), chain.gain.size() - size_t(lag));
        const double drive = chain.drive * near, rest = std::tanh(0.12);
        std::vector<Signal> shots;
        Signal raw(n, 0.0);
        Rng same(uint32_t(std::hash<std::string>{}(g.name)) + 77);
        const Signal gas = decimate(jet_noise(shot.flow, A, same));
        for (int k = 0; k < kRough; ++k) {
            Signal noise = decimate(jet_noise(shot.flow, A, rng));
            for (size_t i = 0; i < noise.size(); ++i) noise[i] = kOwn * gas[i] + kNew * noise[i];
            Takes takes, jets;
            takes[0] = join(shot.blast, onset, noise, 1); jets[0] = std::move(noise);
            Rng own_again(seed * 104729 + 11);
            add_character(takes, jets, c, own_again, rng, 1);
            Signal x = filtered(std::move(takes[0]), true, kGameRecorder.high_pass);
            x.resize(n, 0.0);
            for (size_t i = 0; i < n; ++i) { raw[i] += drive * x[i] / kRough; x[i] = fast_tanh(drive * x[i] + 0.12) - rest; }
            x = filtered(std::move(x), false, kGameRecorder.low_pass);
            for (size_t i = 0; i < n; ++i) x[i] = fast_tanh(chain.finish * chain.gain[i + size_t(lag)] * x[i]) * chain.level * chain.punch[i + size_t(lag)];
            x = toned(std::move(x), c);
            for (double& v : x) {
                const double y = v * chain.loudness, m = std::fabs(y);
                v = kPartLevel * (m < 0.6 ? y : std::copysign(0.6 + 0.38 * std::tanh((m - 0.6) / 0.38), y));
            }
            shots.push_back(std::move(x));
        }
        raw = toned(std::move(raw), c);
        steady.resize(n); echo.assign(raw.begin(), raw.end());
        for (auto& v : rough) v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double mean = 0;
            for (auto& x : shots) mean += x[i] / kRough;
            steady[i] = float(mean);
            for (int k = 0; k < kRough; ++k) rough[k][i] = float(shots[k][i] - mean);
        }
        // End where nothing is left to hear, with a short fade.
        size_t end = n;
        const double least_echo = 1e-3 * *std::max_element(echo.begin(), echo.end());
        while (end > 4096 && std::fabs(steady[end - 1]) < 0.0005f && std::fabs(echo[end - 1]) < least_echo) --end;
        end = end / kBlock * kBlock;
        for (auto* v : all()) {
            v->resize(end);
            for (size_t i = 0; i < 2048; ++i) (*v)[end - 1 - i] *= float(i) / 2048;
        }
    }
    double tail_level = 0;  // what the echo should reach, for setting `send`
    // Every part, in the order it is saved.
    std::array<const std::vector<float>*, 2 + kRough> all() const { std::array<const std::vector<float>*, 2 + kRough> v{&steady, &echo}; for (int k = 0; k < kRough; ++k) v[2 + k] = &rough[k]; return v; }
    std::array<std::vector<float>*, 2 + kRough> all() { std::array<std::vector<float>*, 2 + kRough> v{&steady, &echo}; for (int k = 0; k < kRough; ++k) v[2 + k] = &rough[k]; return v; }
    size_t bytes() const { return steady.size() * 4 * (2 + kRough); }

    // A prepared gun as a file, so a game never has to simulate it. Little-endian, like every PC and console now.
    bool save(const std::filesystem::path& path) const {
        std::ofstream out(path, std::ios::binary);
        const Header h{kMagic, uint32_t(steady.size()), send, uint32_t(rings)};
        out.write(reinterpret_cast<const char*>(&h), sizeof h);
        auto put = [&](const std::vector<float>& v) { out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4)); };
        for (auto* v : all()) put(*v);
        return bool(out.flush());
    }
    // Nothing if the file is missing, damaged or from another version.
    static std::optional<LiveGun> load(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        Header h{};
        std::error_code bad;
        const auto size = std::filesystem::file_size(path, bad);
        if (bad || !in.read(reinterpret_cast<char*>(&h), sizeof h) || h.magic != kMagic || h.length == 0 || h.length % kBlock) return std::nullopt;
        if (size != sizeof h + uint64_t(h.length) * 4 * (2 + kRough)) return std::nullopt;
        LiveGun gun;
        gun.send = h.send; gun.rings = h.rings != 0;
        for (auto* v : gun.all()) { v->resize(h.length); in.read(reinterpret_cast<char*>(v->data()), std::streamsize(h.length) * 4); }
        return in ? std::optional(std::move(gun)) : std::nullopt;
    }

private:
    struct Header { uint32_t magic, length; float send; uint32_t rings; };
    static constexpr uint32_t kMagic = 0x324e4c47;  // "GLN2"
};

// The recorder's treble loss as a short sum instead of feedback, so many samples can be worked out at once. What it leaves
// off is 100 dB down.
class LiveSoften {
public:
    static constexpr int kTaps = 16;
    LiveSoften() { before_.fill(0.f); }
    void operator()(float* __restrict x, int n = kBlock) {  // n: at least kTaps
        static const std::array<float, kTaps> taps = [] {
            Biquad b = Biquad::make(false, kGameRecorder.low_pass, kRate);
            std::array<float, kTaps> t;
            for (int k = 0; k < kTaps; ++k) t[k] = float(b(k == 0 ? 1.0 : 0.0));
            return t;
        }();
        std::array<float, kBlock + kTaps> in;
        std::copy(before_.begin(), before_.end(), in.begin()); std::copy(x, x + n, in.begin() + kTaps);
        std::copy(x + n - kTaps, x + n, before_.begin());
        const float *__restrict from = in.data() + kTaps, *__restrict h = taps.data();
#pragma omp simd
        for (int i = 0; i < n; ++i) {
            float sum = 0;
            for (int k = 0; k < kTaps; ++k) sum += h[k] * from[i - k];
            x[i] = sum;
        }
    }

private:
    std::array<float, kTaps> before_;
};

// One shot being played. Each one blends the examples differently, so no two are the same.
class LiveShot {
public:
    // `wait` is how far into the next block the trigger was pulled, to the nearest 0.3 ms, so automatic fire stays even.
    void start(const LiveGun& gun, Rng& rng, int wait = 0) {
        gun_ = &gun; at_ = 0; wait_ = std::clamp(wait, 0, kBlock - 1) / 16 * 16;
        const int one = int(rng() % LiveGun::kRough), two = int((one + 1 + rng() % (LiveGun::kRough - 1)) % LiveGun::kRough);
        const float turn = float(0.5 * uniform(rng)) * float(kPi);
        rough_ = {gun.rough[one].data(), gun.rough[two].data()};
        loud_ = float(std::pow(10, 0.03 * (uniform(rng) - 0.5)));
        much_ = {loud_ * 1.155f * std::cos(turn), loud_ * 1.155f * std::sin(turn)};  // as much variety as in the examples
    }
    bool playing() const { return gun_; }
    // Adds to the block: the dry shot, and the shot for the long and the short echo.
    void mix(float* __restrict dry, float* __restrict echo_a, float* __restrict echo_b) {
        const int n = int(std::min<size_t>(kBlock - wait_, gun_->steady.size() - at_));
        const float *__restrict s = gun_->steady.data() + at_, *__restrict e = gun_->echo.data() + at_, *__restrict a = rough_[0] + at_, *__restrict b = rough_[1] + at_;
        float *__restrict out = dry + wait_, *__restrict echo = (gun_->rings ? echo_a : echo_b) + wait_;
        const float loud = loud_, send = loud_ * gun_->send, ma = much_[0], mb = much_[1];
#pragma omp simd
        for (int i = 0; i < n; ++i) { out[i] += loud * s[i] + ma * a[i] + mb * b[i]; echo[i] += send * e[i]; }
        wait_ = 0;
        at_ += n;
        if (at_ >= gun_->steady.size()) gun_ = nullptr;
    }

private:
    const LiveGun* gun_ = nullptr;
    size_t at_ = 0;
    int wait_ = 0;
    float loud_ = 1;
    std::array<const float*, 2> rough_{};
    std::array<float, 2> much_{};
};

// Every shot in flight, and the echo they share, through the same recorder treatment the finished files get.
class LiveMixer {
public:
    explicit LiveMixer(LiveEcho& echo) : echo_(echo) {}
    void fire(const LiveGun& gun, Rng& rng, int wait = 0) {
        for (auto& s : shots_) if (!s.playing()) { s.start(gun, rng, wait); return; }
    }
    void block(float* dry, float* left, float* right) {
        alignas(64) std::array<float, kBlock> a{}, b{};
        std::fill(dry, dry + kBlock, 0.f);
        for (auto& s : shots_) if (s.playing()) s.mix(dry, a.data(), b.data());
        echo_.play(a.data(), b.data(), left, right);
        finish(left, right, dry);
    }
    // The recorder's treatment of the echo. The dry sound holds it down while it is loud.
    void finish(float* left, float* right, const float* dry) {
        alignas(64) std::array<float, kBlock> level;
        static const float attack = std::exp(-1 / (0.0015 * kRate)), release = std::exp(-1 / (kGameRecorder.release * kRate));
        for (int e = 0; e < 2; ++e) {
            float* x = e ? right : left;
#pragma omp simd
            for (int i = 0; i < kBlock; ++i) x[i] = fast_tanh(x[i] + 0.12f) - 0.119427f;
            soften_[e](x);
        }
        float l = level_;
        for (int i = 0; i < kBlock; ++i) {
            const float in = std::max(1.5f * std::fabs(dry[i]), std::max(std::fabs(left[i]), std::fabs(right[i]))), k = in > l ? attack : release;
            l = k * l + (1 - k) * in; level[i] = l;
        }
        level_ = l + 1e-20f;
        const float per = 1 / float(kGameRecorder.threshold), slope = float(1 / kGameRecorder.ratio - 1), out = kLiveLoudness * float(kPartLevel);
#pragma omp simd
        for (int i = 0; i < kBlock; ++i) {
            const float over = level[i] * per, gain = kLiveFinish * fast_exp(slope * fast_log(over > 1.f ? over : 1.f));
            left[i] = fast_tanh(left[i] * gain) * out; right[i] = fast_tanh(right[i] * gain) * out;
        }
    }
    int playing() const { int n = 0; for (auto& s : shots_) n += s.playing(); return n; }

private:
    LiveEcho& echo_;
    std::array<LiveShot, 256> shots_;
    float level_ = 0;
    std::array<LiveSoften, 2> soften_;
};

// Plays rounds through the live path: [dry, left, right].
std::array<Signal, 3> play_live(const LiveGun& gun, LiveEcho& echo, int rounds, double interval, double seconds, uint32_t seed) {
    auto mixer = std::make_unique<LiveMixer>(echo);
    std::array<Signal, 3> out;
    Rng rng(seed);
    double next = 0;
    for (int at = 0; at < seconds * kRate; at += kBlock) {
        std::array<float, kBlock> dry, left, right;
        while (rounds && next < at + kBlock) { mixer->fire(gun, rng, int(next) - at); --rounds; next += interval * kRate; }
        mixer->block(dry.data(), left.data(), right.data());
        out[0].insert(out[0].end(), dry.begin(), dry.end()); out[1].insert(out[1].end(), left.begin(), left.end()); out[2].insert(out[2].end(), right.begin(), right.end());
    }
    return out;
}

// Sets how much of a gun goes into the echo, so its echo in an open field is as loud as in its finished sound.
void tune_echo(LiveGun& gun, LiveEcho& field) {
    // The echo itself is only ever scaled, so it is played once. Just the recorder's treatment is tried at each level.
    constexpr int kBlocks = int(kRate) / kBlock + 1;
    std::vector<float> left(kBlocks * kBlock), right(left), dry(left);
    Rng rng(1);
    LiveShot shot;
    shot.start(gun, rng);
    field.clear();
    for (int at = 0; at < int(left.size()); at += kBlock) {
        std::array<float, kBlock> a{}, b{};
        if (shot.playing()) shot.mix(&dry[at], a.data(), b.data());
        field.play(a.data(), b.data(), &left[at], &right[at]);
    }
    double low = 0.02, high = 50;
    for (int i = 0; i < 9; ++i) {
        const float send = float(std::sqrt(low * high));
        LiveMixer recorder(field);
        std::array<Signal, 2> heard;
        for (int at = 0; at < int(left.size()); at += kBlock) {
            std::array<float, kBlock> l, r;
            for (int k = 0; k < kBlock; ++k) { l[k] = send * left[at + k]; r[k] = send * right[at + k]; }
            recorder.finish(l.data(), r.data(), &dry[at]);
            heard[0].insert(heard[0].end(), l.begin(), l.end()); heard[1].insert(heard[1].end(), r.begin(), r.end());
        }
        (heard_level(heard, 0.15, 1.0) < gun.tail_level ? low : high) = send;
        gun.send = send;
    }
}

// Simulates a gun and makes it ready to fire.
LiveGun prepare(const Gun& g, const Character& c, uint32_t seed, const LiveStage& stage) {
    LiveGun gun(g, c, seed, stage);
    LiveEcho echo = stage.echo;
    tune_echo(gun, echo);
    return gun;
}

void render_gun(const Gun& g, const std::vector<std::string>& envs, const std::vector<Position>& positions, const std::filesystem::path& dir, uint32_t seed, int variants, bool game, bool parts) {
    const double A = kPi / 4 * g.bore * g.bore * 0.98;
    const double burn = solve_burn(g, A);
    const bool automatic = g.rounds_per_minute > 0;
    std::vector<Shot> shots;
    std::vector<std::future<Shot>> firing;
    for (int i = 0; i < (automatic ? std::max(4, variants) : variants); ++i) firing.push_back(std::async(std::launch::async, fire, std::cref(g), A, burn, seed + i, false, game, 0u));
    for (auto& f : firing) shots.push_back(f.get());
    const Character* character = nullptr;
    if (game) {
        for (auto& n : kCharacters) if (n.gun == g.name) character = &n.c;
        if (!character) { printf("%s has no game character yet: add it to kCharacters\n", g.name.c_str()); return; }
        for (size_t i = 0; i < shots.size(); ++i) {
            Rng own(seed * 104729 + 11), rng((seed + i) * 104729 + 12);
            add_character(shots[i].takes, shots[i].jets, *character, own, rng);
        }
    }
    const Exit& ex = shots[0].exit;
    const double blast_peak = peak_of(shots[0].blast), extra_db = std::max(0.0, 20 * std::log10(blast_peak / kReferenceBlast));
    {
        std::lock_guard lock(print_mutex);
        printf("%-12s B %6.0f  chamber %4.0f MPa  velocity %4.0f m/s  muzzle %5.1f MPa  burned %3.0f%%  blast %5.0f Pa  jet %5.0f Pa (at 1 m)\n",
               g.name.c_str(), burn, ex.peak_pressure / 1e6, ex.velocity, ex.pressure / 1e6, ex.burned * 100, blast_peak, peak_of(shots[0].jet));
    }
    if (parts) return export_parts(g, shots, variants, envs, character, extra_db, dir / g.name);
    auto suffix = [](int i) { return i ? "_v" + std::to_string(i + 1) : std::string(); };
    for (int i = 0; i < variants; ++i)
        for (auto [label, layer] : {std::pair{"blast", &shots[i].blast}, {"jet", &shots[i].jet}, {"action", &shots[i].action}}) {
            if (game && layer == &shots[i].action) continue;
            const Signal n = normalized(*layer);
            write_wav(dir / (g.name + "_dry_" + label + suffix(i) + ".wav"), {&n});
        }

    // What to render: each variant alone, then a burst that cycles through the variants with slightly uneven timing.
    std::vector<std::pair<std::string, std::vector<Round>>> strings;
    for (int i = 0; i < variants; ++i) strings.push_back({suffix(i), {{&shots[i], 0}}});
    if (automatic) {
        Rng rng(seed * 31 + 5);
        std::vector<Round> burst;
        const double interval = 60 / g.rounds_per_minute * kRate;
        double at = 0;
        for (int i = 0; i < kBurstRounds; ++i, at += interval * (1 + 0.015 * gaussian(rng))) burst.push_back({&shots[i % shots.size()], size_t(at)});
        strings.push_back({"_burst", burst});
    }

    const Vec muzzle{0, 0, 1.5};
    for (const auto& env : envs)
        for (const auto& pos : positions) {
            const bool far = pos.name == "far";
            if (env == "indoor" && far) continue;
            Rng scene_rng(1234), crack_rng(1234);  // the place stays the same between guns and shots
            Impulses scene = impulses(environment(env, muzzle, pos.ear, true, g.brake, scene_rng));
            if (game) shape_tail(scene, length(pos.ear - muzzle) / kSound, character->tail_db, character->tail_seconds);
            const Crack first = crack(g, ex.velocity, muzzle, pos.ear);
            const bool cracks = far && first.audible;
            Room room(std::move(scene));
            std::optional<Room> crack_room;
            if (cracks) crack_room = Room(impulses(environment(env, first.from, pos.ear, false, 0, crack_rng)));
            for (const auto& [name, rounds] : strings) {
                Takes takes;
                Signal action, pulses;
                for (const Round& r : rounds) {
                    for (int k = 0; k < kTakes; ++k) add_at(takes[k], r.shot->takes[k], r.start);
                    add_at(action, r.shot->action, r.start);
                    if (const Crack c = crack(g, r.shot->exit.velocity, muzzle, pos.ear); cracks && c.audible) add_at(pulses, c.pulse, r.start + size_t(c.delay * kRate));
                }
                auto mix = room.place(takes);
                // Action sounds come from just behind the muzzle and are only worth placing for close positions.
                if (!far && !game) {
                    const double r = std::max(0.7, length(pos.ear - Vec{-0.5, 0, 1.5}));
                    for (int ear = 0; ear < 2; ++ear) add_at(mix[ear], action, size_t(r / kSound * kRate) + ear * 5, 1 / r * (ear ? 0.8 : 1.0));
                }
                if (cracks) {
                    const auto extra = crack_room->place(Takes{pulses, pulses, pulses, pulses});
                    for (int ear = 0; ear < 2; ++ear) add_at(mix[ear], extra[ear], 0);
                }
                const size_t longest = std::max(mix[0].size(), mix[1].size());
                for (auto& c : mix) c.resize(longest, 0.0);
                trim_start(mix);
                if (env == "dry") for (auto& c : mix) c.resize(size_t(0.5 * kRate) + rounds.back().start);
                if (game) {
                    finish_game(mix, *character, rounds);
                    write_wav(dir / (g.name + "_" + env + "_" + pos.name + name + "_game.wav"), {&mix[0], &mix[1]});
                    continue;
                }
                for (const auto& rec : kRecorders) {
                    auto take = mix;
                    record(take, rec, extra_db);
                    write_wav(dir / (g.name + "_" + env + "_" + pos.name + name + "_" + rec.name + ".wav"), {&take[0], &take[1]});
                }
            }
        }
}

// Position "live": what the game would play. Writes <gun>_<env>_live.wav, and _live_burst.wav for automatic guns,
// and the prepared gun as <gun>.gun.
void render_live(const std::filesystem::path& dir, const std::string& gun, const std::string& env, uint32_t seed) {
    std::filesystem::create_directories(dir);
    const Vec muzzle{0, 0, 1.5}, ear = kPositions[0].ear;
    auto place = [&](const std::string& name) { Rng rng(1234); Scene s = scenery(name, muzzle, ear, true, 0, rng); s.move(muzzle, ear); return s.response(); };
    auto character = [](const std::string& name) -> const Character* { for (auto& n : kCharacters) if (n.gun == name) return &n.c; return nullptr; };
    const LiveStage stage;
    for (auto& g : kGuns) {
        if ((gun != "all" && gun != g.name) || !character(g.name)) continue;
        const LiveGun live = prepare(g, *character(g.name), seed, stage);
        if (!live.save(dir / (g.name + ".gun"))) { fprintf(stderr, "could not write %s.gun\n", g.name.c_str()); return; }
        for (auto& e : kEnvironments) {
            if (e == "dry" || (env != "all" && env != e)) continue;
            LiveEcho echo;
            echo.build(place(e));
            auto save = [&](const char* what, int rounds, double seconds) {
                echo.clear();
                auto x = play_live(live, echo, rounds, 60 / std::max(1.0, double(g.rounds_per_minute)), seconds, seed);
                for (int side = 1; side < 3; ++side) add_at(x[side], x[0], 0);
                write_wav(dir / (g.name + "_" + e + what), {&x[1], &x[2]});
            };
            save("_live.wav", 1, 4);
            if (g.rounds_per_minute > 0) save("_live_burst.wav", kBurstRounds, 5);
        }
        printf("%-12s %.2f s long, %.1f MB, echo send %.2f\n", g.name.c_str(), live.steady.size() / kRate, live.bytes() / 1e6, live.send);
    }
}

// ---------------------------------------------------------------- art direction

// The creative choices, as things a person can turn while listening. With everything at its normal value the shot goes
// through the realistic path untouched, so each control is a step away from a real gun rather than a replacement for one.
struct Direction {
    double powder = 1, barrel = 1, size = 1;                              // the gun: these change the simulation itself
    double punch = 0, weight = 0, fire = 0, length = 0, bright = 0, dirt = 0, film = 1, spread = 0, body = -1;  // the shot
    double echo = 0, ring = 4;                                            // the place's answer
    double loud = 0, carry = 0, drop = -1, fade = -1, world = 1, air = 1.5; // how it changes with distance
};
struct Knob { const char* name; double Direction::*at; double low, high, normal; };
const std::vector<Knob> kKnobs = {
    {"punch",  &Direction::punch,  -20, 15, 0},    // dB on the first few milliseconds
    {"weight", &Direction::weight, -12, 15, 0},    // dB of low end, added after the overload so it cannot smother the rest
    {"body",   &Direction::body,   0, 20, -1},     // dB of chest, 150 to 600 Hz: what a wide barrel sounds like; -1 = the gun's own
    {"length", &Direction::length, 0, 0.8, 0},     // seconds the burning gas lingers (down 20 dB); 0 = as simulated
    {"fire",   &Direction::fire,   0, 30, 0},      // dB of gas noise. A real gun has so little that less is not heard
    {"bright", &Direction::bright, -12, 12, 0},    // dB of treble
    {"dirt",   &Direction::dirt,   -15, 15, 0},    // dB of overload
    {"film",   &Direction::film,   0, 1, 1},       // 0 = plain field recorder, 1 = film and game treatment
    {"size",   &Direction::size,   0.5, 2, 1},     // the whole gun scaled up or down: lower and longer, or higher and shorter
    {"spread", &Direction::spread, 0, 1, 0},       // shot pellets crackling on the front
    {"echo",   &Direction::echo,   -24, 15, 0},    // dB of echo
    {"ring",   &Direction::ring,   0.3, 4, 4},     // seconds until the echo is gone; 4 = as long as the place gives
    {"powder", &Direction::powder, 0.5, 1.6, 1},   // times the normal charge
    {"barrel", &Direction::barrel, 0.3, 1.8, 1},   // times the normal length
    {"loud",   &Direction::loud,   -12, 6, 0},     // dB
    {"carry",  &Direction::carry,  100, 3000, 0},  // metres at which it is gone; 0 = the gun's own (kFalloff)
    {"drop",   &Direction::drop,   0, 30, -1},     // dB lost in the first 50 m; -1 = the gun's own
    {"fade",   &Direction::fade,   0, 30, -1},     // dB lost from there to the end of its range, before it fades out; -1 = its own
    {"world",  &Direction::world,  0.25, 4, 1},    // stretches every distance beyond 50 m, for a bigger or smaller map
    {"air",    &Direction::air,    0, 10, 1.5},    // how much treble the air takes: 1 is what really happens
};

// How each gun falls off with distance. Taste, not physics: a shot is heard from somewhat further than it is dangerous, and
// a weaker gun both carries less far and drops faster on the way. The gaps are wide so that this is part of what a gun is.
struct Falloff { double carry, drop, fade; };  // metres at which it is gone, dB lost in the first 50 m, dB lost after that
const std::map<std::string, Falloff> kFalloff = {
    {"pistol_9mm", {300, 9, 12}},        {"smg_9mm", {300, 8.5, 11}},         {"pistol_45", {350, 8.5, 11}},
    {"shotgun_12_bird", {450, 7.5, 10}}, {"shotgun_12", {450, 7, 9.5}},       {"shotgun_12_slug", {500, 7, 9}},
    {"carbine_556", {700, 6.5, 9}},      {"rifle_ak", {750, 6.5, 8.5}},       {"rifle_308", {900, 6, 8}},
    {"gpmg_762", {900, 6, 8}},           {"sniper_50", {1500, 4, 6}},         {"hmg_50", {1500, 4, 6}}};
Falloff falloff_of(const std::string& gun, const Direction& d) {
    const auto found = kFalloff.find(gun);
    const Falloff own = found == kFalloff.end() ? Falloff{600, 7, 9} : found->second;
    return {(d.carry > 0 ? d.carry : own.carry) * d.world, d.drop >= 0 ? d.drop : own.drop, d.fade >= 0 ? d.fade : own.fade};
}

// How many dB quieter a shot is at `metres`, in three stages. Up to 50 m it drops fastest, but gently: more than this and
// a gun across the street already sounds weak. Then it falls slowly and its character changes instead. In the last 40% of its range it fades out, and at `carry` it is gone.
double faded(double metres, const Falloff& f) {
    const double carry = f.carry;
    if (metres >= carry) return INFINITY;
    const double close = std::min(50.0, carry / 4);
    const double near = std::clamp(std::log(metres / 2.4) / std::log(close / 2.4), 0.0, 1.0);
    const double middle = std::max(0.0, std::log(metres / close) / std::log(carry / close));
    const double end = std::max(0.0, (metres / carry - 0.6) / 0.4);
    return f.drop * near + f.fade * middle - 30 * std::log10(std::cos(kPi / 2 * end));
}

// Recordings of shotguns, and the ones in other games, are strongest at 160 to 640 Hz. The simulated blast is a sharp crack
// with a hole there, partly from the ground reflection, which made a shotgun sound like a pistol.
double body_of(const std::string& gun, const Direction& d) { return d.body >= 0 ? d.body : gun.compare(0, 7, "shotgun") == 0 ? 10 : 0; }

// Reads "rifle_308 punch=6 weight=4". Whatever is not named stays normal.
bool read_recipe(const std::string& text, std::string& gun, Direction& d) {
    d = {};
    gun.clear();
    size_t at = 0;
    while (at < text.size()) {
        const size_t end = std::min(text.find_first_of(" \t\r\n,", at), text.size());
        const std::string word = text.substr(at, end - at);
        at = end + 1;
        if (word.empty()) continue;
        const size_t equals = word.find('=');
        if (equals == std::string::npos) { if (!gun.empty()) return false; gun = word; continue; }
        if (word.compare(0, equals, "fall") == 0) continue;  // from before carry and drop replaced it
        const Knob* knob = nullptr;
        for (auto& k : kKnobs) if (word.compare(0, equals, k.name) == 0) knob = &k;
        char* rest = nullptr;
        const double value = std::strtod(word.c_str() + equals + 1, &rest);
        if (!knob || rest == word.c_str() + equals + 1 || *rest || !std::isfinite(value)) return false;
        d.*(knob->at) = std::clamp(value, knob->low, knob->high);
    }
    return std::any_of(kGuns.begin(), kGuns.end(), [&](auto& g) { return g.name == gun; });
}

// Renders directed shots, and keeps the slow parts (the gas, the place) until something that affects them changes.
class Workbench {
public:
    struct Facts { double velocity = 0, muzzle_pressure = 0, blast = 0; } facts;

    // `metres` is the distance to the gun. 0 is the shooter's own ears.
    std::array<Signal, 2> render(const Gun& g, const Direction& d, const std::string& place, double metres, uint32_t seed = 1) {
        const Fired& fired = shot(g, d, seed);
        const double blast = peak_of(fired.shot.blast);
        facts = {fired.shot.exit.velocity, fired.shot.exit.pressure, blast * d.size};
        const double from = metres <= 0 ? 0.9 : metres;
        const Takes shots = layered(g, fired.shot, d);
        // Without echoes a shot is too short to measure how loud it is, so it gets the volume it has in a field.
        const bool dry = place == "dry";
        auto mix = room(dry ? "field" : place, metres, g.brake, d).place(shots);
        // Changing the powder or the barrel is heard in full. Between guns the difference is squeezed.
        double own_level = dimmed_;
        if (d.powder != 1 || d.barrel != 1) {
            Direction plain;
            if (!normal_.count(g.name)) normal_[g.name] = peak_of(shot(g, plain, 1).shot.blast);
            own_level += 13 * std::log10(blast / normal_[g.name]);
        }
        trim_start(mix);
        const double level = own_level - faded(from, falloff_of(g.name, d)), body = body_of(g.name, d);
        const double gain = record_directed(mix, d, facts.blast, from, level, body);
        if (dry) {
            mix = room(place, metres, g.brake, d).place(shots);
            trim_start(mix);
            record_directed(mix, d, facts.blast, from, level, body, gain);
        }
        trim_end(mix);
        return mix;
    }

private:
    struct Fired { std::string key; Shot shot; };
    struct Heard { std::string key; Impulses echoes; double direct, dimmed; };
    std::vector<Fired> fired_;
    std::vector<Heard> heard_;
    std::map<std::string, double> burns_, normal_;  // each gun's burn, and the blast of its normal version
    double dimmed_ = 0;                             // dB the air took from this place, against the normal setting
    std::optional<Room> room_;
    std::string room_key_;

    static uint32_t voice_of(const std::string& name) {  // the same with every compiler, unlike std::hash
        uint32_t h = 2166136261u;
        for (unsigned char c : name) h = (h ^ c) * 16777619u;
        return h | 1;
    }

    const Fired& shot(const Gun& g, const Direction& d, uint32_t seed) {
        char key[128];
        snprintf(key, sizeof key, "%s %.3f %.3f %u", g.name.c_str(), d.powder, d.barrel, seed);
        for (auto& f : fired_) if (f.key == key) return f;
        // The powder burns the way it does in the real gun, so a shorter barrel really is slower and has more pressure left.
        // Rounded, so that every compiler gets the same number and from it the same noise.
        if (!burns_.count(g.name)) burns_[g.name] = std::round(solve_burn(g, area(g)) * 10) / 10;
        Gun changed = g;
        changed.charge *= d.powder;
        changed.travel *= d.barrel;
        if (fired_.size() >= 6) fired_.erase(fired_.begin());
        fired_.push_back({key, fire(changed, area(g), burns_[g.name], seed, true, true, voice_of(g.name))});
        return fired_.back();
    }
    static double area(const Gun& g) { return kPi / 4 * g.bore * g.bore * 0.98; }

    Room& room(const std::string& place, double metres, double brake, const Direction& d) {
        Vec ear = kPositions[metres <= 0 ? 1 : 0].ear;
        if (metres > 2.5) {
            // Streets and rooms are longer than they are wide.
            if (place == "urban") { metres = std::min(metres, 130.0); ear = {std::sqrt(metres * metres - 4), 2, 1.6}; }
            else if (place == "indoor") { metres = std::min(metres, 24.0); ear = {std::sqrt(metres * metres - 2.25), 1.5, 1.6}; }
            else ear = {metres * std::cos(0.6), metres * std::sin(0.6), 1.6};
        }
        const Vec muzzle{0, 0, 1.5};
        const double travel = length(ear - muzzle), skip = std::max(0.0, travel - 4);
        const double air = metres > 2.5 ? d.air / d.world : 1, usual = Direction().air / d.world;
        char key[160];
        snprintf(key, sizeof key, "%s %.1f %.1f %.2f", place.c_str(), metres <= 0 ? 0.0 : std::max(metres, 2.5), brake, air);
        const std::string whole = std::string(key) + " " + std::to_string(d.echo) + " " + std::to_string(d.ring);
        if (room_ && room_key_ == whole) return *room_;
        const Heard* heard = nullptr;
        for (auto& h : heard_) if (h.key == key) heard = &h;
        if (!heard) {
            Rng rng(1234);  // the place stays the same between guns and shots
            if (heard_.size() >= 4) heard_.erase(heard_.begin());
            const Response scene = scenery(place, muzzle, ear, true, brake, rng, skip).take();
            Impulses echoes = impulses(scene, skip, air);
            // The level is set afterwards, which would undo what the air takes, so measure that here.
            const double dimmed = metres > 2.5 && air != usual ? 20 * std::log10(carried(echoes) / carried(impulses(scene, skip, usual))) : 0;
            heard_.push_back({key, std::move(echoes), (travel - skip) / kSound, dimmed});
            heard = &heard_.back();
        }
        dimmed_ = heard->dimmed;
        Impulses echoes = heard->echoes;
        if (d.echo != 0 || d.ring < 4) shape_tail(echoes, heard->direct, d.echo, d.ring < 4 ? d.ring : 0);
        room_.emplace(std::move(echoes));
        room_key_ = whole;
        return *room_;
    }

    // How much of a gunshot's middle and treble gets through.
    static double carried(const Impulses& all) {
        double energy = 0;
        for (auto& take : all) for (auto& ear : take) {
            const Signal heard = filtered(filtered(Signal(ear.begin(), ear.end()), true, 250), false, 2000);
            for (double v : heard) energy += v * v;
        }
        return std::sqrt(energy) + 1e-12;
    }

    static Takes layered(const Gun& g, const Shot& s, const Direction& d) {
        Takes out;
        Rng own(voice_of(g.name) + 5);
        const double more_gas = std::pow(10, d.fire / 20);
        for (int k = 0; k < kTakes; ++k) {
            Signal x = s.takes[k];
            if (d.fire != 0) for (size_t i = 6; i < x.size() && i - 6 < s.jets[k].size(); ++i) x[i] += (more_gas - 1) * s.jets[k][i - 6];
            if (d.size != 1) x = slowed(x, d.size);
            const double peak = std::max(1e-9, peak_of(x));
            size_t front = 0;
            while (front < x.size() && std::fabs(x[front]) < 0.1 * peak) ++front;
            if (const double body = body_of(g.name, d); body > 0) {
                // A slow copy of the blast for the push, and slowed gas noise for the breath behind it.
                const double strong = body / 10;
                Signal push = slowed(s.blast, 2.6 * d.size);
                add_at(x, push, front, 0.3 * strong * peak / std::max(1e-9, peak_of(push)));
                own.seed(voice_of(g.name) + 50 + k);
                Signal breath(size_t(0.4 * kRate), 0.0);
                for (double t = 0; t < 0.3; t += -std::log(uniform(own)) / 700) {
                    const Signal& jet = s.jets[size_t(uniform(own) * kTakes) % kTakes];
                    const double slow = d.size * 6, level = gaussian(own) * std::min(1.0, t / 0.003 + 0.3) * std::exp(-t / 0.03);
                    const size_t at = size_t(t * kRate), n = std::min(size_t(jet.size() * slow), breath.size() - at);
                    for (size_t i = 0; i + 1 < n; ++i) {
                        const double from = i / slow;
                        const size_t j = size_t(from);
                        if (j + 1 < jet.size()) breath[at + i] += level * (jet[j] + (from - j) * (jet[j + 1] - jet[j]));
                    }
                }
                breath = filtered(filtered(std::move(breath), true, 130 / d.size), false, 600 / d.size);
                double energy = 0;
                const size_t early = size_t(0.05 * kRate);
                for (size_t i = 0; i < early; ++i) energy += breath[i] * breath[i];
                add_at(x, breath, front, 0.035 * strong * peak / std::max(1e-9, std::sqrt(energy / early)));
            }
            if (d.length > 0.01) {
                // The gas keeps burning: copies of the gun's own jet, one after another, slowing down as it cools. Because it
                // is made of the jet it has the gun's colour, and keeps some treble instead of becoming a rumble.
                // To be heard fading evenly it must not fade evenly here. The overload and the compressor later hold it up until it
                // is about 50 dB down, and from there on every dB counts in full: so first faster and faster, then slowly.
                constexpr double kEven = 1.2, kFree = 50, kSlow = 13, kGone = 5.2;  // times `length`; dB; dB per `length`; times `length`
                const double free_from = kEven + (std::sqrt(400 + 32 * (kFree - 20 * kEven)) - 20) / 16;
                auto down = [&](double age) {
                    const double late = std::max(0.0, age - kEven);
                    return age < free_from ? 20 * age + 8 * late * late : kFree + kSlow * (age - free_from);
                };
                Signal body(size_t(kGone * d.length * kRate) + 1, 0.0);
                own.seed(voice_of(g.name) + 5 + k);
                auto burn = [&](Rng& rng, double t, double until, double each_second, const std::array<size_t, kTakes>& used) {
                    for (; t < until * d.length; t += -std::log(uniform(rng)) / each_second) {
                        const size_t which = size_t(uniform(rng) * kTakes) % kTakes;
                        const Signal& jet = s.jets[which];
                        const double age = t / d.length;
                        const double slow = d.size * (2.5 + 2.5 * std::min(age, 3.0)), level = gaussian(rng) * std::sqrt(500 / each_second) * std::pow(10, -down(age) / 20);
                        const size_t at = size_t(t * kRate), n = std::min(size_t(used[which] * slow), body.size() - at);
                        for (size_t i = 0; i + 1 < n; ++i) {
                            const double from = i / slow;
                            const size_t j = size_t(from);
                            if (j + 1 < jet.size()) body[at + i] += level * (jet[j] + (from - j) * (jet[j + 1] - jet[j]));
                        }
                    }
                    return t;
                };
                std::array<size_t, kTakes> whole, loud;  // samples of each jet, and those before its last faint trail
                for (int j = 0; j < kTakes; ++j) {
                    whole[j] = loud[j] = s.jets[j].size();
                    const double faint = 0.02 * peak_of(s.jets[j]);
                    while (loud[j] > 1 && std::fabs(s.jets[j][loud[j] - 1]) < faint) --loud[j];
                }
                const double t = burn(own, 0, 1.6, 500, whole);
                Rng rest = own;  // so that how long the gas burns does not change the pellets below
                burn(rest, t, kGone, 300, loud);  // slow, quiet noise needs less
                for (size_t i = 0, n = size_t(d.length * kRate); i < n && i < body.size(); ++i) body[body.size() - 1 - i] *= double(i) / n;
                body = filtered(std::move(body), false, 2400 / d.size);
                double energy = 0;
                const size_t early = std::min(body.size(), size_t(0.5 * d.length * kRate));
                for (size_t i = 0; i < early; ++i) energy += body[i] * body[i];
                add_at(x, body, front, 0.035 * peak * std::pow(10, d.fire / 40) / std::max(1e-9, std::sqrt(energy / early)));
            }
            if (d.spread > 0) {
                // Pellets: many small cracks, thinning out. Smaller ones are shorter, so the sound tears instead of clicking.
                for (int i = 0, n = int(20 + 60 * d.spread); i < n; ++i) {
                    const size_t at = front + size_t((0.004 + 0.05 * d.spread) * kRate * std::pow(uniform(own), 1.7));
                    const double wide = (0.05 + 0.10 * uniform(own)) / 1000 * kRate * d.size, level = (0.15 + 0.35 * uniform(own)) * d.spread * peak * (uniform(own) < 0.5 ? -1 : 1);
                    for (int j = 0; j < 2 * wide && at + j < x.size(); ++j) x[at + j] += level * (1 - j / wide);
                }
            }
            out[k] = std::move(x);
        }
        return out;
    }

    // Returns the gain it ended with. Given one, it uses that instead of measuring.
    static double record_directed(std::array<Signal, 2>& mix, const Direction& d, double blast, double metres, double own_level, double body, double given = -1) {
        const Recorder &plain = kRecorders[0], &movie = kRecorders[1];
        auto between = [&](double Recorder::*what) { return plain.*what + d.film * (movie.*what - plain.*what); };
        Recorder r{"directed", between(&Recorder::overload_db), between(&Recorder::ratio), between(&Recorder::threshold), between(&Recorder::release),
                   between(&Recorder::high_pass), between(&Recorder::low_pass), between(&Recorder::weight_db), between(&Recorder::finish_db)};
        // Further away the blast no longer overloads anything, so the crushed attack gives way to a cleaner, rounder boom.
        const double away = 20 * std::log10(std::max(1.0, metres / 2.4));
        r.overload_db -= std::min(0.6 * r.overload_db, 0.4 * away);
        r.finish_db -= std::min(0.5 * r.finish_db, 0.2 * away);
        if (d.bright > 0) r.low_pass = std::min(16000.0, r.low_pass * std::pow(2, d.bright / 6));
        r.low_pass *= std::pow(2, 0.06 * body);  // the body belongs under the crack, not over it
        record(mix, r, std::max(0.0, 20 * std::log10(blast / kReferenceBlast)), d.dirt);
        const double punch = (std::pow(10, d.punch / 20) - 1) / (1 + metres / 60);
        for (auto& c : mix) {
            if (d.punch != 0) for (size_t i = size_t(0.004 * kRate), n = 0; i < c.size() && n < size_t(0.08 * kRate); ++i, ++n) c[i] *= 1 + punch * std::exp(-double(n) / (0.009 * kRate));
            if (d.bright != 0) c = shelf(std::move(c), true, 2500, d.bright);
            if (body > 0) c = shelf(peaking(std::move(c), 210, 0.5 * body, 0.6), true, 2200, 0.4 * body);
            if (d.weight != 0) c = shelf(std::move(c), false, 130, d.weight);
        }
        // Bigger blasts are louder, by less than in reality. The middle of the sound sets the level: bass has energy, not loudness.
        const double level = -16 + 7 * std::log10(blast / kReferenceBlast) + d.loud + own_level;
        // Far away much of the sound is echo that comes after the first 0.4 s. Count it there, or a gun could get louder with
        // distance.
        const double first = std::max(1e-9, heard_level(mix, 0.005, 0.405)), whole = heard_level(mix, 0.005, 2.005) * std::sqrt(5.0);
        const double late = std::clamp(std::log(metres / 5) / std::log(20.0), 0.0, 1.0) * 20 * std::log10(std::max(1.0, whole / first));
        const double gain = given >= 0 ? given : std::pow(10, (level - late) / 20) / first;
        round_off_peaks(mix, gain);
        return gain;
    }
};

// Where to begin with a gun. "Your original" is what the game uses, tuned by ear. "Claude's version" keeps their
// character but puts the shot in front of its own echo and squashes less. "Realistic" is the simulation as it is. The others
// are suggestions.
struct Start { const char *name, *recipe; };
const std::vector<Start> kStarts = {
    {"Your original", "rifle_308 bright=12 dirt=6 size=1.38 echo=15 powder=1.6 barrel=0.3 loud=-6 fade=9 air=3.5"},
    {"Claude's version", "rifle_308 punch=5 weight=1 bright=12 dirt=3 size=1.38 echo=8 powder=1.6 barrel=0.3 loud=-6 fade=9 air=3.5"},
    {"Realistic",   "rifle_308"},
    {"Punchy",      "rifle_308 punch=7 weight=3 length=0.10 echo=2"},
    {"Heavy",       "rifle_308 punch=4 weight=7 length=0.22 fire=4 size=1.2 dirt=3 echo=4"},
    {"Your original", "sniper_50 punch=15 weight=11 length=0.8 fire=3 bright=12 dirt=1.5 echo=10 powder=1.3 barrel=1.05 loud=-0.5 air=2"},
    {"Claude's version", "sniper_50 punch=15 weight=7 body=2 length=0.6 fire=5 bright=12 dirt=-1 echo=6 powder=1.3 barrel=1.05 loud=-1.5 air=2"},
    {"Realistic",   "sniper_50"},
    {"Punchy",      "sniper_50 punch=8 weight=2 length=0.20 size=1.15 echo=4"},
    {"Heavy",       "sniper_50 punch=5 weight=4 loud=-1 length=0.45 fire=5 size=1.45 bright=2 dirt=4 echo=7"},
    {"Your original", "shotgun_12_bird punch=15 weight=15 body=20 length=0.15 fire=30 bright=-6 size=1.3 spread=0.5 echo=6 powder=1.25 barrel=0.7"},
    {"Claude's version", "shotgun_12_bird punch=12 weight=12 body=19 length=0.15 fire=26 bright=-4 size=1.3 spread=0.45 echo=4 powder=1.25 barrel=0.7 loud=-1"},
    {"Realistic",   "shotgun_12_bird body=0"},
    {"Boom",        "shotgun_12_bird body=13 weight=4 punch=3 length=0.12 size=1.15 dirt=2"},
    {"Blast",       "shotgun_12_bird body=13 fire=8 spread=0.35 length=0.10 punch=4 dirt=4 echo=-2"},
    {"Slam",        "shotgun_12_bird body=10 punch=10 weight=3 length=0.05 spread=0.2 echo=-4 ring=2"},
    {"Your original", "pistol_9mm"},
    {"Claude's version", "pistol_9mm punch=4 weight=2 body=3 bright=2 size=0.95 echo=-4"},
    {"Realistic",   "pistol_9mm"},
    {"Punchy",      "pistol_9mm punch=8 weight=3 length=0.06 echo=-4"},
    {"Heavy",       "pistol_9mm punch=5 weight=6 length=0.12 fire=3 size=1.15 dirt=3"},
};

// Position "recipe": one sound for each line of a file, at the distances a game needs.
int render_recipes(const std::filesystem::path& dir, const std::string& file, const std::string& place) {
    std::ifstream in(file);
    if (!in) { printf("cannot open %s\n", file.c_str()); return 1; }
    Workbench bench;
    std::string line;
    for (int number = 1; std::getline(in, line); ++number) {
        if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
        std::string gun;
        Direction d;
        if (!read_recipe(line, gun, d)) { printf("line %d is not a recipe: %s\n", number, line.c_str()); return 1; }
        const Gun& g = *std::find_if(kGuns.begin(), kGuns.end(), [&](auto& x) { return x.name == gun; });
        for (int metres : {0, 5, 25, 50, 100, 200, 400, 800, 1200}) {
            if (metres >= falloff_of(gun, d).carry || (place == "urban" && metres > 130) || (place == "indoor" && metres > 24)) continue;
            const auto mix = bench.render(g, d, place, metres);
            write_wav(dir / (std::to_string(number) + "_" + gun + "_" + place + "_" + std::to_string(metres) + "m.wav"), {&mix[0], &mix[1]});
        }
        printf("%d %s: bullet %.0f m/s, %.0f MPa left at the muzzle, blast %.0f Pa at 1 m\n", number, gun.c_str(), bench.facts.velocity, bench.facts.muzzle_pressure / 1e6, bench.facts.blast);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 3 && std::string(argv[2]) == "recipe") {
        std::filesystem::create_directories(argv[1]);
        const std::string place = argc > 4 ? argv[4] : "field";
        if (std::find(kEnvironments.begin(), kEnvironments.end(), place) == kEnvironments.end()) { puts("unknown environment"); return 1; }
        return render_recipes(argv[1], argv[3], place);
    }
    if (argc < 2) { puts("usage: gunsound OUT_DIR [gun|all] [environment|all] [position|all|assisi|live] [seed] [variants] [realistic|game]"); return 1; }
    const std::filesystem::path dir = argv[1];
    const std::string gun = argc > 2 ? argv[2] : "all", env = argc > 3 ? argv[3] : "all";
    const std::string position = argc > 4 ? argv[4] : "all";
    const uint32_t seed = argc > 5 ? std::stoul(argv[5]) : 1;
    const int variants = argc > 6 ? std::clamp(std::stoi(argv[6]), 1, 32) : 1;
    const std::string style = argc > 7 ? argv[7] : "realistic";
    if (style != "realistic" && style != "game") { puts("style must be realistic or game"); return 1; }
    const bool game = style == "game";
    if (position == "live") return render_live(dir, gun, env, seed), 0;
    const bool parts = position == "assisi";
    std::vector<Position> positions;
    for (auto& p : kPositions) if (position == "all" || position == p.name) positions.push_back(p);
    std::filesystem::create_directories(dir);
    std::vector<std::string> envs;
    for (auto& e : kEnvironments) if (env == "all" || env == e) envs.push_back(e);
    std::vector<std::thread> jobs;
    for (auto& g : kGuns) if (gun == "all" || gun == g.name) jobs.emplace_back(render_gun, std::cref(g), std::cref(envs), std::cref(positions), std::cref(dir), seed, variants, game, parts);
    if (jobs.empty() || envs.empty() || (positions.empty() && !parts)) { puts("unknown gun, environment or position"); return 1; }
    for (auto& j : jobs) j.join();
    return 0;
}
