// Listening prototype: physical gun settings -> finished gunshot audio, for many guns and environments.
// Follows gunshot_prototype.cpp (stages 1 and 2) and adds what that one lacks: a jet derived from the simulated
// outflow, directivity, dense scattering environments, action sounds and a recording chain.
//
// Build: g++ -std=c++20 -O3 -march=native -pthread -o gunsound gunsound_prototype.cpp
// Run:   ./gunsound OUT_DIR [gun|all] [environment|all] [position|all|assisi] [seed] [variants] [realistic|game]
//
// Writes OUT_DIR/<gun>_<environment>_<position>_{natural,produced}.wav (finished stereo mixes) and dry mono layers
// OUT_DIR/<gun>_dry_{blast,jet,action}.wav. All 48 kHz, 32-bit float. Extra variants of a shot end in _v2, _v3, ...
// Full-auto guns also get a 10-round burst, OUT_DIR/<gun>_<environment>_<position>_burst_<mix>.wav.
// The game style trades realism for guns that are easy to tell apart. It writes one mix, ..._game.wav,
// without any action sounds.
//
// Position "assisi" writes parts for a game engine that places sounds itself, in OUT_DIR/<gun>/:
//   shot_1.wav ...   mono and dry: no echo, distance, air or direction. The engine adds those.
//   crack.wav        mono: the bullet's supersonic crack passing 10 m away. Its source is out along the bullet's path.
//   tail_<env>.wav   stereo: only the echoes, for as long as the engine has none of its own.
// Shot and tail share one start time and are already balanced: played together at the same volume they make the full sound.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <fstream>
#include <mutex>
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
double gaussian(Rng& r) { return std::sqrt(-2 * std::log(uniform(r))) * std::cos(2 * kPi * uniform(r)); }

// ---------------------------------------------------------------- guns

enum class Action { Manual, Slide, Gas };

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
    {"pistol_9mm",   9.02e-3, 0.095, 0.60e-6, 0.40e-3,  8.0e-3, 360, 12e6, Action::Slide,  0.6, 15e-3},
    {"pistol_45",   11.48e-3, 0.108, 1.00e-6, 0.42e-3, 14.9e-3, 255,  8e6, Action::Slide,  0.75, 17e-3},
    {"rifle_ak",     7.87e-3, 0.370, 2.00e-6, 1.60e-3,  8.0e-3, 715, 25e6, Action::Gas,    1.0,  26e-3, 640},
    {"smg_9mm",      9.02e-3, 0.205, 0.60e-6, 0.40e-3,  8.0e-3, 400, 12e6, Action::Slide,  0.7,  15e-3, 800},
    {"gpmg_762",     7.82e-3, 0.580, 3.50e-6, 2.95e-3,  9.5e-3, 840, 25e6, Action::Gas,    1.3,  29e-3, 720},
    {"hmg_50",      12.95e-3, 1.040, 18.0e-6, 15.0e-3, 42.8e-3, 870, 25e6, Action::Gas,    2.2,  58e-3, 520},
};

// ---------------------------------------------------------------- game style

// Real guns are hard to tell apart. The game style keeps the complete simulated shot and adds layers to it, so every gun
// stays full from the attack to the last echo. Identity comes from size (pitch), the balance of the layers and a mild
// resonance. Carving frequencies or echoes away also separates guns, but leaves them sounding hollow or like toys.
struct Character {
    double scale;                                    // stretches the shot in time: above 1 is lower and bigger
    double snap_level, snap_ms;                      // a hard supersonic-style crack on the front, relative to the blast peak
    double weight_scale, weight_level;               // a slowed-down copy underneath: chest and low end
    double roar_scale, roar_level;                   // the burning gas, slowed down: a rough, fiery body after the attack
    double low_db, high_db;                          // tilt below 160 Hz and above 3 kHz
    double formant_hz, formant_db, formant_q;        // the gun's own resonance
    double thump_hz, thump_level, thump_seconds;     // pitched body
    double tail_db, tail_seconds;                    // echo level and an extra decay time (0 = leave alone)
    double drive_db;
    double loudness_db;                              // loudness above 250 Hz over the first 0.4 s, which sets the order of power
    double attack_db;                                // extra punch in the first few milliseconds of every round
};

struct NamedCharacter { std::string gun; Character c; };
const std::vector<NamedCharacter> kCharacters = {
    // Ordered by how powerful each should feel, strongest first.
    //               size  snap        weight      roar        low high resonance        thump            tail      drive loud  attack
    {"sniper_50",   {1.10, 1.1, 0.45,  2.2, 0.55,  5.0, 0.90,  -3,  6,   650, 5, 0.6,   50, 0.13, 0.120,  7, 0.0,   6, -15.5, 3}},
    {"hmg_50",      {1.25, 0.5, 0.40,  1.9, 0.50,  3.5, 0.55,  -2,  3,   330, 6, 1.0,   64, 0.14, 0.080,  2, 2.4,   5, -16.5, 3}},
    {"shotgun_12",  {1.30, 0.0, 0.30,  1.8, 0.60,  6.5, 0.75,   1,  1,   520, 5, 0.8,   80, 0.16, 0.070,  3, 2.0,   6, -17.0, 3}},
    {"gpmg_762",    {1.05, 0.4, 0.28,  1.6, 0.50,  2.5, 0.30,   1, -1,   380, 6, 1.2,  108, 0.14, 0.045,  1, 2.0,   4, -18.0, 2}},
    {"rifle_308",   {0.85, 0.0, 0.25,  1.0, 0.00,  1.0, 0.00,  -5,  4,  2000, 8, 1.2,  170, 0.10, 0.050,  7, 0.0,   3, -18.5, 2}},
    {"rifle_ak",    {1.05, 0.4, 0.28,  1.6, 0.40,  3.0, 0.35,   0,  0,   820, 8, 1.4,  130, 0.12, 0.045,  4, 2.4,   6, -18.5, 2}},
    {"carbine_556", {0.75, 0.6, 0.20,  1.5, 0.40,  2.0, 0.25,  -2,  4,  3000, 6, 1.2,  210, 0.10, 0.035,  4, 2.6,   3, -19.0, 1}},
    {"pistol_45",   {1.15, 0.0, 0.25,  1.7, 0.50,  4.0, 0.45,   1, -2,   560, 6, 1.2,  165, 0.16, 0.045,  2, 1.8,   4, -20.0, 2}},
    {"smg_9mm",     {0.90, 0.0, 0.20,  1.5, 0.40,  2.5, 0.30,   0, -4,  1050, 7, 1.5,  235, 0.12, 0.030, -2, 1.3,   3, -20.5, 1}},
    {"pistol_9mm",  {0.78, 0.4, 0.18,  1.6, 0.50,  3.0, 0.35,   0,  2,  1500, 6, 1.2,  260, 0.12, 0.030,  2, 1.6,   3, -20.5, 1}},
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

double solve_burn(const Gun& g, double area) {
    double lo = 20, hi = 20000;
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

Flow blast_flow(const Gun& g, double A, const Exit& ex, double dx, double duration) {
    const double tube = g.travel + g.chamber / A * 0.35;  // chamber is wider than the bore, so shorter than V/A
    const int nb = std::lround(tube / dx), n = nb + int(3.3 / dx);
    const double r0 = std::sqrt(A / (4 * kPi));
    std::vector<double> face(n + 1), vol(n), q(n), mo(n), e(n), G(n), p(n), u(n), Gn(n);
    std::vector<double> F0(n + 1), F1(n + 1), F2(n + 1), us(n + 1);
    for (int i = 0; i <= n; ++i) {
        const double x = (i - nb) * dx;
        face[i] = x <= 0 ? A : 4 * kPi * (r0 + x) * (r0 + x);
    }
    for (int i = 0; i < n; ++i) {
        const double x = (i - nb) * dx;
        const bool in = i < nb;
        vol[i] = in ? A * dx : 4 * kPi / 3 * (std::pow(r0 + x + dx, 3) - std::pow(r0 + x, 3));
        const double rho = in ? ex.density : 1.204, vel = in ? ex.velocity * (i + 0.5) / nb : 0;
        const double pr = in ? ex.pressure : kAtm;
        G[i] = in ? 1 / (kGasGamma - 1) : 2.5;
        q[i] = rho; mo[i] = rho * vel; e[i] = pr * G[i] + 0.5 * rho * vel * vel;
    }
    auto minmod = [](double a, double b) { return a * b <= 0 ? 0.0 : (std::fabs(a) < std::fabs(b) ? a : b); };
    auto slope = [&](const std::vector<double>& w, int i) {
        return i > 0 && i < n - 1 ? 0.5 * minmod(w[i] - w[i - 1], w[i + 1] - w[i]) : 0.0;
    };
    Flow out;
    const int samples = int(duration * kHiRate);
    const int probe = nb + int(1.0 / dx);
    double t = 0, integral = 0, window_start = 0;
    while (int(out.pressure_1m.size()) < samples) {
        double fastest = 0;
        for (int i = 0; i < n; ++i) {
            u[i] = mo[i] / q[i];
            p[i] = std::max(1.0, (e[i] - 0.5 * mo[i] * u[i]) / G[i]);
            fastest = std::max(fastest, std::fabs(u[i]) + std::sqrt((1 + 1 / G[i]) * p[i] / q[i]));
        }
        const double dt = 0.45 * dx / fastest;
        for (int j = 0; j <= n; ++j) {
            double rl = 0, ul = 0, pl = 0, gl = 0, rr = 0, ur = 0, pr = 0, gr = 0;
            if (j > 0) { const int i = j - 1; rl = q[i] + slope(q, i); ul = u[i] + slope(u, i); pl = p[i] + slope(p, i); gl = G[i]; }
            if (j < n) { rr = q[j] - slope(q, j); ur = u[j] - slope(u, j); pr = p[j] - slope(p, j); gr = G[j]; }
            if (j == 0) { rl = rr; ul = -ur; pl = pr; gl = gr; }
            if (j == n) { rr = rl; ur = ul; pr = pl; gr = gl; }
            const double cl = std::sqrt((1 + 1 / gl) * pl / rl), cr = std::sqrt((1 + 1 / gr) * pr / rr);
            const double Sl = std::min(ul - cl, ur - cr), Sr = std::max(ul + cl, ur + cr);
            const double Ss = (pr - pl + rl * ul * (Sl - ul) - rr * ur * (Sr - ur)) / (rl * (Sl - ul) - rr * (Sr - ur));
            const bool left = Ss >= 0;
            const double R = left ? rl : rr, U = left ? ul : ur, P = left ? pl : pr, K = left ? gl : gr, S = left ? Sl : Sr;
            const double E = P * K + 0.5 * R * U * U;
            F0[j] = R * U; F1[j] = R * U * U + P; F2[j] = U * (E + P);
            if (left ? S < 0 : S > 0) {
                const double k = R * (S - U) / (S - Ss);
                F0[j] += S * (k - R);
                F1[j] += S * (k * Ss - R * U);
                F2[j] += S * (k * (E / R + (Ss - U) * (Ss + P / (R * (S - U)))) - E);
            }
            us[j] = Ss;
        }
        for (int i = 0; i < n; ++i) {
            const double k = dt / vol[i];
            const double gL = i ? G[i - 1] : G[i], gR = i < n - 1 ? G[i + 1] : G[i];
            Gn[i] = G[i] - dt / dx * (std::max(us[i], 0.0) * (G[i] - gL) + std::min(us[i + 1], 0.0) * (gR - G[i]));
            q[i] = std::max(1e-6, q[i] - k * (face[i + 1] * F0[i + 1] - face[i] * F0[i]));
            mo[i] += -k * (face[i + 1] * F1[i + 1] - face[i] * F1[i]) + k * p[i] * (face[i + 1] - face[i]);
            e[i] -= k * (face[i + 1] * F2[i + 1] - face[i] * F2[i]);
        }
        G.swap(Gn);
        // Average over each output sample, which also acts as the anti-alias filter.
        double left_dt = dt;
        const double value = p[probe] - kAtm;
        while (left_dt > 0) {
            const double room = window_start + 1 / kHiRate - t;
            const double step = std::min(room, left_dt);
            integral += value * step; t += step; left_dt -= step;
            if (step == room) {
                out.pressure_1m.push_back(integral * kHiRate);
                out.muzzle.push_back({q[nb - 1], u[nb - 1], p[nb - 1], 1 + 1 / G[nb - 1]});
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

using Complex = std::complex<double>;

void fft(std::vector<Complex>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    std::vector<Complex> w(n / 2);
    for (size_t i = 0; i < n / 2; ++i) w[i] = std::polar(1.0, (inverse ? 2 : -2) * kPi * double(i) / double(n));
    for (size_t len = 2; len <= n; len <<= 1)
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; ++k) {
                const Complex x = a[i + k], y = a[i + k + len / 2] * w[k * (n / len)];
                a[i + k] = x + y; a[i + k + len / 2] = x - y;
            }
    if (inverse) for (auto& v : a) v /= double(n);
}

Signal convolve(const Signal& a, const Signal& b) {
    size_t n = 1;
    while (n < a.size() + b.size()) n <<= 1;
    std::vector<Complex> z(n);
    for (size_t i = 0; i < a.size(); ++i) z[i].real(a[i]);
    for (size_t i = 0; i < b.size(); ++i) z[i].imag(b[i]);
    fft(z, false);
    std::vector<Complex> r(n);
    for (size_t i = 0; i < n; ++i) {  // both inputs are real, so one transform holds both spectra
        const Complex p = z[i], q = std::conj(z[(n - i) & (n - 1)]);
        r[i] = (p + q) * (p - q) * Complex(0, -0.25);
    }
    fft(r, true);
    Signal out(a.size() + b.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = r[i].real();
    return out;
}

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

Signal one_pole_high(Signal x, double fc) {
    const double a = std::exp(-2 * kPi * fc / kRate);
    double low = 0;
    for (auto& v : x) { low = a * low + (1 - a) * v; v -= low; }
    return x;
}

Signal decimate(const Signal& x) {
    constexpr int half = 48;
    Signal h(2 * half + 1), y(x.size() / kOver);
    double sum = 0;
    for (int i = -half; i <= half; ++i) {
        const double w = 0.42 + 0.5 * std::cos(kPi * i / half) + 0.08 * std::cos(2 * kPi * i / half), a = 0.9 * i / kOver;
        sum += h[i + half] = w * (i ? std::sin(kPi * a) / (kPi * a) : 1.0);
    }
    for (size_t n = 0; n < y.size(); ++n)
        for (int i = -half; i <= half; ++i) {
            const long k = long(n) * kOver + i;
            if (k >= 0 && k < long(x.size())) y[n] += x[k] * h[i + half] / sum;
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
    std::array<std::array<std::array<std::array<Signal, 2>, 2>, kSizes>, kTakes> trains;  // [take][size][dull][ear]
};

class Scene {
public:
    Scene(double seconds, Vec gun, Vec ear, bool directional, double brake) : gun_(gun), ear_(ear), directional_(directional), brake_(brake) {
        for (auto& k : r_.trains) for (auto& s : k) for (auto& d : s) for (auto& e : d) e.assign(size_t(seconds * kRate), 0.0);
    }
    // A reflection leaving the gun towards `out`, arriving from `in`, after travelling `path` metres.
    void add(Size size, Vec out, Vec in, double path, double gain, int take = 0) {
        const double angle = !directional_ ? 0 : std::acos(std::clamp(out.x / length(out), -1.0, 1.0)) * 180 / kPi;
        const double dull = std::clamp((angle - 80) / 80, 0.0, 1.0) * (1 - 0.6 * brake_);
        if (directional_) gain *= directivity(angle, brake_);
        const double il = length(in);
        for (int ear = 0; ear < 2; ++ear) {  // spaced, angled microphone pair
            const double side = ear ? -1 : 1;
            const double toward = (in.x * std::cos(0.96) + side * in.y * std::sin(0.96)) / il;
            const double delay = (path - side * 0.085 * in.y / il) / kSound * kRate;
            const size_t k = size_t(std::max(0.0, delay));
            const double frac = std::max(0.0, delay) - k, amp = gain * (0.65 + 0.35 * toward);
            for (int d = 0; d < 2; ++d) {
                Signal& t = r_.trains[take][size][d][ear];
                const double w = amp * (d ? dull : 1 - dull);
                if (k + 1 < t.size()) { t[k] += w * (1 - frac); t[k + 1] += w * frac; }
            }
        }
    }
    void direct() { const Vec d = ear_ - gun_; const double r = length(d); add(Wall, d, gun_ - ear_, r, 1 / std::max(r, 0.5)); }
    void ground(double reflect) {
        const Vec image{gun_.x, gun_.y, -gun_.z}, in = image - ear_;
        const Vec out{ear_.x - gun_.x, ear_.y - gun_.y, -(ear_.z + gun_.z)};
        add(Wall, out, in, length(in), reflect / length(in));
    }
    // One scatterer. A compact one re-radiates as a point, `strength` being its amplitude at 1 m per unit incoming.
    // A tall one (a tree) acts as a line, so its echo fades more slowly; `strength` is then about sqrt(radius / 2).
    void scatter(Size size, Vec at, double strength, double loss_distance, Rng& rng, bool tall = false) {
        const Vec out = at - gun_, in = at - ear_;
        const double d1 = std::max(1.5, length(out)), d2 = std::max(1.5, length(in));
        add(size, out, in, d1 + d2, strength * gaussian(rng) / (tall ? std::sqrt(d1 * d2 * (d1 + d2)) : d1 * d2) * std::exp(-(d1 + d2) / loss_distance), int(rng() % kTakes));
    }
    Response take() { return std::move(r_); }
    Vec gun() const { return gun_; }
    Vec ear() const { return ear_; }

private:
    Vec gun_, ear_;
    bool directional_;
    double brake_;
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

Response environment(const std::string& name, Vec gun, Vec ear, bool directional, double brake, Rng& rng) {
    Scene s(name == "dry" ? 0.5 : name == "valley" ? 5.0 : 3.5, gun, ear, directional, brake);
    s.direct();
    if (name == "dry") return s.take();
    const double all = 2 * kPi;
    // Rough ground close by: grass, stones, small bumps.
    auto rough_ground = [&](double strength) {
        for (int i = 0; i < 30000; ++i) {
            const double r = 1.5 + 60 * uniform(rng) * uniform(rng), a = all * uniform(rng);
            s.scatter(i % 3 ? Branch : Trunk, {r * std::cos(a), r * std::sin(a), 0}, strength, 60, rng);
        }
    };
    if (name == "field") {
        s.ground(0.75); rough_ground(0.03);
        objects(s, 0.9, 5, 14, 0.5, 0.15, rng);
        objects(s, 12, 70, 12, 2.5, 1.0, rng);
        objects(s, 35, 150, 60, 9, 2.5, rng);
        trees(s, 10, 40, 8000, 0.08, 85, 0, all, rng);
        trees(s, 32, 260, 200000, 0.5, 85, 0, all, rng);
        ridge(s, 0.3, 2.4, 230, 260, 60, 100000, 0.6, rng);
    } else if (name == "forest") {
        s.ground(0.6); rough_ground(0.03);
        objects(s, 0.9, 5, 14, 0.5, 0.15, rng);
        objects(s, 5, 160, 120, 2.0, 0.8, rng);
        trees(s, 4, 330, 400000, 0.22, 130, 0, all, rng);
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
        box(s, {-60, -9, 0}, {140, 11, 25}, 0.72, 0.2, false, 14, rng);
        for (int i = 0; i < 80000; ++i)  // windows, ledges, parked cars
            s.scatter(i % 2 ? Trunk : Branch, {-60 + 200 * uniform(rng), uniform(rng) < 0.5 ? -9.0 : 11.0, 18 * uniform(rng)}, 0.03, 200, rng);
    } else if (name == "indoor") {
        s.ground(0.85);
        box(s, {-4, -4, 0}, {26, 4, 3.2}, 0.80, 0.3, true, 16, rng);
    }
    return s.take();
}

// Air absorption grows with distance, so filter the response in overlapping blocks by arrival time.
Signal absorb(const Signal& x) {
    constexpr int N = 1024;
    Signal y(x.size() + N, 0.0);
    std::vector<Complex> b(N);
    for (size_t at = 0; at < x.size(); at += N / 4) {
        std::fill(b.begin(), b.end(), Complex{});
        for (int i = 0; i < N / 2 && at + i < x.size(); ++i) b[i] = x[at + i] * 0.5 * (1 - std::cos(2 * kPi * i / (N / 2)));
        fft(b, false);
        const double metres = (at + N / 4) / kRate * kSound;
        for (int k = 0; k <= N / 2; ++k) {
            const double khz = k * kRate / N / 1000, db_per_m = 0.004 * khz + 0.00115 * khz * khz;
            const double g = std::pow(10, -db_per_m * metres / 20);
            b[k] *= g;
            if (k && k < N / 2) b[N - k] *= g;
        }
        fft(b, true);
        // Zero-phase gains ring slightly before the block; wrap-around is negligible at these slopes.
        for (int i = 0; i < N * 3 / 4; ++i) y[at + i] += b[i].real();
        for (int i = N * 3 / 4; i < N; ++i) if (at + i >= size_t(N)) y[at + i - N] += b[i].real();
    }
    // The hop leaves the first quarter-block under-weighted, and that is the direct sound: pass it through untouched.
    for (int i = 0; i < N / 4; ++i) {
        const double w = 0.5 * (1 - std::cos(2 * kPi * i / (N / 2)));
        y[i] += x[i] * (1 - w);
    }
    y.resize(x.size());
    return y;
}

// The reflections as impulse responses, ready to be convolved with any number of shots.
using Impulses = std::array<std::array<std::array<Signal, 2>, 2>, kTakes>;  // [take][dull][ear]

Impulses impulses(const Response& r) {
    Impulses out;
    for (int k = 0; k < kTakes; ++k)
        for (int d = 0; d < 2; ++d)
            for (int ear = 0; ear < 2; ++ear) {
                Signal ir = r.trains[k][Wall][d][ear];
                const Signal trunk = one_pole_high(r.trains[k][Trunk][d][ear], 450), branch = one_pole_high(r.trains[k][Branch][d][ear], 1800);
                for (size_t i = 0; i < ir.size(); ++i) ir[i] += trunk[i] + branch[i];
                out[k][d][ear] = absorb(ir);
            }
    return out;
}

// Game style: make the echoes louder, quieter or shorter, starting shortly after the direct sound.
void shape_tail(Impulses& ir, double direct_seconds, double db, double seconds) {
    for (auto& take : ir) for (auto& dull : take) for (auto& ear : dull)
        for (size_t i = 0; i < ear.size(); ++i) {
            const double t = i / kRate - direct_seconds - 0.012;
            if (t <= 0) continue;
            const double in = std::min(1.0, t / 0.04), fall = seconds > 0 ? std::exp(-6.9 * t / seconds) : 1;
            ear[i] *= std::pow(10, db * in / 20) * fall;
        }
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
void add_character(Takes& takes, const Takes& jets, const Character& c, Rng& rng) {
    auto top = [](const Signal& x) { double p = 1e-12; for (double v : x) p = std::max(p, std::fabs(v)); return p; };
    for (int k = 0; k < kTakes; ++k) {
        const double peak = top(takes[k]);
        Signal x = slowed(takes[k], c.scale);
        auto mix = [&](const Signal& layer, double level) {
            if (level <= 0) return;
            const double g = level * peak / top(layer);
            if (x.size() < layer.size()) x.resize(layer.size(), 0.0);
            for (size_t i = 0; i < layer.size(); ++i) x[i] += g * layer[i];
        };
        mix(slowed(takes[k], c.weight_scale), c.weight_level);
        mix(slowed(jets[k], c.roar_scale), c.roar_level);
        x = peaking(std::move(x), c.formant_hz, c.formant_db, c.formant_q);
        x = shelf(shelf(std::move(x), false, 160, c.low_db), true, 3000, c.high_db);
        // The crack is an N-shaped pulse like a real one, added after the tone shaping so it stays clean.
        if (c.snap_level > 0) {
            const double n = c.snap_ms / 1000 * kRate * (0.9 + 0.2 * uniform(rng));
            for (int i = 0; i < n; ++i) x[i] += c.snap_level * peak * (1 - 2 * i / n);
        }
        // The thump starts high and drops. Its pitch wanders and half of it is low noise: a clean tone sounds like a drum machine.
        if (x.size() < 9 * c.thump_seconds * kRate) x.resize(size_t(9 * c.thump_seconds * kRate), 0.0);
        double phase = 0, wander = 0, loud = 1e-12;
        Signal rumble(x.size());
        for (auto& v : rumble) v = gaussian(rng);
        rumble = filtered(filtered(std::move(rumble), false, 1.8 * c.thump_hz), true, 0.5 * c.thump_hz);
        for (double v : rumble) loud += v * v;
        loud = std::sqrt(loud / rumble.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const double s = i / kRate;
            wander += 0.02 * gaussian(rng) - wander * 0.002;
            phase += 2 * kPi * c.thump_hz * (1 + 1.6 * std::exp(-s / 0.012)) * (1 + 0.5 * wander) / kRate;
            x[i] += c.thump_level * peak * std::min(1.0, s / 0.0015) * std::exp(-s / c.thump_seconds) * (0.5 * std::sin(phase) + 0.5 * rumble[i] / loud);
        }
        takes[k] = std::move(x);
    }
}

std::array<Signal, 2> place(const Takes& takes, const Impulses& ir) {
    std::array<Signal, 2> out;
    for (int k = 0; k < kTakes; ++k) {
        const Signal dull = filtered(takes[k], false, 1800);
        for (int ear = 0; ear < 2; ++ear)
            for (int d = 0; d < 2; ++d) {
                const Signal y = convolve(d ? dull : takes[k], ir[k][d][ear]);
                if (out[ear].size() < y.size()) out[ear].resize(y.size(), 0.0);
                for (size_t i = 0; i < y.size(); ++i) out[ear][i] += y[i];
            }
    }
    return out;
}

// ---------------------------------------------------------------- stage 5: crack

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
void record(std::array<Signal, 2>& x, const Recorder& r, double extra_db, double drive_db = 0, Parts* parts = nullptr) {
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
    std::array<Biquad, 2> soften{Biquad::make(false, r.low_pass, kRate), Biquad::make(false, r.low_pass, kRate)};
    std::vector<std::array<Biquad, 2>> soften_part(parts ? parts->size() : 0, soften);
    double level = 0;
    const double attack = std::exp(-1 / (0.0015 * kRate)), release = std::exp(-1 / (r.release * kRate)), threshold = r.threshold;
    double loudest = 0;
    for (size_t i = 0; i < x[0].size(); ++i) {
        double in = 0;
        for (int ear = 0; ear < 2; ++ear) {
            x[ear][i] = soften[ear](std::tanh(x[ear][i] * drive + 0.12) - std::tanh(0.12));
            for (size_t p = 0; p < soften_part.size(); ++p) {
                double& v = (*parts)[p][ear][i];
                v = soften_part[p][ear](std::tanh(v * drive + 0.12) - std::tanh(0.12));
            }
            in = std::max(in, std::fabs(x[ear][i]));
        }
        level = in > level ? attack * level + (1 - attack) * in : release * level + (1 - release) * in;
        const double gain = level > threshold ? std::pow(level / threshold, 1 / r.ratio - 1) : 1;
        for (auto& c : x) { c[i] *= gain; loudest = std::max(loudest, std::fabs(c[i])); }
        if (parts) for (auto& part : *parts) for (auto& c : part) c[i] *= gain;
    }
    // The first shock is too fast for the compressor, so a final soft clip brings it down to the level of the body.
    // Without this one spike sets the peak level and the rest of the shot sounds small.
    const double finish = std::pow(10, r.finish_db / 20) / loudest;
    loudest = std::tanh(finish * loudest);
    const size_t n = x[0].size(), fade = size_t(0.4 * kRate);
    for (int ear = 0; ear < 2; ++ear)
        for (size_t i = 0; i < n; ++i) {
            const double level = 0.89 / loudest * (n - i < fade ? 0.5 - 0.5 * std::cos(kPi * double(n - i) / fade) : 1);
            x[ear][i] = std::tanh(finish * x[ear][i]) * level;
            if (parts) for (auto& part : *parts) part[ear][i] = std::tanh(finish * part[ear][i]) * level;
        }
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
struct Shot { Takes takes, jets; Signal blast, jet, action; Exit exit; };

Shot fire(const Gun& g, double A, double nominal_burn, uint32_t seed) {
    Rng rng(seed * 7919 + uint32_t(std::hash<std::string>{}(g.name)));
    const double burn = nominal_burn * (seed == 1 ? 1 : 1 + 0.015 * gaussian(rng));
    Gun loaded = g;
    if (seed != 1) loaded.charge *= 1 + 0.01 * gaussian(rng);
    Shot s;
    s.exit = interior(loaded, A, burn);
    const Flow flow = blast_flow(g, A, s.exit, 0.002, 0.030);
    s.blast = decimate(flow.pressure_1m);
    s.jet = decimate(jet_noise(flow, A, rng));
    s.action = action_sound(g, rng);
    // Line up the jet just behind the shock: find where the blast reaches the 1 m probe.
    size_t onset = 0;
    while (s.blast[onset] < 0.1 * peak_of(s.blast)) ++onset;
    onset = onset > 4 ? onset - 4 : 0;
    constexpr std::array<double, kTakes> stretch = {1.0, 0.82, 1.17, 1.38};  // measured blast length varies this much with angle
    for (int k = 0; k < kTakes; ++k) {
        const Signal noise = k ? decimate(jet_noise(flow, A, rng)) : s.jet;
        s.takes[k].assign(noise.size(), 0.0);
        for (size_t i = 0; i < noise.size(); ++i) {
            const double at = onset + i / stretch[k];
            const size_t j = size_t(at);
            if (j + 1 < s.blast.size()) s.takes[k][i] = s.blast[j] + (at - j) * (s.blast[j + 1] - s.blast[j]);
            s.takes[k][i] += i > 6 ? noise[i - 6] : 0;
        }
        s.jets[k] = noise;
    }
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

void finish_game(std::array<Signal, 2>& mix, const Character& c, const std::vector<Round>& rounds, Parts* parts = nullptr) {
    record(mix, kGameRecorder, 0, c.drive_db, parts);
    // Extra punch at the start of every round.
    const double boost = std::pow(10, c.attack_db / 20) - 1;
    Signal punch(mix[0].size(), 1.0);
    for (const Round& r : rounds)
        for (size_t i = 0; i < size_t(0.05 * kRate); ++i)
            if (const size_t at = r.start + size_t(0.004 * kRate) + i; at < punch.size()) punch[at] += boost * std::exp(-double(i) / (0.007 * kRate));
    auto apply = [&](std::array<Signal, 2>& x) { for (auto& ear : x) for (size_t i = 0; i < punch.size(); ++i) ear[i] *= punch[i]; };
    apply(mix);
    // Set the gun's place in the order of power. Peaks that no longer fit are rounded off.
    const double gain = std::pow(10, c.loudness_db / 20) / heard_level(mix, 0.005, 0.405);
    round_off_peaks(mix, gain);
    if (parts) for (auto& part : *parts) { apply(part); round_off_peaks(part, gain); }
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
    auto split = [&](const Shot& s, const std::string& env) {
        Rng rng(1234);
        Impulses echoes = impulses(environment(env, muzzle, ear, true, g.brake, rng));
        if (character) shape_tail(echoes, direct, character->tail_db, character->tail_seconds);
        Impulses first = echoes;
        for (int k = 0; k < kTakes; ++k) for (int d = 0; d < 2; ++d) for (int side = 0; side < 2; ++side)
            for (size_t i = 0; i < first[k][d][side].size(); ++i) {
                const double keep = std::clamp((direct + 0.002 - i / kRate) / 0.0005, 0.0, 1.0);
                first[k][d][side][i] *= keep;
                echoes[k][d][side][i] *= 1 - keep;
            }
        Parts parts{place(s.takes, first), place(s.takes, echoes)};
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
    double reference = 0;
    for (int i = 0; i < variants; ++i) {
        auto shot = split(shots[i], "field")[0];
        if (!i) reference = heard_level(shot, 0.005, 0.025);
        trim_end(shot);
        for (double& v : shot[0]) v *= kPartLevel;
        write_wav(out / ("shot_" + std::to_string(i + 1) + ".wav"), {&shot[0]});
    }
    for (const auto& env : envs) {
        if (env == "dry") continue;
        Parts parts = split(shots[0], env);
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

void render_gun(const Gun& g, const std::vector<std::string>& envs, const std::vector<Position>& positions, const std::filesystem::path& dir, uint32_t seed, int variants, bool game, bool parts) {
    const double A = kPi / 4 * g.bore * g.bore * 0.98;
    const double burn = solve_burn(g, A);
    const bool automatic = g.rounds_per_minute > 0;
    std::vector<Shot> shots;
    for (int i = 0; i < (automatic ? std::max(4, variants) : variants); ++i) shots.push_back(fire(g, A, burn, seed + i));
    const Character* character = nullptr;
    if (game) {
        for (auto& n : kCharacters) if (n.gun == g.name) character = &n.c;
        if (!character) { printf("%s has no game character yet: add it to kCharacters\n", g.name.c_str()); return; }
        for (size_t i = 0; i < shots.size(); ++i) {
            Rng rng((seed + i) * 104729 + 11);
            add_character(shots[i].takes, shots[i].jets, *character, rng);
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
            Impulses crack_scene;
            if (cracks) crack_scene = impulses(environment(env, first.from, pos.ear, false, 0, crack_rng));
            for (const auto& [name, rounds] : strings) {
                Takes takes;
                Signal action, pulses;
                for (const Round& r : rounds) {
                    for (int k = 0; k < kTakes; ++k) add_at(takes[k], r.shot->takes[k], r.start);
                    add_at(action, r.shot->action, r.start);
                    if (const Crack c = crack(g, r.shot->exit.velocity, muzzle, pos.ear); cracks && c.audible) add_at(pulses, c.pulse, r.start + size_t(c.delay * kRate));
                }
                auto mix = place(takes, scene);
                // Action sounds come from just behind the muzzle and are only worth placing for close positions.
                if (!far && !game) {
                    const double r = std::max(0.7, length(pos.ear - Vec{-0.5, 0, 1.5}));
                    for (int ear = 0; ear < 2; ++ear) add_at(mix[ear], action, size_t(r / kSound * kRate) + ear * 5, 1 / r * (ear ? 0.8 : 1.0));
                }
                if (cracks) {
                    const auto extra = place(Takes{pulses, pulses, pulses, pulses}, crack_scene);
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { puts("usage: gunsound OUT_DIR [gun|all] [environment|all] [position|all|assisi] [seed] [variants] [realistic|game]"); return 1; }
    const std::filesystem::path dir = argv[1];
    const std::string gun = argc > 2 ? argv[2] : "all", env = argc > 3 ? argv[3] : "all";
    const std::string position = argc > 4 ? argv[4] : "all";
    const uint32_t seed = argc > 5 ? std::stoul(argv[5]) : 1;
    const int variants = argc > 6 ? std::clamp(std::stoi(argv[6]), 1, 32) : 1;
    const std::string style = argc > 7 ? argv[7] : "realistic";
    if (style != "realistic" && style != "game") { puts("style must be realistic or game"); return 1; }
    const bool game = style == "game";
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
}
