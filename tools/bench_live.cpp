// Times live playback: loading a gun, moving a place's echo, and the cost of one block of sound.
// Build: g++ -std=c++20 -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp-simd -pthread -o bench_live tools/bench_live.cpp
#define main gunsound_main
#include "../gunsound_prototype.cpp"
#undef main
#include <chrono>

using Clock = std::chrono::steady_clock;
double micros(Clock::time_point from) { return std::chrono::duration<double, std::micro>(Clock::now() - from).count(); }

void show(const std::string& what, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = 0;
    for (double x : v) mean += x / v.size();
    printf("%-42s mean %8.1f  median %8.1f  99%% %8.1f  worst %8.1f us\n", what.c_str(), mean, v[v.size() / 2], v[size_t(v.size() * 0.99)], v.back());
}

int main() {
    const Vec muzzle{0, 0, 1.5}, ear = kPositions[0].ear;
    const auto& character = *std::find_if(kCharacters.begin(), kCharacters.end(), [](const auto& c) { return c.gun == "carbine_556"; });
    const auto& settings = *std::find_if(kGuns.begin(), kGuns.end(), [&](auto& g) { return g.name == character.gun; });
    auto from = Clock::now();
    const LiveStage stage;
    stage.around(settings.brake);
    printf("%.0f ms once for the field that guns are prepared in\n", micros(from) / 1000);
    from = Clock::now();
    const LiveGun gun = prepare(settings, character.c, 1, stage);
    printf("%s: %.0f ms to prepare, %.2f MB\nOne block is %.1f ms of sound.\n", settings.name.c_str(), micros(from) / 1000, gun.bytes() / 1e6, kBlock / kRate * 1000);
    for (const char* name : {"field", "forest", "valley"}) {
        Rng rng(1234);
        Scene scene = scenery(name, muzzle, ear, true, 0, rng);
        LiveEcho echo;
        std::vector<double> traced, built;
        for (int i = 0; i < 9; ++i) {
            from = Clock::now(); scene.move(muzzle, {30.0 + i, 12, 1.6}); traced.push_back(micros(from));
            from = Clock::now(); echo.build(scene.response()); built.push_back(micros(from));
        }
        printf("%s, echo %.1f MB\n", name, echo.bytes() / 1e6);
        show("  listener moved: trace", traced);
        show("  listener moved: build the echo", built);
        for (int guns : {0, 1, 10, 50}) {
            auto mixer = std::make_unique<LiveMixer>(echo);
            std::array<float, kBlock> dry, left, right;
            const double gap = 60.0 / 800 * kRate;
            std::vector<double> next(guns), times;
            for (int k = 0; k < guns; ++k) next[k] = k * gap / guns;
            int most = 0;
            for (int i = 0; i < 1500; ++i) {
                from = Clock::now();
                for (double& at : next) if (at < (i + 1.0) * kBlock) { mixer->fire(gun, rng, int(at) - i * kBlock); at += gap; }
                mixer->block(dry.data(), left.data(), right.data());
                if (i > 100) times.push_back(micros(from));
                most = std::max(most, mixer->playing());
            }
            show("  " + std::to_string(guns) + " guns at 800 rpm, " + std::to_string(most) + " shots at once", times);
        }
    }
}
