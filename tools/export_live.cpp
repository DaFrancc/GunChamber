// Writes what web/index.html needs for its live style: live_<gun>.wav and place_<place>.wav (32-bit float, laid out as
// web/live.js reads them), and prints the constants LIVE and SEND in web/index.html.
// Build: g++ -std=c++20 -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp-simd -pthread -o export_live tools/export_live.cpp
// Run:   ./export_live web
#define main gunsound_main
#include "../gunsound_prototype.cpp"
#undef main

void write_floats(const std::filesystem::path& path, const std::vector<float>& v) {
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto x) { out.write(reinterpret_cast<const char*>(&x), sizeof x); };
    const uint32_t bytes = uint32_t(v.size() * 4);
    out << "RIFF"; put(uint32_t(36 + bytes));
    out << "WAVEfmt "; put(uint32_t(16)); put(uint16_t(3)); put(uint16_t(1)); put(uint32_t(48000)); put(uint32_t(192000)); put(uint16_t(4)); put(uint16_t(32));
    out << "data"; put(bytes);
    out.write(reinterpret_cast<const char*>(v.data()), bytes);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: export_live OUT_DIR\n"); return 1; }
    const std::filesystem::path dir = argv[1];
    std::filesystem::create_directories(dir);
    const Vec muzzle{0, 0, 1.5}, ear = kPositions[0].ear;
    auto place = [&](const std::string& name) { Rng rng(1234); Scene s = scenery(name, muzzle, ear, true, 0, rng); s.move(muzzle, ear); return s.response(); };
    auto character = [](const std::string& name) -> const Character& { for (auto& n : kCharacters) if (n.gun == name) return n.c; throw std::runtime_error(name); };
    const Response field = place("field");
    // A place is the echo's answer to one click: [long left, long right, short left, short right].
    for (std::string name : {"field", "forest", "valley", "urban", "indoor"}) {
        const Response r = place(name);
        LiveEcho echo;
        std::array<std::vector<float>, 4> sides;
        for (int in = 0; in < 2; ++in) {
            echo.build(r);
            for (size_t at = 0; at < r.trains[0][0].size(); at += kBlock) {
                std::array<float, kBlock> a{}, b{}, left, right;
                if (at == 0) (in ? b : a)[0] = 1;
                echo.play(a.data(), b.data(), left.data(), right.data());
                sides[2 * in].insert(sides[2 * in].end(), left.begin(), left.end());
                sides[2 * in + 1].insert(sides[2 * in + 1].end(), right.begin(), right.end());
            }
        }
        float loudest = 0;
        for (auto& s : sides) for (float x : s) loudest = std::max(loudest, std::fabs(x));
        size_t end = sides[0].size();
        while (end > 1024 && std::all_of(sides.begin(), sides.end(), [&](auto& s) { return std::fabs(s[end - 1]) < loudest * 1e-5f; })) --end;
        std::vector<float> all;
        for (auto& s : sides) all.insert(all.end(), s.begin(), s.begin() + end);
        write_floats(dir / ("place_" + name + ".wav"), all);
    }
    const LiveGun standard(kGuns[0], character(kGuns[0].name), 1);
    const Biquad b = Biquad::make(false, kGameRecorder.low_pass, kRate);
    printf("LIVE={\"finish\": %.9g, \"loudness\": %.9g, \"b0\": %.9g, \"b1\": %.9g, \"b2\": %.9g, \"a1\": %.9g, \"a2\": %.9g}\nSEND={", standard.finish, standard.loudness, b.b0, b.b1, b.b2, b.a1, b.a2);
    for (auto& g : kGuns) {
        LiveGun gun(g, character(g.name), 1);
        tune_echo(gun, field, standard.finish, standard.loudness);
        std::vector<float> all;
        for (auto* v : {&gun.steady, &gun.press, &gun.volume}) all.insert(all.end(), v->begin(), v->end());
        for (auto& v : gun.rough) all.insert(all.end(), v.begin(), v.end());
        write_floats(dir / ("live_" + g.name + ".wav"), all);
        printf("%s\"%s\": [%.4f, %d]", &g == &kGuns[0] ? "" : ", ", g.name.c_str(), gun.send, int(gun.rings));
    }
    printf("}\n");
}
