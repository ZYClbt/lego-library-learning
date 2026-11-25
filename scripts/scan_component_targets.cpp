// Scan a CSR-batched split for a frozen dictionary of port-labelled three-part motifs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <vector>

using Port = std::array<int, 4>;
struct Arm { int type; std::vector<Port> ports; };
struct Target { int center; Arm arms[2]; };
struct Link { int neighbor; std::vector<Port> ports; };

extern "C" void scan(const char* spec, int64_t graphs, const int64_t* nodes, const int64_t* edges,
                     const int32_t* types, const int32_t* endpoints, const uint8_t* kind,
                     const double* yaw, const uint8_t* flip, const uint8_t* rotated,
                     int64_t* support, int64_t* census) {
    std::ifstream input(spec);
    int count;
    input >> count;
    std::vector<Target> targets(count);
    std::map<int, std::vector<int>> by_center;
    for (int i = 0; i < count; ++i) {
        input >> targets[i].center;
        by_center[targets[i].center].push_back(i);
        for (auto& arm : targets[i].arms) {
            int ports;
            input >> arm.type >> ports;
            arm.ports.resize(ports);
            for (auto& port : arm.ports) for (auto& x : port) input >> x;
        }
    }
    for (int64_t g = 0; g < graphs; ++g) {
        const auto n = nodes[g+1] - nodes[g], e = edges[g+1] - edges[g];
        const auto* labels = types + nodes[g];
        int64_t studs = 0;
        for (auto j = edges[g]; j < edges[g+1]; ++j) studs += kind[j] <= 1;
        const bool small = n >= 8 && n <= 30 && e > 0 && 5*studs >= 4*e;
        census[0]++; census[1] += small;
        bool possible = false;
        for (int i = 0; i < n && !possible; ++i) possible = by_center.count(labels[i]);
        if (!possible) continue;
        std::vector<std::map<int, std::vector<Port>>> adj(n);
        for (auto j = edges[g]; j < edges[g+1]; ++j) {
            const int32_t* p = endpoints + 4*j;
            double deg = std::fmod(yaw[j] * (180.0 / std::acos(-1.0)), 360.);
            if (deg < 0) deg += 360.;
            const bool usable = kind[j] == 0 && !flip[j] && !rotated[j];
            int angle = usable ? static_cast<int>(std::nearbyint(deg * 10)) % 3600 : -1;
            adj[p[0]][p[2]].push_back({0,p[1],p[3],angle});
            adj[p[2]][p[0]].push_back({1,p[3],p[1],angle});
        }
        std::vector<bool> found(count);
        for (int center = 0; center < n; ++center) {
            auto target_ids = by_center.find(labels[center]);
            if (target_ids == by_center.end()) continue;
            for (auto& entry : adj[center]) std::sort(entry.second.begin(),entry.second.end());
            for (int i : target_ids->second) {
                if (found[i]) continue;
                std::vector<int> match[2];
                for (int side = 0; side < 2; ++side) {
                    auto& arm = targets[i].arms[side];
                    for (const auto& [node, ports] : adj[center])
                        if (labels[node] == arm.type && ports == arm.ports) match[side].push_back(node);
                }
                for (int a : match[0]) for (int b : match[1])
                    if (a != b && !adj[a].count(b)) found[i] = true;
            }
        }
        bool any = false;
        for (int i = 0; i < count; ++i) if (found[i]) {
            ++support[2*i]; support[2*i+1] += small; any = true;
        }
        census[2] += any; census[3] += any && small;
    }
}
