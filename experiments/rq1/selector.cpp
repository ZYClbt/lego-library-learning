// Exact one-toggle greedy search. Packing is independent across designs.
// Keep the original offer order, definition costs and first-wins tie breaking.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

using namespace std;

struct Offer {
    int rule, gain, size;
    uint32_t helpers;
    array<int, 4> nodes;

    bool available(const vector<char>& enabled, uint32_t mask, int flip) const {
        return (enabled[rule] != (rule == flip)) && !(helpers & ~mask);
    }

    bool overlaps(const vector<char>& occupied) const {
        for (int i = 0; i < size; ++i)
            if (occupied[nodes[i]]) return true;
        return false;
    }

    void assign(vector<char>& occupied) const {
        for (int i = 0; i < size; ++i) occupied[nodes[i]] = true;
    }
};

struct Design {
    vector<Offer> offers;
    vector<int> changes;
    int num_nodes = 0;
    int gain = 0;

    // For each possible toggle, only the suffix starting at the first
    // changed acceptance can alter the packed gain. Prefix nodes stay taken.
    void refresh(const vector<char>& enabled, int rules, uint32_t mask,
                 vector<int>& totals) {
        for (size_t i = 0; i < changes.size(); ++i) totals[i] -= changes[i];
        vector<char> occupied(num_nodes), visited(enabled.size()), alternate(num_nodes);
        fill(changes.begin(), changes.end(), 0);
        gain = 0;
        for (size_t i = 0; i < offers.size(); ++i) {
            const auto& hit = offers[i];
            if (hit.overlaps(occupied)) continue;
            auto evaluate = [&](int flip) {
                if (visited[flip]) return;
                visited[flip] = true;
                alternate = occupied;
                uint32_t alternate_mask = mask;
                if (flip >= rules) alternate_mask ^= 1u << (flip - rules);
                int value = gain;
                for (size_t j = i; j < offers.size(); ++j) {
                    const auto& candidate = offers[j];
                    if (candidate.available(enabled, alternate_mask, flip) &&
                        !candidate.overlaps(alternate)) {
                        candidate.assign(alternate);
                        value += candidate.gain;
                    }
                }
                changes[flip] = value;
            };
            uint32_t missing = hit.helpers & ~mask;
            if (!missing) {
                evaluate(hit.rule);
                if (enabled[hit.rule]) {
                    for (uint32_t bits = hit.helpers; bits; bits &= bits - 1)
                        evaluate(rules + __builtin_ctz(bits));
                    hit.assign(occupied);
                    gain += hit.gain;
                }
            } else if (enabled[hit.rule] && !(missing & (missing - 1))) {
                evaluate(rules + __builtin_ctz(missing));
            }
        }
        for (size_t i = 0; i < changes.size(); ++i) {
            if (visited[i]) changes[i] -= gain;
            totals[i] += changes[i];
        }
    }
};

int gamma_bits(unsigned n) {
    return 2 * (31 - __builtin_clz(n + 1)) + 1;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int rules, helpers, rows, offers, overhead;
    cin >> rules >> helpers >> rows >> offers >> overhead;
    const int n = rules + helpers;
    vector<int> cost(n), changes(n);
    vector<char> enabled(n);
    int nr = 0, nh = 0;
    uint32_t mask = 0;
    for (int i = 0; i < n; ++i) {
        int flag;
        cin >> cost[i] >> flag;
        enabled[i] = flag;
        if (flag && i < rules) ++nr;
        if (flag && i >= rules) {
            ++nh;
            mask |= 1u << (i - rules);
        }
    }
    vector<Design> designs(rows);
    vector<vector<int>> affected(n);
    for (int i = 0; i < offers; ++i) {
        Offer hit{};
        int row;
        cin >> hit.rule >> hit.helpers >> hit.gain >> row >> hit.size;
        assert(hit.size <= 4);
        auto& design = designs[row];
        for (int k = 0; k < hit.size; ++k) {
            cin >> hit.nodes[k];
            design.num_nodes = max(design.num_nodes, hit.nodes[k] + 1);
        }
        design.offers.push_back(hit);
        affected[hit.rule].push_back(row);
        for (uint32_t bits = hit.helpers; bits; bits &= bits - 1)
            affected[rules + __builtin_ctz(bits)].push_back(row);
    }
    for (auto& indices : affected) {
        sort(indices.begin(), indices.end());
        indices.erase(unique(indices.begin(), indices.end()), indices.end());
    }
    auto header = [&](int r, int h) {
        return gamma_bits(r) + gamma_bits(h) - 2 + (h ? overhead : 0);
    };
    int score = -header(nr, nh);
    for (int i = 0; i < n; ++i) if (enabled[i]) score -= cost[i];
    for (auto& design : designs) {
        design.changes.resize(n);
        design.refresh(enabled, rules, mask, changes);
        score += design.gain;
    }
    // The all-candidates initialization can exceed the 8-bit wire capacity.
    // If its local optimum is still too large, project it onto the feasible
    // set by minimum-loss deletions, then resume feasible improving moves.
    constexpr int capacity = 1 << 8;
    bool repairing = false;
    while (true) {
        bool remove_only = repairing && nr > capacity;
        int best = remove_only ? numeric_limits<int>::min() : 0;
        int winner = -1;
        for (int i = 0; i < n; ++i) {
            if (remove_only && (i >= rules || !enabled[i])) continue;
            if (repairing && nr == capacity && i < rules && !enabled[i]) continue;
            int step = enabled[i] ? -1 : 1;
            int next_header = header(nr + (i < rules ? step : 0), nh + (i >= rules ? step : 0));
            int delta = changes[i] - step * cost[i] + header(nr, nh) - next_header;
            if (delta > best) {
                best = delta;
                winner = i;
            }
        }
        if (winner < 0) {
            if (nr <= capacity) break;
            repairing = true;
            cerr << "Pruning " << nr - capacity << " rules to fit 8-bit IDs\n";
            continue;
        }
        score += best;
        enabled[winner] ^= 1;
        int step = enabled[winner] ? 1 : -1;
        if (winner < rules) nr += step;
        else {
            nh += step;
            mask ^= 1u << (winner - rules);
        }
        for (int row : affected[winner])
            designs[row].refresh(enabled, rules, mask, changes);
    }
    cout << score;
    for (int i = 0; i < n; ++i) if (enabled[i]) cout << ' ' << i;
    cout << '\n';
}
