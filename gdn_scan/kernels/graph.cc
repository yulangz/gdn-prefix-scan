// Optional adapter for the fixed FROST experiment. Only a clone is mutated.
// Based on the study's field_swap.cc; retain incoming/outgoing dependencies.
#include <cuda.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include <unordered_map>

namespace {
struct Clone {
    CUgraph graph = nullptr;
    ~Clone() { if (graph) cuGraphDestroy(graph); }
};

#define CALL(x) do { CUresult status = (x); if (status != CUDA_SUCCESS) return int(status); } while (0)

int replace(CUgraph original, int count, CUgraph* children, CUgraphExec* result) {
    if (!original || !children || !result || (count != 1 && count != 3)) return -1;
    Clone copy;
    CALL(cuGraphClone(&copy.graph, original));
    size_t n = 0;
    CALL(cuGraphGetNodes(copy.graph, nullptr, &n));
    std::vector<CUgraphNode> nodes(n), chains;
    std::unordered_map<CUgraphNode, size_t> preceding;
    CALL(cuGraphGetNodes(copy.graph, nodes.data(), &n));
    auto seen = [&](CUgraphNode v) {
        return preceding.count(v) != 0;
    };
    // The source capture is single-stream. Enumerating nodes alone does
    // not identify forward, forward recompute and reverse in that order.
    while (preceding.size() != n) {
        size_t before = preceding.size();
        for (auto node : nodes) {
            if (seen(node)) continue;
            size_t k = 0;
            CALL(cuGraphNodeGetDependencies(node, nullptr, nullptr, &k));
            std::vector<CUgraphNode> deps(k);
            std::vector<CUgraphEdgeData> edges(k);
            if (k) CALL(cuGraphNodeGetDependencies(node, deps.data(), edges.data(), &k));
            if (!std::all_of(deps.begin(), deps.end(), seen)) continue;
            auto &level = preceding[node];
            for (auto dep : deps) level = std::max(level, preceding.at(dep));
            CUgraphNodeType t;
            CALL(cuGraphNodeGetType(node, &t));
            if (t != CU_GRAPH_NODE_TYPE_KERNEL) continue;
            CUDA_KERNEL_NODE_PARAMS params{};
            CALL(cuGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            CALL(cuFuncGetName(&name, params.func));
            if (name && std::strstr(name, "frost_state_chain")) {
                // All substituted calls share scratch, so they must be ordered by edges.
                if (level != chains.size()) return -6;
                chains.push_back(node);
                ++level;
            }
        }
        if (preceding.size() == before) return -2;
    }
    if (chains.size() != size_t(count)) return -3;
    for (int i = 0; i < count; ++i) {
        auto old = chains[i];
        size_t left = 0, right = 0;
        CALL(cuGraphNodeGetDependencies(old, nullptr, nullptr, &left));
        CALL(cuGraphNodeGetDependentNodes(old, nullptr, nullptr, &right));
        if (!left || !right || !children[i]) return -4;
        std::vector<CUgraphNode> src(left), dst(right);
        std::vector<CUgraphEdgeData> in(left), out(right);
        CALL(cuGraphNodeGetDependencies(old, src.data(), in.data(), &left));
        CALL(cuGraphNodeGetDependentNodes(old, dst.data(), out.data(), &right));
        CUgraphNode child;
        CALL(cuGraphAddChildGraphNode(&child, copy.graph, nullptr, 0, children[i]));
        std::vector<CUgraphNode> to(left, child), from(right, child);
        CALL(cuGraphAddDependencies(copy.graph, src.data(), to.data(), in.data(), left));
        CALL(cuGraphAddDependencies(copy.graph, from.data(), dst.data(), out.data(), right));
        CALL(cuGraphDestroyNode(old));
    }
    CALL(cuGraphInstantiate(result, copy.graph, 0));
    return 0;
}
} // namespace

extern "C" int substitute(CUgraph g, int n, CUgraph* children, CUgraphExec* out) noexcept {
    try { return replace(g,n,children,out); }
    catch (...) { return -5; }
}
extern "C" int play(CUgraphExec g, CUstream s) { return int(cuGraphLaunch(g, s)); }
extern "C" int release(CUgraphExec g) { return int(cuGraphExecDestroy(g)); }
