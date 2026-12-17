#include "swizzle.h"

#include <stdio.h>
#include <string.h>

static SwzFusionOp make_fusion(const char *name, SwzFusionKind kind,
                               int m, int n, int k, double payload) {
    SwzFusionOp op;
    memset(&op, 0, sizeof(op));
    strncpy(op.name, name, sizeof(op.name) - 1);
    op.kind = kind;
    op.m = m; op.n = n; op.k = k;
    op.element_bytes = 2;
    op.participants = 4;
    op.payload_bytes = payload; /* per-rank mean dynamic traffic for EP */
    op.payload_p95_bytes = payload > 0.0 ? payload * 1.35 : 0.0;
    op.sigma = (kind == SWZ_DISPATCH_GEMM || kind == SWZ_GEMM_COMBINE)
                   ? SWZ_SIGMA_EP : SWZ_SIGMA_TP1D;
    op.dataflow = SWZ_DATAFLOW_OS;
    op.split_dim = '\0'; /* let the matcher search valid m/n or k mappings */
    return op;
}

int main(void) {
    /* All demos share the same physical 2x2 submesh so the printed differences
     * come from sigma/dataflow/communication structure, not hardware inputs. */
    SwzMesh mesh = {
        .rows = 2, .cols = 2,
        .link_bandwidth_bytes_s = 64e9,
        .startup_s = 80e-9,
        .peak_flops_s = 2e12,
        .sram_bytes = 256 * 1024 * 1024,
        .inflight_limit = 8
    };
    /* Serpentine Hamiltonian order for the 2x2 grid. */
    SwzRankCoord ranks[4] = {
        {0, 0, 0}, {1, 0, 1}, {2, 1, 1}, {3, 1, 0}
    };
    SwzIR1 ir1 = swz_make_ir1(&mesh, ranks, 4);
    SwzGraph graph;
    swz_graph_init(&graph);

    /* A 1D TP example: the matcher is free to pick a legal m/n all-gather split. */
    SwzFusionOp ag = make_fusion("ag_gemm_0", SWZ_AG_GEMM, 1024, 1024, 4096, 0.0);
    /* Three 2D TP dataflows; the same GEMM shape exposes dataflow trade-offs. */
    SwzFusionOp tp2d = make_fusion("tp2d_os_0", SWZ_AG_GEMM, 4096, 4096, 4096, 0.0);
    tp2d.sigma = SWZ_SIGMA_TP2D;
    tp2d.dataflow = SWZ_DATAFLOW_OS;
    SwzFusionOp tp2d_is = make_fusion("tp2d_is_0", SWZ_AG_GEMM, 4096, 4096, 4096, 0.0);
    tp2d_is.sigma = SWZ_SIGMA_TP2D;
    tp2d_is.dataflow = SWZ_DATAFLOW_IS;
    SwzFusionOp tp2d_ws = make_fusion("tp2d_ws_0", SWZ_AG_GEMM, 4096, 4096, 4096, 0.0);
    tp2d_ws.sigma = SWZ_SIGMA_TP2D;
    tp2d_ws.dataflow = SWZ_DATAFLOW_WS;
    /* EP has personalized/dynamic traffic and a separate p95 estimate. */
    SwzFusionOp moe = make_fusion("moe_dispatch_0", SWZ_DISPATCH_GEMM, 2048, 4096, 1024, 8e6);
    moe.experts = 8;
    swz_graph_add_node(&graph, "ag_gemm_0", SWZ_NODE_FUSION, &ag);
    swz_graph_add_node(&graph, "tp2d_os_0", SWZ_NODE_FUSION, &tp2d);
    swz_graph_add_node(&graph, "tp2d_is_0", SWZ_NODE_FUSION, &tp2d_is);
    swz_graph_add_node(&graph, "tp2d_ws_0", SWZ_NODE_FUSION, &tp2d_ws);
    swz_graph_add_node(&graph, "moe_dispatch_0", SWZ_NODE_FUSION, &moe);
    swz_graph_add_node(&graph, "gemm0", SWZ_NODE_GEMM, NULL);
    swz_graph_add_node(&graph, "ag0", SWZ_NODE_ALLGATHER, NULL);
    swz_graph_add_edge(&graph, "ag0", "gemm0");
    swz_graph_add_edge(&graph, "gemm0", "ag_gemm_0");

    int count = swz_graph_optimize(&graph, &ir1);
    printf("C11 Mesh Overlap Schedule prototype\n");
    printf("ring feasible on %dx%d mesh: %s\n", mesh.rows, mesh.cols,
           swz_is_ring_feasible(&mesh) ? "yes" : "no");
    printf("raw GEMM-collective fusion opportunities: %d\n",
           swz_graph_count_fusion_opportunities(&graph));
    printf("optimized fusion nodes: %d\n", count);
    for (int i = 0; i < graph.node_count; ++i) {
        if (graph.nodes[i].optimized) {
            printf("%s (%s): ", graph.nodes[i].name,
                   swz_kind_name(graph.nodes[i].fusion.kind));
            swz_print_plan(&graph.nodes[i].selected);
        }
    }
    return 0;
}
