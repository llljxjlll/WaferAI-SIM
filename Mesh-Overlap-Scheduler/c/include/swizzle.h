#ifndef SWIZZLE_H
#define SWIZZLE_H

/*
 * C11 图接口；通过 POSIX 适配器调用统一的论文 Python 搜索器。
 * FusionOp -> IR0 -> IR1 -> SwizzlePlan，计划保存每轴 d/S/B/b。
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SWZ_MAX_NODES 32
#define SWZ_MAX_EDGES 64
#define SWZ_MAX_SCHEDULE 64

typedef enum {
    SWZ_AG_GEMM,
    SWZ_GEMM_RS,
    SWZ_GEMM_AR,
    SWZ_DISPATCH_GEMM,
    SWZ_GEMM_COMBINE
} SwzFusionKind;

/* sigma records the logical parallelization family that produced the graph. */
typedef enum {
    SWZ_SIGMA_TP1D,
    SWZ_SIGMA_TP2D,
    SWZ_SIGMA_EP
} SwzSigma;

/* mu is an overlap mechanism, not an independent workload choice. */
typedef enum {
    SWZ_MU_RHO,       /* neighbor rotation / bidirectional brigade */
    SWZ_MU_PI,        /* route-aware endpoint task reordering */
    SWZ_MU_EPSILON    /* S partial collectives */
} SwzMu;

typedef enum {
    SWZ_DATAFLOW_OS,
    SWZ_DATAFLOW_IS,
    SWZ_DATAFLOW_WS
} SwzDataflow;

typedef enum {
    SWZ_RING_1D,
    SWZ_ROW_COLUMN_2D,
    SWZ_MOE_2STAGE_A2A
} SwzPattern;

typedef struct {
    int rows;
    int cols;
    double link_bandwidth_bytes_s;
    double startup_s;
    double peak_flops_s;
    size_t sram_bytes;
    int inflight_limit;
    double link_bw_x; /* 0 means use link_bandwidth_bytes_s */
    double link_bw_y;
    int max_slices;   /* 0 selects canonical default */
    int max_buffers;
} SwzMesh;

typedef struct {
    char name[48];
    SwzFusionKind kind;
    int m;
    int n;
    int k;
    int element_bytes;
    int participants;
    double payload_bytes;
    double payload_p95_bytes;
    SwzSigma sigma;
    SwzDataflow dataflow;
    char split_dim; /* m/n/k for TP1D; ignored for TP2D */
    char sigma_comm[8]; /* empty=search legal states, "bottom"=AR */
    int experts;        /* EP requires explicit expert count */
} SwzFusionOp;

typedef struct {
    SwzFusionOp fusion;
    double flops;
    double comm_bytes_per_member;
} SwzIR0;

typedef struct {
    int rank;
    int row;
    int col;
} SwzRankCoord;

typedef struct {
    SwzMesh mesh;
    SwzRankCoord ranks[SWZ_MAX_NODES];
    int rank_count;
    double equivalent_bandwidth_bytes_s;
} SwzIR1;

typedef struct {
    int step;
    int rank;
    int row;
    int col;
    int chunk;
    char action[40];
} SwzScheduleEntry;

typedef struct {
    SwzPattern pattern;
    char split_dim;
    int tile;
    int num_chunks;
    int tile_m;
    int tile_n;
    int tile_k;
    double t_comp_s;
    double t_comm_s;
    double t_pro_s;
    double t_epi_s;
    double total_time_s;
    double objective_s;
    double port_utilization;
    double complexity;
    double equivalent_bandwidth_bytes_s;
    int feasible;
    int phi;
    SwzMu mu_x;
    SwzMu mu_y;
    SwzDataflow dataflow;
    int slice_count;
    char axis_order[3];
    char split_dims[8];
    double phase_bandwidth_bytes_s;
    double communication_bytes_per_die;
    double compute_flops_per_die;
    double average_hops;
    size_t initial_memory_bytes_per_die;
    size_t working_set_bytes_per_die;
    int sync_count;
    SwzScheduleEntry schedule[SWZ_MAX_SCHEDULE];
    int schedule_count;
    char sigma_comm[8];
    char slicing_dim[2];
    int slices_y;
    int buffers[2];
    double block_bytes[2];
    double head_tail_s;
    double order_delay_s;
    int partitions_pruned;
    int structures_pruned;
} SwzPlan;

typedef enum {
    SWZ_NODE_GEMM,
    SWZ_NODE_ALLGATHER,
    SWZ_NODE_REDUCESCATTER,
    SWZ_NODE_ALLREDUCE,
    SWZ_NODE_ALLTOALL,
    SWZ_NODE_FUSION
} SwzNodeKind;

typedef struct {
    char name[48];
    SwzNodeKind kind;
    SwzFusionOp fusion;
    int has_fusion;
    SwzPlan selected;
    int optimized;
} SwzGraphNode;

typedef struct {
    SwzGraphNode nodes[SWZ_MAX_NODES];
    int node_count;
    int edge_source[SWZ_MAX_EDGES];
    int edge_target[SWZ_MAX_EDGES];
    int edge_count;
} SwzGraph;

const char *swz_kind_name(SwzFusionKind kind);
const char *swz_pattern_name(SwzPattern pattern);
const char *swz_mu_name(SwzMu mu);
const char *swz_dataflow_name(SwzDataflow dataflow);
int swz_is_ring_feasible(const SwzMesh *mesh);
SwzIR0 swz_make_ir0(const SwzFusionOp *fusion);
SwzIR1 swz_make_ir1(const SwzMesh *mesh, const SwzRankCoord *ranks, int rank_count);
int swz_choose_plan(const SwzIR0 *ir0, const SwzIR1 *ir1, SwzPlan *out_plan);

void swz_graph_init(SwzGraph *graph);
int swz_graph_add_node(SwzGraph *graph, const char *name, SwzNodeKind kind,
                       const SwzFusionOp *fusion_or_null);
int swz_graph_add_edge(SwzGraph *graph, const char *source, const char *target);
int swz_graph_count_fusion_opportunities(const SwzGraph *graph);
int swz_graph_optimize(SwzGraph *graph, const SwzIR1 *ir1);
void swz_print_plan(const SwzPlan *plan);

#ifdef __cplusplus
}
#endif

#endif
