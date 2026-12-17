#define _POSIX_C_SOURCE 200809L
#include "swizzle.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifndef SWZ_PAPER_SCHEDULER
#error "Build using CMake to configure the canonical scheduler path"
#endif
const char *swz_kind_name(SwzFusionKind kind) {
    switch (kind) {
        case SWZ_AG_GEMM: return "AG_GEMM";
        case SWZ_GEMM_RS: return "GEMM_RS";
        case SWZ_GEMM_AR: return "GEMM_AR";
        case SWZ_DISPATCH_GEMM: return "DISPATCH_GEMM";
        case SWZ_GEMM_COMBINE: return "GEMM_COMBINE";
    }
    return "UNKNOWN";
}

const char *swz_pattern_name(SwzPattern pattern) {
    switch (pattern) {
        case SWZ_RING_1D: return "ring_1d";
        case SWZ_ROW_COLUMN_2D: return "row_column_2d";
        case SWZ_MOE_2STAGE_A2A: return "moe_2stage_a2a";
    }
    return "unknown";
}

const char *swz_mu_name(SwzMu mu) {
    switch (mu) {
        case SWZ_MU_RHO: return "rho";
        case SWZ_MU_PI: return "pi";
        case SWZ_MU_EPSILON: return "epsilon";
    }
    return "unknown";
}

const char *swz_dataflow_name(SwzDataflow dataflow) {
    switch (dataflow) {
        case SWZ_DATAFLOW_OS: return "OS";
        case SWZ_DATAFLOW_IS: return "IS/LS";
        case SWZ_DATAFLOW_WS: return "WS/RS";
    }
    return "unknown";
}

/* A rectangle has a nearest-neighbor Hamiltonian cycle iff area is even and
 * neither dimension is one. This constant-time rule prunes ring candidates. */
int swz_is_ring_feasible(const SwzMesh *mesh) {
    return mesh->rows >= 2 && mesh->cols >= 2 &&
           ((mesh->rows * mesh->cols) % 2 == 0);
}


void swz_graph_init(SwzGraph *graph) { memset(graph, 0, sizeof(*graph)); }

static int find_node(const SwzGraph *graph, const char *name) {
    for (int i = 0; i < graph->node_count; ++i)
        if (strcmp(graph->nodes[i].name, name) == 0) return i;
    return -1;
}

int swz_graph_add_node(SwzGraph *graph, const char *name, SwzNodeKind kind,
                       const SwzFusionOp *fusion_or_null) {
    if (graph->node_count >= SWZ_MAX_NODES || find_node(graph, name) >= 0) return 0;
    SwzGraphNode *node = &graph->nodes[graph->node_count++];
    memset(node, 0, sizeof(*node));
    strncpy(node->name, name, sizeof(node->name) - 1);
    node->kind = kind;
    if (fusion_or_null) { node->fusion = *fusion_or_null; node->has_fusion = 1; }
    return 1;
}

int swz_graph_add_edge(SwzGraph *graph, const char *source, const char *target) {
    int s = find_node(graph, source), t = find_node(graph, target);
    if (s < 0 || t < 0 || graph->edge_count >= SWZ_MAX_EDGES) return 0;
    graph->edge_source[graph->edge_count] = s;
    graph->edge_target[graph->edge_count] = t;
    graph->edge_count++;
    return 1;
}

static int is_collective_node(SwzNodeKind kind) {
    return kind == SWZ_NODE_ALLGATHER || kind == SWZ_NODE_REDUCESCATTER ||
           kind == SWZ_NODE_ALLREDUCE || kind == SWZ_NODE_ALLTOALL;
}

int swz_graph_count_fusion_opportunities(const SwzGraph *graph) {
    int count = 0;
    for (int i = 0; i < graph->edge_count; ++i) {
        const SwzGraphNode *a = &graph->nodes[graph->edge_source[i]];
        const SwzGraphNode *b = &graph->nodes[graph->edge_target[i]];
        if ((a->kind == SWZ_NODE_GEMM && is_collective_node(b->kind)) ||
            (b->kind == SWZ_NODE_GEMM && is_collective_node(a->kind))) ++count;
    }
    return count;
}

int swz_graph_optimize(SwzGraph *graph, const SwzIR1 *ir1) {
    int optimized = 0;
    for (int i = 0; i < graph->node_count; ++i) {
        SwzGraphNode *node = &graph->nodes[i];
        if (!node->has_fusion) continue;
        SwzIR0 ir0 = swz_make_ir0(&node->fusion);
        if (swz_choose_plan(&ir0, ir1, &node->selected)) {
            node->optimized = 1;
            ++optimized;
        }
    }
    return optimized;
}


/* The authoritative cost model is paper_scheduler.py. This POSIX adapter uses
 * anonymous files and exec with argv, never a shell or command interpolation. */
static int is_moe(SwzFusionKind kind) {
    return kind == SWZ_DISPATCH_GEMM || kind == SWZ_GEMM_COMBINE;
}

SwzIR0 swz_make_ir0(const SwzFusionOp *fusion) {
    SwzIR0 result;
    memset(&result, 0, sizeof(result));
    result.fusion = *fusion;
    result.flops = 2.0 * fusion->m * fusion->n * fusion->k;
    /* Volumes are partition-dependent and are derived by the shared engine. */
    return result;
}

SwzIR1 swz_make_ir1(const SwzMesh *mesh, const SwzRankCoord *ranks, int count) {
    SwzIR1 result;
    memset(&result, 0, sizeof(result));
    result.mesh = *mesh;
    result.rank_count = count < SWZ_MAX_NODES ? count : SWZ_MAX_NODES;
    for (int i = 0; i < result.rank_count; ++i) result.ranks[i] = ranks[i];
    result.equivalent_bandwidth_bytes_s = mesh->link_bandwidth_bytes_s;
    return result;
}

static void emit_partition(FILE *f, const char *comp, const char *comm, int *first) {
    fprintf(f, "%s{\"sigma_comp\":[", *first ? "" : ",");
    *first = 0;
    for (size_t i = 0; i < strlen(comp); ++i)
        fprintf(f, "%s\"%c\"", i ? "," : "", comp[i]);
    fprintf(f, "],\"sigma_comm\":");
    if (!comm) fprintf(f, "null}");
    else {
        fprintf(f, "[");
        for (size_t i = 0; i < strlen(comm); ++i)
            fprintf(f, "%s\"%c\"", i ? "," : "", comm[i]);
        fprintf(f, "]}");
    }
}

static void request_partitions(FILE *f, const SwzFusionOp *op) {
    int first = 1;
    fprintf(f, ",\"partitions\":[");
    if (op->sigma == SWZ_SIGMA_EP || is_moe(op->kind)) {
        emit_partition(f, "e", "t", &first);
        emit_partition(f, "en", "tk", &first);
        emit_partition(f, "ek", "tn", &first);
    } else if (op->sigma == SWZ_SIGMA_TP2D) {
        if (op->dataflow == SWZ_DATAFLOW_OS) emit_partition(f, "mn", "k", &first);
        else {
            const char *comp = op->dataflow == SWZ_DATAFLOW_IS ? "kn" : "mk";
            const char *comm = op->dataflow == SWZ_DATAFLOW_IS ? "m" : "n";
            if (op->kind == SWZ_GEMM_AR || strcmp(op->sigma_comm, "bottom") == 0)
                comm = NULL;
            emit_partition(f, comp, comm, &first);
        }
    } else {
        const char *dims = op->kind == SWZ_AG_GEMM ? "mn" : "k";
        char requested[2] = {op->split_dim, '\0'};
        if (strchr("mnk", op->split_dim) && op->split_dim) dims = requested;
        for (size_t i = 0; i < strlen(dims); ++i) {
            char comp[2] = {dims[i], '\0'};
            const char *extra = dims[i] == 'm' ? "kn" : dims[i] == 'n' ? "mk" : "mn";
            if (dims[i] == 'k' && (op->kind == SWZ_GEMM_AR || strcmp(op->sigma_comm, "bottom") == 0)) {
                emit_partition(f, comp, NULL, &first);
                continue;
            }
            for (size_t j = 0; j < strlen(extra); ++j) {
                char comm[2] = {extra[j], '\0'};
                if (!op->sigma_comm[0] || strcmp(op->sigma_comm, comm) == 0)
                    emit_partition(f, comp, comm, &first);
            }
        }
    }
    fprintf(f, "]");
}

static SwzMu parse_mu(const char *value) {
    if (strcmp(value, "rho") == 0) return SWZ_MU_RHO;
    if (strcmp(value, "pi") == 0) return SWZ_MU_PI;
    return SWZ_MU_EPSILON;
}

int swz_choose_plan(const SwzIR0 *ir0, const SwzIR1 *ir1, SwzPlan *plan) {
    const SwzFusionOp *op = &ir0->fusion;
    const SwzMesh *m = &ir1->mesh;
    if (!plan || m->rows < 1 || m->cols < 1 || op->participants != m->rows * m->cols ||
        op->m < 1 || op->n < 1 || op->k < 1 || op->element_bytes < 1 ||
        m->link_bandwidth_bytes_s <= 0 || m->peak_flops_s <= 0 ||
        !isfinite(m->link_bandwidth_bytes_s) || !isfinite(m->peak_flops_s)) return 0;
    if ((op->sigma == SWZ_SIGMA_EP || is_moe(op->kind)) && op->experts <= 0) return 0;
    FILE *request = tmpfile(), *response = tmpfile();
    if (!request || !response) {
        if (request) fclose(request);
        if (response) fclose(response);
        return 0;
    }
    double payload = fmax(op->payload_bytes, op->payload_p95_bytes);
    fprintf(request, "{\"mesh\":{\"rows\":%d,\"cols\":%d,\"link_bw\":%.17g,"
            "\"link_bw_x\":%.17g,\"link_bw_y\":%.17g,\"peak_flops\":%.17g,"
            "\"sram_bytes\":%zu,\"startup_s\":%.17g},"
            "\"workload\":{\"m\":%d,\"n\":%d,\"k\":%d,\"element_bytes\":%d,"
            "\"experts\":%d,\"ep_role\":\"%s\",\"payload_bytes\":%.17g},"
            "\"options\":{\"max_slices\":%d,\"max_buffers\":%d}",
            m->rows, m->cols, m->link_bandwidth_bytes_s,
            m->link_bw_x > 0 ? m->link_bw_x : m->link_bandwidth_bytes_s,
            m->link_bw_y > 0 ? m->link_bw_y : m->link_bandwidth_bytes_s,
            m->peak_flops_s, m->sram_bytes, m->startup_s,
            op->m, op->n, op->k, op->element_bytes, op->experts,
            op->kind == SWZ_GEMM_COMBINE ? "combine" : "dispatch", payload,
            m->max_slices > 0 ? m->max_slices : 256,
            m->max_buffers >= 2 ? m->max_buffers : 4);
    request_partitions(request, op);
    fprintf(request, "}\n");
    fflush(request);
    rewind(request);
    pid_t pid = fork();
    if (pid == 0) {
        if (dup2(fileno(request), STDIN_FILENO) < 0 || dup2(fileno(response), STDOUT_FILENO) < 0)
            _exit(126);
        execl(SWZ_PYTHON_EXECUTABLE, SWZ_PYTHON_EXECUTABLE, "-B", SWZ_PAPER_SCHEDULER,
              "--bridge", (char *)NULL);
        _exit(127);
    }
    int status = 0;
    if (pid < 0) { fclose(request); fclose(response); return 0; }
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    fclose(request);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) { fclose(response); return 0; }
    rewind(response);
    memset(plan, 0, sizeof(*plan));
    plan->dataflow = op->dataflow;
    plan->compute_flops_per_die = ir0->flops / op->participants;
    plan->equivalent_bandwidth_bytes_s = m->link_bandwidth_bytes_s;
    char key[64], value[128];
    int protocol = 0, have_time = 0;
    while (fscanf(response, "%63s %127s", key, value) == 2) {
        double number = strtod(value, NULL);
        if (strcmp(key, "protocol") == 0) protocol = (int)number;
        else if (strcmp(key, "time_s") == 0) { plan->total_time_s = number; have_time = 1; }
        else if (strcmp(key, "objective") == 0) plan->objective_s = number;
        else if (strcmp(key, "compute_s") == 0) plan->t_comp_s = number;
        else if (strcmp(key, "comm_s") == 0) plan->t_comm_s = number;
        else if (strcmp(key, "buffering_bytes") == 0) plan->working_set_bytes_per_die = (size_t)ceil(number);
        else if (strcmp(key, "resident_bytes") == 0) plan->initial_memory_bytes_per_die = (size_t)number;
        else if (strcmp(key, "scratch_bytes") == 0) plan->working_set_bytes_per_die += (size_t)number;
        else if (strcmp(key, "phi") == 0) plan->phi = (int)number;
        else if (strcmp(key, "orientation") == 0) snprintf(plan->axis_order, sizeof(plan->axis_order), "%.2s", value);
        else if (strcmp(key, "sigma_comp") == 0) snprintf(plan->split_dims, sizeof(plan->split_dims), "%.7s", value);
        else if (strcmp(key, "sigma_comm") == 0) snprintf(plan->sigma_comm, sizeof(plan->sigma_comm), "%.7s", value);
        else if (strcmp(key, "comm_bytes") == 0) plan->communication_bytes_per_die = number;
        else if (strcmp(key, "head_tail_s") == 0) plan->head_tail_s = number;
        else if (strcmp(key, "order_delay_s") == 0) plan->order_delay_s = number;
        else if (strcmp(key, "partitions_pruned") == 0) plan->partitions_pruned = (int)number;
        else if (strcmp(key, "structures_pruned") == 0) plan->structures_pruned = (int)number;
        else if (strcmp(key, "mu_0") == 0) plan->mu_x = parse_mu(value);
        else if (strcmp(key, "mu_1") == 0) plan->mu_y = parse_mu(value);
        else if (strcmp(key, "d_0") == 0) plan->slicing_dim[0] = value[0];
        else if (strcmp(key, "d_1") == 0) plan->slicing_dim[1] = value[0];
        else if (strcmp(key, "s_0") == 0) plan->slice_count = (int)number;
        else if (strcmp(key, "s_1") == 0) plan->slices_y = (int)number;
        else if (strcmp(key, "b_0") == 0) plan->buffers[0] = (int)number;
        else if (strcmp(key, "b_1") == 0) plan->buffers[1] = (int)number;
        else if (strcmp(key, "block_0") == 0) plan->block_bytes[0] = number;
        else if (strcmp(key, "block_1") == 0) plan->block_bytes[1] = number;
    }
    fclose(response);
    if (protocol != 1 || !have_time || !isfinite(plan->total_time_s) || plan->total_time_s <= 0) return 0;
    plan->pattern = (op->sigma == SWZ_SIGMA_EP || is_moe(op->kind)) ? SWZ_MOE_2STAGE_A2A :
                    plan->phi == 1 ? SWZ_RING_1D : SWZ_ROW_COLUMN_2D;
    plan->split_dim = plan->split_dims[0];
    plan->num_chunks = plan->slice_count;
    plan->phase_bandwidth_bytes_s = plan->communication_bytes_per_die / fmax(1e-30, plan->t_comm_s);
    plan->feasible = 1;
    return 1;
}

void swz_print_plan(const SwzPlan *plan) {
    printf("Sigma=(%s,%s) Phi=%d mu=%s", plan->split_dims, plan->sigma_comm,
           plan->phi, swz_mu_name(plan->mu_x));
    if (plan->slices_y) printf("/%s", swz_mu_name(plan->mu_y));
    printf(" g0=(%c,S=%d,B=%.1f,b=%d)", plan->slicing_dim[0], plan->slice_count,
           plan->block_bytes[0], plan->buffers[0]);
    if (plan->slices_y) printf(" g1=(%c,S=%d,B=%.1f,b=%d)", plan->slicing_dim[1], plan->slices_y,
                             plan->block_bytes[1], plan->buffers[1]);
    printf(" T=%.6f us partition_pruned=%d overlap_pruned=%d\n",
           plan->total_time_s * 1e6, plan->partitions_pruned, plan->structures_pruned);
}
