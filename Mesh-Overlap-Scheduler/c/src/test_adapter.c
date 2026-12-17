#include "swizzle.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    /* Equal axis lengths isolate AR vs RS from orientation-dependent volume. */
    SwzMesh mesh = {.rows=2, .cols=2, .link_bandwidth_bytes_s=1e11,
                    .peak_flops_s=131.072e12, .startup_s=80e-9,
                    .sram_bytes=256*1024*1024, .max_slices=4, .max_buffers=3};
    SwzIR1 ir1 = swz_make_ir1(&mesh, NULL, 0);
    SwzFusionOp op = {.kind=SWZ_GEMM_RS, .m=48, .n=96, .k=192,
                      .element_bytes=2, .participants=4,
                      .sigma=SWZ_SIGMA_TP2D, .dataflow=SWZ_DATAFLOW_WS};
    SwzPlan rs, ar;
    SwzIR0 ir0 = swz_make_ir0(&op);
    assert(swz_choose_plan(&ir0, &ir1, &rs));
    assert(strcmp(rs.split_dims, "m+k") == 0);
    assert(strcmp(rs.sigma_comm, "n") == 0);
    assert(rs.phi == 2 && rs.slice_count > 0 && rs.slices_y > 0);
    assert(rs.buffers[0] >= 2 && rs.buffers[1] >= 2);
    assert(rs.slicing_dim[0] && rs.slicing_dim[1]);
    op.kind = SWZ_GEMM_AR;
    ir0 = swz_make_ir0(&op);
    assert(swz_choose_plan(&ir0, &ir1, &ar));
    assert(strcmp(ar.sigma_comm, "bottom") == 0);
    assert(ar.communication_bytes_per_die > rs.communication_bytes_per_die);
    op.participants = 5;
    ir0 = swz_make_ir0(&op);
    assert(!swz_choose_plan(&ir0, &ir1, &ar));
    puts("C adapter: partition, per-axis granularity, AR/RS and failure checks passed");
    return 0;
}
