// 这是第四章两级 IR 的 MLIR 输入样例。
// mesh / fusion / edge 先作为图级属性节点存在；运行 pass 后，fusion
// 节点会带上 swizzle.pattern、swizzle.phi、swizzle.mu_x/y、swizzle.slices 等结果。
module {
  "swizzle.mesh"() {
    cols = 2 : i64,
    inflight = 8 : i64,
    link_bw = 64000000000.0 : f64,
    link_bw_x = 64000000000.0 : f64,
    link_bw_y = 64000000000.0 : f64,
    peak_flops = 2000000000000.0 : f64,
    rows = 2 : i64,
    sram_bytes = 268435456 : i64,
    startup_s = 0.00000008 : f64
  } : () -> ()

  "swizzle.fusion"() {
    element_bytes = 2 : i64,
    k = 4096 : i64,
    kind = "AG_GEMM",
    m = 1024 : i64,
    n = 1024 : i64,
    name = "ag_gemm_0",
    participants = 4 : i64,
    payload_bytes = 0.0 : f64,
    payload_p95_bytes = 0.0 : f64,
    sigma = "tp1d",
    dataflow = "os",
    split_dim = "auto"
  } : () -> ()

  "swizzle.fusion"() {
    element_bytes = 2 : i64,
    k = 1024 : i64,
    kind = "DISPATCH_GEMM",
    m = 2048 : i64,
    n = 4096 : i64,
    name = "moe_dispatch_0",
    experts = 8 : i64,
    participants = 4 : i64,
    payload_bytes = 8000000.0 : f64,
    payload_p95_bytes = 12000000.0 : f64,
    sigma = "ep",
    dataflow = "os",
    split_dim = "m"
  } : () -> ()

  "swizzle.fusion"() {
    element_bytes = 2 : i64,
    k = 4096 : i64,
    kind = "AG_GEMM",
    m = 4096 : i64,
    n = 4096 : i64,
    name = "tp2d_os_0",
    participants = 4 : i64,
    payload_bytes = 0.0 : f64,
    payload_p95_bytes = 0.0 : f64,
    sigma = "tp2d",
    dataflow = "os",
    split_dim = "auto"
  } : () -> ()

  "swizzle.fusion"() {
    element_bytes = 2 : i64,
    k = 4096 : i64,
    kind = "AG_GEMM",
    m = 4096 : i64,
    n = 4096 : i64,
    name = "tp2d_is_0",
    participants = 4 : i64,
    payload_bytes = 0.0 : f64,
    payload_p95_bytes = 0.0 : f64,
    sigma = "tp2d",
    dataflow = "is",
    split_dim = "auto"
  } : () -> ()

  "swizzle.fusion"() {
    element_bytes = 2 : i64,
    k = 4096 : i64,
    kind = "AG_GEMM",
    m = 4096 : i64,
    n = 4096 : i64,
    name = "tp2d_ws_0",
    participants = 4 : i64,
    payload_bytes = 0.0 : f64,
    payload_p95_bytes = 0.0 : f64,
    sigma = "tp2d",
    dataflow = "ws",
    split_dim = "auto"
  } : () -> ()

  "swizzle.edge"() {source = "ag0", target = "ag_gemm_0"} : () -> ()
  "swizzle.edge"() {source = "ag_gemm_0", target = "gemm0"} : () -> ()
}
