// 第四章教学版自定义 dialect。
// 这里用属性保存图节点，目的是把“物理 Mesh + 逻辑融合节点 + 边”
// 表达清楚；真正后端可在下一步把它们改成 SSA operands/results。
include "mlir/IR/OpBase.td"

def Swizzle_Dialect : Dialect {
  let name = "swizzle";
  let cppNamespace = "::swizzle";
}

class Swizzle_Op<string mnemonic> : Op<Swizzle_Dialect, mnemonic> {
  // Use MLIR's generic operation syntax so students can inspect every
  // attribute without first learning custom assembly-format rules.
  let assemblyFormat = "attr-dict";
}

// Hardware facts are shared by every logical fusion node in the module.
def MeshOp : Swizzle_Op<"mesh"> {
  let arguments = (ins
    I64Attr:$rows,
    I64Attr:$cols,
    F64Attr:$link_bw,
    F64Attr:$link_bw_x,
    F64Attr:$link_bw_y,
    F64Attr:$startup_s,
    F64Attr:$peak_flops,
    I64Attr:$sram_bytes,
    I64Attr:$inflight,
    OptionalAttr<I64Attr>:$max_slices,
    OptionalAttr<I64Attr>:$max_buffers
  );
  let results = (outs);
}

// This op is a graph-level fusion candidate. sigma/dataflow/split_dim describe
// its logical meaning; the cost pass appends swizzle.* schedule decisions.
def FusionOp : Swizzle_Op<"fusion"> {
  let arguments = (ins
    StrAttr:$name,
    StrAttr:$kind,
    I64Attr:$m,
    I64Attr:$n,
    I64Attr:$k,
    I64Attr:$element_bytes,
    I64Attr:$participants,
    F64Attr:$payload_bytes,
    F64Attr:$payload_p95_bytes,
    StrAttr:$sigma,
    StrAttr:$dataflow,
    StrAttr:$split_dim,
    OptionalAttr<StrAttr>:$sigma_comm,
    OptionalAttr<I64Attr>:$experts
  );
  let results = (outs);
}

// Edges are kept separate from fusion nodes so a graph rewrite can later
// replace the teaching attributes with SSA values and real dependencies.
def EdgeOp : Swizzle_Op<"edge"> {
  let arguments = (ins
    StrAttr:$source,
    StrAttr:$target
  );
  let results = (outs);
}
