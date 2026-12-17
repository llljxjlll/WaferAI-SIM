"""上一版 Python API 的兼容层。

本文件保留初版类型和测试，方便理解从 IR0/IR1 原型到新版设计的演进。
当前完整原型位于 ``mesh_overlap.py``；从本文件直接运行也转发到新版实现，
避免误把旧候选集当成更新后的第四章。

核心对象：
  IR0       逻辑层：GEMM 形状、通信类型和字节量，不知道物理坐标。
  IR1       嵌入层：逻辑 rank 的物理坐标、XY 路由、资源占用和等效带宽。
  SwizzlePlan  候选层：pattern、切分维度、tile、流水动作和代价。

运行新版：
  python python/mesh_overlap.py --demo
  python python/mesh_overlap.py --sweep
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# 二维坐标
Coord = Tuple[int, int]
# 两个 die 之间的有向链路，对应论文里的 D2D link
Link = Tuple[Coord, Coord]


def ceil_div(a: int, b: int) -> int:
    """整数向上除法，所有维度都使用它避免尾块丢失。"""
    return (a + b - 1) // b


def canonical_link(a: Coord, b: Coord) -> Link:
    """制造一个链路，并把无向 D2D 链路规范化，便于统计多条路径是否共享同一条链路。"""
    return (a, b) if a <= b else (b, a)


class FusionKind(str, Enum):
    AG_GEMM = "AG_GEMM"
    GEMM_RS = "GEMM_RS"
    GEMM_AR = "GEMM_AR"
    DISPATCH_GEMM = "DISPATCH_GEMM"
    GEMM_COMBINE = "GEMM_COMBINE"


@dataclass(frozen=True)
class Mesh:
    """二维 die Mesh 和最小硬件参数。

    rows/cols 是子阵列形状，不是整片晶圆的总形状。论文第四章的匹配器
    正是在一个已经分配好的运行时子阵列上做编译期搜索。
    """

    rows: int
    cols: int
    link_bandwidth: float = 64e9  # bytes/s；示例值，不对应特定芯片
    startup_s: float = 80e-9
    peak_flops: float = 2.0e12
    sram_bytes: int = 2 * 1024 * 1024
    inflight_limit: int = 8

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("Mesh 的 rows 和 cols 必须为正数")

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def coords(self) -> List[Coord]: # 枚举mesh物理上所有的点
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def route_xy(self, src: Coord, dst: Coord) -> List[Coord]:
        """生成确定性的 XY 路由：先沿列方向，再沿行方向。

        真实芯片可能使用自适应路由或虚通道；原型用确定性路由是为了让
        resource_incidence 可复现，且清楚展示“逻辑相邻不一定物理相邻”。
        """
        if src == dst:
            return [src]
        r, c = src
        dr, dc = dst
        path = [(r, c)] # 设置原坐标为起点
        step_c = 1 if dc >= c else -1
        while c != dc: # 当c没有到目的地，每次走一格，并把新的位置加到path
            c += step_c
            path.append((r, c))
        step_r = 1 if dr >= r else -1
        while r != dr:
            r += step_r
            path.append((r, c))
        return path

    def route_links(self, src: Coord, dst: Coord) -> List[Link]: # 从走的route坐标（点）拿到具体的链路（边）
        path = self.route_xy(src, dst)
        return [canonical_link(a, b) for a, b in zip(path, path[1:])] # 保证链路的无向性


@dataclass(frozen=True)
class ShardingState:
    """一个张量在逻辑 device mesh 上的简化分片状态。

    kind 取 replicated、sharded 或 partial。这里只保留能导致第四章
    集合通信的最小信息；完整 GSPMD/DTensor IR 还会记录更多轴信息。
    """

    axis: str
    kind: str
    parts: int


@dataclass
class FusionOp:
    """IR-0 中的 GEMM + 相邻集合通信融合算子。"""

    name: str
    kind: FusionKind
    m: int
    n: int
    k: int
    element_bytes: int = 2 # 每个元素两字节（FP16）
    participants: int = 4 # 几个 rank 参与
    payload_bytes: Optional[float] = None # MoE 的 token payload（可选）

    def __post_init__(self) -> None:
        if min(self.m, self.n, self.k, self.element_bytes, self.participants) <= 0:
            raise ValueError("GEMM 维度、元素位宽和参与者数量必须为正数")

    @property # 可以在调用的时候不用写括号，像属性一样调用
    def flops(self) -> float: # 共需要几次FLOPs
        # 乘加按两次浮点运算计数，是常见 GEMM 估算口径。
        return 2.0 * self.m * self.n * self.k

    @property
    def is_moe(self) -> bool: # 是否MoE
        return self.kind in {FusionKind.DISPATCH_GEMM, FusionKind.GEMM_COMBINE}

    @property
    def is_comm_producer(self) -> bool: # 是否通信在计算前（通信生产者）
        # AG/Dispatch 先产生计算所需的分块；GEMM 后接 RS/AR/Combine。
        return self.kind in {FusionKind.AG_GEMM, FusionKind.DISPATCH_GEMM}

    def communication_bytes_per_member(self, payload_scale: float = 1.0) -> float:
        """估计单个成员在一次融合中要处理的通信量。

        这里用每成员口径，正好可以和 IR-1 的每条逻辑边的等效带宽相除。
        对非个性化 collective，使用一份本地张量的 (P-1)/P 份流量；
        对 MoE A2A，使用 payload_bytes 或 M*K*bytes 作为 token payload。
        """
        p = self.participants
        if self.is_moe:
            base = self.payload_bytes
            if base is None:
                base = float(self.m * self.k * self.element_bytes)
            return base * payload_scale * (p - 1) / p
        if self.kind == FusionKind.AG_GEMM: # 通信在前需要传的是M*K
            tensor = float(self.m * self.k * self.element_bytes)
        else: # 通信在后需要传的是M*N
            tensor = float(self.m * self.n * self.element_bytes)
        return tensor * (p - 1) / p


@dataclass
class IR0:
    """逻辑计算通信图的摘要。

    ``from_sharding_transition`` 演示了论文中“分片状态差量导出通信”的
    入口；实际 demo 直接用 FusionOp 构造 IR0，便于聚焦第四章。
    """

    fusion: FusionOp
    collective: str
    comm_bytes_per_member: float
    flops: float

    @classmethod
    def from_fusion(cls, fusion: FusionOp) -> "IR0":
        collective = {
            FusionKind.AG_GEMM: "allgather",
            FusionKind.GEMM_RS: "reducescatter",
            FusionKind.GEMM_AR: "allreduce",
            FusionKind.DISPATCH_GEMM: "alltoall",
            FusionKind.GEMM_COMBINE: "alltoall",
        }[fusion.kind]
        return cls(
            fusion=fusion,
            collective=collective,
            comm_bytes_per_member=fusion.communication_bytes_per_member(),
            flops=fusion.flops,
        )

    @classmethod
    def from_sharding_transition( # 一个测试检验函数，检验是否类型匹配
        cls,
        fusion: FusionOp,
        before: ShardingState,
        after: ShardingState,
    ) -> "IR0":
        """用状态变化解释为什么会出现集合通信。

        partial -> replicated 对应 AllReduce；sharded -> replicated 对应
        AllGather；replicated -> sharded 可看作分发/切片。原型只把这个
        规则记录为可读诊断，通信字节仍由 FusionOp 的形状估算。
        """
        if before.kind == "partial" and after.kind == "replicated":
            inferred = "allreduce"
        elif before.kind == "sharded" and after.kind == "replicated":
            inferred = "allgather"
        elif before.kind == "replicated" and after.kind == "sharded":
            inferred = "scatter"
        else:
            inferred = "none"
        ir = cls.from_fusion(fusion)
        if inferred != "none" and inferred != ir.collective:
            raise ValueError(
                f"分片状态推导出 {inferred}，但融合算子声明为 {ir.collective}"
            )
        return ir


@dataclass
class IR1Embedding:
    """把一个逻辑并行组嵌入到物理 Mesh 后的 IR-1。"""

    mesh: Mesh
    members: List[int]
    rank_to_coord: Dict[int, Coord]
    logical_shape: Tuple[int, int]
    pair_routes: Dict[Tuple[int, int], List[Coord]] # 所有逻辑邻居的全集
    resource_incidence: Dict[Tuple[int, int], Set[Link]] # 逻辑边和他对应的链路
    resource_capacity: Dict[Link, float]
    transit_dies: Set[Coord]
    canonical_profiles: Dict[Tuple[int, int], float] = field(default_factory=dict)

    def equivalent_bandwidth(
        self,
        pair: Tuple[int, int], # 要算的逻辑边
        peer_embeddings: Sequence["IR1Embedding"] = (), # 只读的序列（默认元组） 其他并行组
    ) -> float: # 返回边的瓶颈等效带宽
        """计算一条逻辑边的瓶颈等效带宽 Beq。

        组间争用：先把每个并行组的逻辑相邻边展开成资源足迹，统计每
        条物理链路被多少组使用，再把链路容量按组数分摊。组内候选会
        额外检查可行性，故这里只对组间争用建模。
        """
        links = self.resource_incidence[pair] # 物理链路集合，逻辑边 → 物理链路的占用表，一条link曼哈顿距离1
        # links代表 逻辑边 映射到 物理位置 的具体路径，类型set[Link]，
        # resource_incidence代表 逻辑边和他对应的链路，所有的value是所有逻辑边的物理链路合集，按key（逻辑边）取可以得到具体links
        # link是曼哈顿距离1物理链路
        # links是一堆link构成的对应物理链路
        # resource_incidence是"逻辑边 → links"的映射


        all_groups = [self, *peer_embeddings] # 获取到包含自身在内的所有embedding对象（所有会争用物理链路的组）
        contention: Dict[Link, int] = {link: 0 for link in links} # 争用计数从0开始，给每个link一个0开始计数器

        # 遍历所有组，看每个组占用了哪些链路；对当前逻辑边的每条链路，数有几个组在用；最后 容量 ÷ 争用数，取最小值当等效带宽
        for group in all_groups:
            used: Set[Link] = set()
            for route_links in group.resource_incidence.values(): # 左右分别是links和set[links]
                used.update(route_links) # 结果：used = 这个组用到的所有链路（去重），该组所有逻辑边的链路并集

            # used语义就是set[set(link)] -> set[link]（摊开）
            for link in links:
                if link in used: # 查看组内link是否被使用
                    contention[link] += 1
        return min(
            self.resource_capacity[link] / max(1, contention[link]) # 每一条link的等效带宽
            for link in links
        ) if links else float("inf")

    def all_equivalent_bandwidths(
        self, peer_embeddings: Sequence["IR1Embedding"] = ()
    ) -> Dict[Tuple[int, int], float]: # 对当前组里每一条逻辑边都算一遍等效带宽，返回一个字典：逻辑边->等效带宽
        return {
            pair: 
            self.equivalent_bandwidth(pair, peer_embeddings) for pair in self.pair_routes
        }


def build_ir1_embedding(
    mesh: Mesh,
    rank_to_coord: Mapping[int, Coord], # 代表 数学逻辑 和 物理坐标（coordinate）
    logical_neighbors: Optional[Sequence[Tuple[int, int]]] = None, # 哪些 rank 之间是 逻辑 邻居（要通信）
) -> IR1Embedding:
    """构造 IR-1，并把所有逻辑邻居对映射到确定性物理路径。"""
    members = sorted(rank_to_coord) # sort一下，只保留key信息
    if set(rank_to_coord.values()) - set(mesh.coords()): # set是集合，集合相减如果不是0执行
        raise ValueError("rank_to_coord 含有不在 Mesh 中的坐标")
    if len(set(rank_to_coord.values())) != len(rank_to_coord): # 检查value的数量应等于key数量
        raise ValueError("两个 rank 不能占用同一个物理 Mesh 坐标")
    if logical_neighbors is None:
        logical_neighbors = list(zip(members, members[1:])) # 如果没传 logical_neighbors，默认按 rank 顺序相邻配对
    pair_routes: Dict[Tuple[int, int], List[Coord]] = {} # 走哪些点（邻居的物理连线）
    incidence: Dict[Tuple[int, int], Set[Link]] = {} # 走哪些边
    member_coords = set(rank_to_coord.values()) # 表示这个逻辑组的成员，物理上占在哪几个点
    transit: Set[Coord] = set() # 一组坐标，空集合 中转
    for a, b in logical_neighbors: # 在      emphasize!（逻辑）    邻居中进行迭代（两个整数表示逻辑邻居）
        # 由于是逻辑邻居，物理上并不一定相邻，故会产生一条连接邻居的物理连线
        if a not in rank_to_coord or b not in rank_to_coord:
            raise ValueError("逻辑邻居引用了不存在的 rank")
        pair = (a, b) # 当前选中逻辑邻居
        route = mesh.route_xy(rank_to_coord[a], rank_to_coord[b]) # 把"逻辑上相邻的两个 rank"翻译成"物理上走哪条路"
        pair_routes[pair] = route # 把pair当做key传进pair_routes字典，value是具体路径List[Coord]
        incidence[pair] = set(canonical_link(x, y) for x, y in zip(route, route[1:])) # 拿到无向的路径（边）
        # 这里的函数签名跟route_link对不上，因此不考虑mesh中的link方法
        transit.update(set(route) - member_coords) # 集合差“-”：在 set(route) 里、但不在 member_coords 里的元素，即为转发元素

    rows = len({r for r, _ in rank_to_coord.values()}) # 查看逻辑组在物理组上总共占几行几列
    cols = len({c for _, c in rank_to_coord.values()})
    capacity = {
        canonical_link(a, b): mesh.link_bandwidth
        for a in mesh.coords()
        for b in mesh.coords()
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        #字典推导式，留下相邻的链路，并标记带宽
    }
    return IR1Embedding(
        mesh=mesh, 
        members=members, # logical index
        rank_to_coord=dict(rank_to_coord),
        logical_shape=(rows, cols),
        pair_routes=pair_routes, # 邻居具体连接走的路线
        resource_incidence=incidence, # 邻居具体连接走的路线（边）
        resource_capacity=capacity, # 标记链路带宽
        transit_dies=transit, #中转die坐标
    )


def ring_cycle(rows: int, cols: int) -> Optional[List[Coord]]: # optional: 可能是值，可能是none
    """生成矩形网格的哈密顿回路；不存在时返回 None。

    对矩形网格，x*y 为偶数且 min(x,y)>=2 是存在回路的充分必要条件。
    代码用“奇数维转置 + 偶数列蛇形”的构造，最后进行严格邻接检查，
    这样即使以后改动构造也不会悄悄产生非法 Ring。
    """
    if rows < 2 or cols < 2 or (rows * cols) % 2:
        return None

    transposed = False
    r, c = rows, cols
    if r % 2:
        # 构造需要“行数为偶数”。若原始 rows 是奇数而面积为偶数，
        # cols 必为偶数，因此转置后 r=cols 一定为偶数。
        transposed = True  # 标记：我转置了
        r, c = cols, rows

    cycle: List[Coord] = [(0, 0)]
    cycle.extend((0, col) for col in range(1, c)) # 段 1：顶行从左到右
    for row in range(1, r):
        if row % 2:   # 奇数行：从右往左
            cycle.extend((row, col) for col in range(c - 1, 0, -1))
        else:         # 偶数行：从左往右
            cycle.extend((row, col) for col in range(1, c))
            # 注意：除第一行外，每行的第一列（col=0）都故意跳过，留给最后一段。
            # 核心构造依赖偶数行才能让蛇形段首尾衔接，实现第一行和最后一行不同方向。
    cycle.append((r - 1, 0)) # 加的是 底行第一列 这个点
    cycle.extend((row, 0) for row in range(r - 2, 0, -1)) # 拉回起点下面

    # 上面的构造在 r 为偶数时恰好覆盖每个点一次。
    if len(cycle) != rows * cols or len(set(cycle)) != rows * cols:
        return None
    if transposed:
        cycle = [(col, row) for row, col in cycle]
        # 如果之前因为 rows 是奇数而转置过，现在把每个坐标 (row, col) 换回 (col, row)
    if any(
        # a 和 b 都是坐标 (行, 列)，即 Tuple[int, int]：
        # python
        # a = (a[0], a[1])   # a[0] 是行，a[1] 是列
        # b = (b[0], b[1])
        abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1
        for a, b in zip(cycle, cycle[1:] + cycle[:1])
        # zip: 遍历配对
        # cycle[1:(留空)] —— 从索引 1 开始，到末尾（省略 stop 表示到底）
        # cycle[(0或留空):1] —— 从开头到索引 1 之前，即只取第 0 个元素 
        # 把列表循环左移一位（起点挪到末尾），使 zip 配对出所有相邻对，含首尾闭合那一对。
        # 检查每对的曼哈顿距离 |Δ行|+|Δ列| 是否为 1，不是则说明环不合法，返回 None。
    ):
        return None
    return cycle


def is_ring_feasible(mesh: Mesh) -> bool:
    return ring_cycle(mesh.rows, mesh.cols) is not None
    # 生成了哈密顿回路就是成功


@dataclass
class SwizzlePlan:
    pattern: str
    split_dim: str
    tile: int
    tile_shape: Tuple[int, int, int]
    num_chunks: int
    t_comp: float
    t_comm: float
    t_pro: float
    t_epi: float
    total_time: float
    objective: float
    port_utilization: float
    complexity: float
    equivalent_bandwidth: float
    feasible: bool = True
    notes: List[str] = field(default_factory=list)
    schedule: List[Dict[str, object]] = field(default_factory=list)

    def to_json(self) -> Dict[str, object]:
        return asdict(self)


def default_eta(tile_shape: Tuple[int, int, int]) -> float:
    """替代离线标定曲线 η(tile) 的可解释启发式。

    大矩阵块更容易填满阵列，但过于扁长会降低利用率；k 维太小时也
    会让矩阵乘单元吃不饱。真正实验时可将本函数替换成查表/插值函数。
    """
    tm, tn, tk = tile_shape
    area_fill = min(1.0, tm / 64.0) * min(1.0, tn / 64.0)
    k_fill = min(1.0, tk / 128.0)
    aspect = min(tm, tn) / max(tm, tn)
    return max(0.12, min(0.92, 0.35 + 0.40 * area_fill + 0.18 * k_fill + 0.09 * aspect))


def candidate_tiles(op: FusionOp, mesh: Mesh, pattern: str, split_dim: str) -> List[int]:
    """由 SRAM 和在飞分块上限产生一个几十量级以内的 tile 候选集。"""
    max_dim = getattr(op, split_dim) # 由于split_dim是运行期才知道的切分维度，因此用getattr决定怎么拿数据
    # 不让 tile 直接大过被切维度；候选仍保留 1 作为极端小块的教学案例。
    values = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512]
    values = [v for v in values if v <= max_dim] # 剔除比max_dim大的
    if max_dim not in values:
        values.append(max_dim)
    # 对大块做一个简化 SRAM 上限：A、B、C 三块 tile 不能超过片上容量。   
    def fits(v: int) -> bool: # 局部函数，返回这个方案是否超过sram容量
        tm = min(op.m, v)
        tn = min(op.n, v)
        bytes_needed = (tm * op.k + op.k * tn + tm * tn) * op.element_bytes # A/B/C矩阵所用字节总和
        return bytes_needed <= mesh.sram_bytes

    return [v for v in sorted(set(values)) if fits(v)] or [max(1, min(max_dim, 1))]


def pattern_candidates(op: FusionOp, mesh: Mesh) -> List[str]:
    """阶段一：按算子类型分派候选，再按 Mesh 拓扑剪枝。（找到待选择的模式）"""
    if op.is_moe:
        return ["moe_2stage_a2a"]
    patterns = ["ring_1d", "row_column_2d"]
    if not is_ring_feasible(mesh): # 如果没有生成哈密顿回路
        patterns.remove("ring_1d")
    # 1D Mesh 上 Row-Column 退化为双向线，仍然是合法候选。
    return patterns # 待选择的模式


def split_dimensions(pattern: str, op: FusionOp) -> List[str]:
    """选择切割的维度"""
    if pattern == "moe_2stage_a2a":
        # Dispatch 按 token/m 维切；Combine 侧按输出/n 维切。
        return ["m" if op.kind == FusionKind.DISPATCH_GEMM else "n"]
    if pattern == "ring_1d":
        return ["m", "n"]
    # Row-Column 需要决定 m/n 到 row/column 的指派。
    return ["m", "n"]


def tile_shape_for(op: FusionOp, pattern: str, split_dim: str, tile: int, mesh: Mesh) -> Tuple[int, int, int]:
    if pattern == "ring_1d":
        local = ceil_div(getattr(op, split_dim), mesh.size) # 被切维度除以rank总数
        if split_dim == "m":
            return (min(op.m, max(1, min(local, tile))), op.n, op.k)
        return (op.m, min(op.n, max(1, min(local, tile))), op.k)
    if pattern == "row_column_2d":
        return (
            min(op.m, max(1, min(ceil_div(op.m, mesh.rows), tile))),
            min(op.n, max(1, min(ceil_div(op.n, mesh.cols), tile))),
            op.k,
        )
    # MoE 的 tile 维取独立维度；保守地同时约束 m/n，避免 GroupGEMM 的
    # 动态 token 数把 SRAM 推爆。
    return (min(op.m, tile), min(op.n, tile), op.k)


def build_ring_schedule(op: FusionOp, split_dim: str, chunks: int, mesh: Mesh) -> List[Dict[str, object]]:
    cycle = ring_cycle(mesh.rows, mesh.cols) or []
    steps: List[Dict[str, object]] = []
    for step in range(min(chunks, 8)):
        for rank, coord in enumerate(cycle):
            logical_chunk = (rank + step) % max(1, len(cycle))
            action = "collective_permute_then_gemm" if op.is_comm_producer else "gemm_then_collective_permute"
            steps.append({"step": step, "rank": rank, "coord": coord, "chunk": logical_chunk, "action": action})
    return steps


def build_rowcol_schedule(op: FusionOp, split_dim: str, chunks: int, mesh: Mesh) -> List[Dict[str, object]]:
    steps: List[Dict[str, object]] = []
    for step in range(min(chunks, 8)):
        axis = "row" if step % 2 == 0 else "column"
        action = "line_collective_then_gemm" if op.is_comm_producer else "gemm_then_line_collective"
        steps.append({"step": step, "axis": axis, "action": action, "split_dim": split_dim})
    return steps


def build_moe_schedule(op: FusionOp, split_dim: str, chunks: int, mesh: Mesh) -> List[Dict[str, object]]:
    steps: List[Dict[str, object]] = []
    for step in range(min(chunks, 8)):
        steps.append({"step": step, "phase": 1, "axis": "row", "action": "pack_and_alltoall"})
        steps.append({"step": step, "phase": 1, "axis": "local", "action": "group_gemm"})
        steps.append({"step": step, "phase": 2, "axis": "column", "action": "pack_and_alltoall"})
    return steps


def evaluate_plan(
    ir0: IR0,
    embedding: IR1Embedding,
    pattern: str,
    split_dim: str,
    tile: int,
    *, # * 之后的参数是关键字-only 参数，调用时必须写 名字=值
    payload_scale: float = 1.0, # 扩大维度，用于moe的p95检验
    eta_fn=default_eta,
    lambda_complexity: float = 0.12,
    lambda_idle: float = 0.18,
) -> SwizzlePlan:
    """用论文公式评价一个 σ=(pattern, split_dim, tile)。"""
    op = ir0.fusion
    tile_shape = tile_shape_for(op, pattern, split_dim, tile, embedding.mesh) # 算出实际的三维形状
    tm, tn, tk = tile_shape
    local_dim = max(1, getattr(op, split_dim))
    chunks = max(1, ceil_div(local_dim, tile))
    chunks = min(chunks, embedding.mesh.inflight_limit * 4)
    eta = eta_fn(tile_shape)
    local_flops = ir0.flops / op.participants
    t_comp = local_flops / max(1.0, embedding.mesh.peak_flops * eta) # 计算时间，总数除以有效计算（效率*flops峰值）

    # 选第一条逻辑边作为代表性物理传输边；若图为空，按标称链路带宽。
    # if embedding.pair_routes:
    #     pair = next(iter(embedding.pair_routes))
    #     beq = embedding.equivalent_bandwidth(pair)
    # else:
    #     beq = embedding.mesh.link_bandwidth

    if embedding.pair_routes:
    # 取所有逻辑边中等效带宽最小的（瓶颈） 若图为空，按标称链路带宽
        beq = min(
            embedding.equivalent_bandwidth(pair)
            for pair in embedding.pair_routes
        )
    else:
        beq = embedding.mesh.link_bandwidth
    comm_bytes = ir0.comm_bytes_per_member * payload_scale



    # 每个 chunk 至少触发一次消息；Ring 的步数约为 P-1
    # 二维/A2A的固定开销用两个轴的最大长度近似。
    if pattern == "ring_1d":
        stages = max(1, op.participants - 1)
        active_dirs = 2
    elif pattern == "row_column_2d":
        stages = max(1, embedding.mesh.rows - 1, embedding.mesh.cols - 1)
        active_dirs = 4 if min(embedding.mesh.rows, embedding.mesh.cols) > 1 else 2
    else:
        stages = max(1, embedding.mesh.rows - 1) + max(1, embedding.mesh.cols - 1)
        active_dirs = 4 if min(embedding.mesh.rows, embedding.mesh.cols) > 1 else 2
    t_comm = comm_bytes / max(1.0, beq) + chunks * stages * embedding.mesh.startup_s
    t_comp_chunk = t_comp / chunks # 计算
    t_comm_chunk = t_comm / chunks
    if op.is_comm_producer: # 通信在前
        t_pro, t_epi = t_comm_chunk, t_comp_chunk
    else: # 计算在前
        t_pro, t_epi = t_comp_chunk, t_comm_chunk
    total = t_pro + max(t_comp, t_comm) + t_epi #总时间
    port_util = active_dirs / 4.0 # 端口利用率
    complexity = (chunks * stages) / max(1, embedding.mesh.inflight_limit) # 在飞分块占上限的多少比例
    # 归一复杂度在候选集内未知，先用平滑压缩避免大数支配时间。
    complexity_norm = complexity / (1.0 + complexity) # 归一化到0~1
    objective = total * (1.0 + lambda_complexity * complexity_norm + lambda_idle * (1.0 - port_util))
    # objective: 最终的代价函数

    bytes_needed = (tm * tk + tk * tn + tm * tn) * op.element_bytes
    # feasible判断满足条件（SRAM容量和在飞分块上限）
    # inflight_limit 是硬件能同时处理的在飞请求数，但软件可以排队。 * 4 是放宽的软上限
    feasible = bytes_needed <= embedding.mesh.sram_bytes and chunks <= embedding.mesh.inflight_limit * 4
    notes = [f"eta(tile)={eta:.3f}", f"SRAM bytes={bytes_needed}"]
    if pattern == "row_column_2d" and min(embedding.mesh.rows, embedding.mesh.cols) == 1:
        notes.append("Row-Column 在 1D Mesh 上退化为双向线")
    if pattern == "ring_1d":
        notes.append("逻辑环上的每一步均为物理近邻单跳")
    if pattern == "moe_2stage_a2a":
        notes.append(f"payload scale={payload_scale:.2f}")
    if not feasible:
        notes.append("被 SRAM 或在飞分块上限剪枝")
    if pattern == "ring_1d":
        schedule = build_ring_schedule(op, split_dim, chunks, embedding.mesh)
    elif pattern == "row_column_2d":
        schedule = build_rowcol_schedule(op, split_dim, chunks, embedding.mesh)
    else:
        schedule = build_moe_schedule(op, split_dim, chunks, embedding.mesh)
    return SwizzlePlan(
        pattern=pattern,
        split_dim=split_dim,
        tile=tile,
        tile_shape=tile_shape,
        num_chunks=chunks,
        t_comp=t_comp,
        t_comm=t_comm,
        t_pro=t_pro,
        t_epi=t_epi,
        total_time=total,
        objective=objective,
        port_utilization=port_util,
        complexity=complexity,
        equivalent_bandwidth=beq,
        feasible=feasible,
        notes=notes,
        schedule=schedule,
    )


def choose_plan(
    ir0: IR0,
    embedding: IR1Embedding,
    *,
    eta_fn=default_eta,
    moe_p95_scale: float = 1.35,
) -> Tuple[SwizzlePlan, List[SwizzlePlan]]:
    """论文算法 1 的直接实现：剪枝、联合穷举、误差内短名单、p95 再评估。"""
    if len(embedding.members) != ir0.fusion.participants:
        raise ValueError(
            "IR-1 并行组成员数必须和融合算子的 participants 一致；"
            "否则 Ring/Row-Column 的通信步数没有明确语义"
        )
    candidates: List[SwizzlePlan] = []
    for pattern in pattern_candidates(ir0.fusion, embedding.mesh):
        for split_dim in split_dimensions(pattern, ir0.fusion):
            for tile in candidate_tiles(ir0.fusion, embedding.mesh, pattern, split_dim): # 三个剪枝缩小决策空间
                plan = evaluate_plan(ir0, embedding, pattern, split_dim, tile, eta_fn=eta_fn)
                if plan.feasible: # evaluate_plan 评价一个组合，返回 SwizzlePlan；if plan.feasible 只留可行的
                    candidates.append(plan) # 加到候选列表
    if not candidates: # 没候选就报错
        raise RuntimeError("没有满足 SRAM/在飞分块约束的候选 Swizzle 计划")
    best = min(candidates, key=lambda p: p.objective) # 获取到candidates列表里objective最小的对象，min(比较数据，比较规则)
    shortlist_limit = best.objective * 1.08 # 按 8% 误差圈出一个短名单
    shortlist = [p for p in candidates if p.objective <= shortlist_limit] # 所有 objective ≤ 阈值 的候选
    if ir0.fusion.is_moe:
        robust: List[Tuple[float, SwizzlePlan, SwizzlePlan]] = []
        for p in shortlist:
            mean = p.objective
            p95 = evaluate_plan(
                ir0, embedding, p.pattern, p.split_dim, p.tile,
                payload_scale=moe_p95_scale, eta_fn=eta_fn, # 假设 token 量涨到 1.35 倍，重新算这个方案要多久
            )
            robust.append((max(mean, p95.objective), p, p95)) # 往 robust 列表里加一个三元组，三样东西打包在一起
            # A 在正常负载下最优，但 B 在最坏情况下更稳，所以选 B
            # 先按 mean 选 best（choose_plan 前面）
            # MoE 再用 p95 复查短名单
        selected: SwizzlePlan
        _, selected, p95_plan = min(robust, key=lambda x: x[0]) 
        selected.notes.append(f"p95 objective={p95_plan.objective:.3e}")
        best = selected
    return best, candidates


@dataclass
class GraphNode:
    """C/MLIR 图中一个逻辑节点的 Python 对照物。"""

    name: str
    op: str
    fusion: Optional[FusionOp] = None
    selected: Optional[SwizzlePlan] = None


@dataclass
class Graph:
    # 逻辑层面的nodes和edges
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    # default_factory=dict 的意思是：每次创建实例时，调用 dict() 生成一个新的空字典。
    edges: List[Tuple[str, str]] = field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        if node.name in self.nodes:
            raise ValueError(f"重复图节点: {node.name}")
        self.nodes[node.name] = node # 赋值Graph的nodes属性

    def add_edge(self, source: str, target: str) -> None:
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("边必须连接已存在的节点")
        self.edges.append((source, target))

    def fuse_adjacent(self) -> List[str]:
        """识别 GEMM 与相邻 collective，并把它们合成一个融合节点。

        这是第五章更大的 Graph Optimizer 的最小切片：这里不修改数学
        图，只给融合机会命名；真正的物理核组划分可以在此结果上继续做。
        """
        fused: List[str] = []
        for source, target in self.edges:
            a, b = self.nodes[source], self.nodes[target]
            if a.op == "gemm" and b.op in {"allgather", "reducescatter", "allreduce", "alltoall"}:
                fused.append(f"{source}+{target}")
            elif b.op == "gemm" and a.op in {"allgather", "reducescatter", "allreduce", "alltoall"}:
                fused.append(f"{source}+{target}")
        return fused # 返回一个 所有融合机会 的列表 [ag0+gemm, ag1+gemm,...]

    def optimize(self, embedding: IR1Embedding) -> List[SwizzlePlan]:
        plans: List[SwizzlePlan] = []
        for node in self.nodes.values():
            if node.fusion is None:
                continue
            ir0 = IR0.from_fusion(node.fusion) # 构建一个IR0
            best, _ = choose_plan(ir0, embedding)
            node.selected = best # 把选出的计划存回节点(SwizzlePlan)
            plans.append(best)
        return plans # 返回所有融合节点的最优计划列表


def make_demo_graph() -> Graph:
    graph = Graph()
    graph.add_node(GraphNode("gemm0", "gemm"))
    graph.add_node(GraphNode("ag0", "allgather"))
    graph.add_node(GraphNode("fusion0", "fusion", FusionOp("fusion0", FusionKind.AG_GEMM, 1024, 1024, 4096, participants=4)))
    graph.add_node(GraphNode("moe0", "fusion", FusionOp("moe0", FusionKind.DISPATCH_GEMM, 2048, 4096, 1024, participants=4, payload_bytes=8e6)))
    graph.add_edge("ag0", "gemm0")
    graph.add_edge("gemm0", "fusion0")
    return graph


def run_demo(as_json: bool = False) -> None:
    # 2x2 是 Ring 可行且每条环边均为单跳的最小二维案例。
    mesh = Mesh(rows=2, cols=2)
    rank_to_coord = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
    cycle = ring_cycle(mesh.rows, mesh.cols) or [] # or : 第二志愿选择
    neighbors = list(
        zip(
            range(len(cycle)) , list(range(1, len(cycle))) + [0] # 这里是序列左移配对，list[ 0→1, 1→2, 2→3, 3→0 ]
            ) 
        )
    embedding = build_ir1_embedding(mesh, rank_to_coord, neighbors)
    # embedding 提供物理信息：告诉 choose_plan 逻辑边在物理上走哪、带宽多少
    graph = make_demo_graph()
    # graph 提供算子信息：告诉 optimize 有哪些融合算子、形状多大
    plans = graph.optimize(embedding)
    # optimize 把两者结合：对每个融合算子，用物理信息评估候选计划
    output = {
        "mesh": {"rows": mesh.rows, "cols": mesh.cols, "ring_cycle": cycle},
        "ir1": {
            "transit_dies": sorted(embedding.transit_dies),
            "beq_gbps": next( # 取iter列表第一个
                iter(
                    embedding.all_equivalent_bandwidths().values()
                    )
                    ) / 1e9,
        },
        "fused_edges": graph.fuse_adjacent(),
        "plans": [p.to_json() for p in plans],
    }
    if as_json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return
    print("Mesh Swizzle 第四章原型 demo")
    print(f"Mesh: {mesh.rows}x{mesh.cols}, Ring cycle: {cycle}")
    print(f"IR-1 transit dies: {sorted(embedding.transit_dies)}")
    print(f"IR-1 representative Beq: {output['ir1']['beq_gbps']:.2f} GB/s")
    print(f"Graph fusion opportunities: {graph.fuse_adjacent()}")
    for p in plans:
        print(
            f"{p.pattern:16s} split={p.split_dim} tile={p.tile:4d} "
            f"chunks={p.num_chunks:3d} T={p.total_time*1e6:8.3f} us "
            f"J={p.objective*1e6:8.3f} us eta-note={p.notes[0]}"
        )
        print("  schedule:", p.schedule[:3])


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 4 Mesh Swizzle prototype")
    parser.add_argument("--demo", action="store_true", help="运行内置案例")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出 demo 结果")
    args = parser.parse_args()
    # 当前版本只有一个教学 demo；保留 --demo 是为了让命令语义清楚，
    # 后续增加外部 JSON 输入时可以自然扩展这里。
    run_demo(args.json)


if __name__ == "__main__":
    from mesh_overlap import main as updated_main

    updated_main()
