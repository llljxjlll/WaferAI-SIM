"""Routed directed-link, endpoint and transit demand for simultaneous groups.

AG/RS use the same open-chain trees as deployment_dp.collective_template.
Transit forwarding uses NoC ports without SRAM or endpoint DTE, as in exp1.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from deployment_space import route

@dataclass(frozen=True)
class Traffic:
    links: tuple = ()
    endpoints: tuple = ()
    transit: tuple = ()
    max_hops: int = 0
    startups: int = 0

    def scaled(self, scale):
        return Traffic(tuple((edge,value*scale) for edge,value in self.links),
                       tuple((die,value*scale) for die,value in self.endpoints),
                       tuple((die,tuple((a,b,v*scale) for a,b,v in flows)) for die,flows in self.transit),
                       self.max_hops,self.startups)

    def reversed(self):
        """Combine/gradient reverses the same physical flow, not a new XY route."""
        return Traffic(tuple(sorted(((b,a),v) for (a,b),v in self.links)),
                       self.endpoints,
                       tuple((d,tuple(sorted((b,a,v) for a,b,v in flows))) for d,flows in self.transit),
                       self.max_hops,self.startups)

    @property
    def max_endpoint_bytes(self):
        return max((v for _,v in self.endpoints),default=0.)

    def floor(self, hw):
        return max((v/hw.bandwidth(edge) for edge,v in self.links),default=0.)

    def tail(self, hw):
        return self.startups*hw.collective_startup_s+self.max_hops*hw.hop_latency_s


def _port(center, other):
    dr,dc=other[0]-center[0],other[1]-center[1]
    return {(0,-1):'W',(0,1):'E',(-1,0):'N',(1,0):'S'}[(dr,dc)]


@lru_cache(maxsize=32768)
def unit_traffic(hw, members, operation):
    q=len(members); flows=[]
    if q<=1:
        return Traffic()
    if operation=='all_to_all':
        flows=[(a,b,1/q) for a in members for b in members if a!=b]
    else:
        for source in range(q):
            for step in (-1,1):
                index=source
                while 0<=index+step<q:
                    a,b=members[index],members[index+step]
                    if operation=='reduce_scatter': a,b=b,a
                    flows.append((a,b,1/q));index+=step
    links=defaultdict(float);endpoints=defaultdict(float);transit=defaultdict(lambda:defaultdict(float));hops=0
    for a,b,amount in flows:
        path=route(a,b,hw.disabled_dies,hw.die_rows,hw.die_cols)
        hops=max(hops,len(path)-1)
        endpoints[a]+=amount;endpoints[b]+=amount
        for edge in zip(path,path[1:]): links[edge]+=amount
        for before,die,after in zip(path,path[1:],path[2:]):
            transit[die][_port(die,before),_port(die,after)]+=amount
    return Traffic(tuple(sorted(links.items())),tuple(sorted(endpoints.items())),
                   tuple((die,tuple((a,b,v) for (a,b),v in sorted(items.items())))
                         for die,items in sorted(transit.items())),hops,1)


def combine(traffics, startups=None):
    links=defaultdict(float);endpoints=defaultdict(float);transit=defaultdict(lambda:defaultdict(float))
    traffics=tuple(traffics)
    for t in traffics:
        for e,v in t.links: links[e]+=v
        for d,v in t.endpoints: endpoints[d]+=v
        for d,flows in t.transit:
            for a,b,v in flows: transit[d][a,b]+=v
    return Traffic(tuple(sorted(links.items())),tuple(sorted(endpoints.items())),
                   tuple((d,tuple((a,b,v) for (a,b),v in sorted(items.items())))
                         for d,items in sorted(transit.items())),
                   max((t.max_hops for t in traffics),default=0),
                   sum(t.startups for t in traffics) if startups is None else startups)


@lru_cache(maxsize=32768)
def a2a_traffic(hw, groups, bytes_per_rank):
    return combine((unit_traffic(hw,g.coords,'all_to_all').scaled(bytes_per_rank) for g in groups),
                   startups=int(any(g.size>1 for g in groups)))


@lru_cache(maxsize=65536)
def tp_traffic(hw, groups, streams, orientation):
    traffic=[];startups=0
    for index,st in enumerate(streams):
        if st.ranks<=1: continue
        operations=('reduce_scatter','all_gather') if st.collective=='all_reduce' else (st.collective,)
        startups+=len(operations)
        for group in groups:
            members=(group.coords,) if st.axis=='all' else group.axis_groups(index if orientation=='xy' else 1-index)
            for line in members:
                for op in operations:
                    traffic.append(unit_traffic(hw,line,op).scaled(st.tensor_bytes))
    return combine(traffic,startups=startups)
