"""Physical/accounting regression tests for corrected E2E operator costs."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace

from deployment_space import Hardware, Group, instance_groups
from deployment_dp import gemm_choices, communication, Sigma, linear_variants
from physical_collectives import unit_traffic, tp_traffic, a2a_traffic
from operator_cost import replay_on_hardware
import paper_scheduler as paper
from intra_die_model import replay

ROOT=Path(__file__).resolve().parents[2]

class ResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw=Hardware.from_dict(json.loads((ROOT/'exps/new_exp2/configs/hardware_h1024.json').read_text()))
        cls.group=instance_groups(cls.hw,4,1,(2,2))[0]

    def test_exp1_replay_matches_original_numerical_model(self):
        path=ROOT/'exps/new_exp2/source_snapshots/before_resource_replay/exps/new_exp1/operator_overlap/intra_die.py'
        spec=importlib.util.spec_from_file_location('_original_exp1_replay_oracle',path)
        old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
        for mode in ('no_partition','no_partition_placed','static_partition','phase_switch'):
            for flows in ((),(('W','E',3e7),('N','S',8e6))):
                args=dict(mode=mode,flops_per_die=2e11,local_bytes=3e7,comm_bytes_per_die=2e7,
                          shift_bytes=9e6,transit_flows=flows)
                self.assertEqual(replay(**args).time_s,old.replay(**args).time_s)

    def test_physical_tree_loads_match_existing_route_oracle(self):
        group=Group(((0,0),(0,2),(2,0),(2,2)),(2,2))
        for comp,comm in ((('n',),('k',)),(('k',),None),(('k','n'),('m',))):
            for orientation in ('xy','yx'):
                sigma=Sigma(comp,comm,orientation)
                _,_,_,loads=communication(self.hw,(group,),sigma,(256,256,256),True)
                st=paper.streams(paper.Workload(256,256,256),paper.Mesh(2,2),
                    paper.Structure(paper.Partition(comp,comm),'grid',(paper.Mechanism.RHO,)*len(comp),orientation))
                actual=tp_traffic(self.hw,(group,),st,orientation)
                self.assertEqual(dict(actual.links),loads)
                self.assertTrue(actual.transit)

    def test_combine_reverses_nonsymmetric_physical_routes(self):
        traffic=unit_traffic(self.hw,((0,0),(0,1),(1,0)),'all_to_all')
        reverse=traffic.reversed()
        self.assertNotEqual(traffic.links,reverse.links)
        self.assertEqual(reverse.reversed(),traffic)
        self.assertEqual(dict(reverse.links),{(b,a):v for (a,b),v in traffic.links})
        self.assertEqual(reverse.endpoints,traffic.endpoints)
        self.assertEqual(traffic.reversed().scaled(.25),traffic.scaled(.25).reversed())
        from physical_collectives import Traffic
        self.assertEqual(Traffic().reversed(),Traffic())

    def test_forward_and_gradient_export_opposite_EP_routes(self):
        traffic=unit_traffic(self.hw,((0,0),(0,1),(1,0)),'all_to_all').scaled(1e6)
        group=Group(((0,0),),(1,1))
        variants=linear_variants(self.hw,group,32,64,128,'expert_up_gate',True,'full','W',
                                 attached_a2a=traffic)
        self.assertTrue(variants)
        for v in variants:
            for k in v.kernels:
                expected=() if k.role=='dW' else (traffic.reversed().links if k.role=='dX' else traffic.links)
                self.assertEqual(k.w_resource.directed_link_loads,expected)

    def test_HBM_is_an_independent_once_only_service(self):
        def choices(hw):
            return {c.sigma.key:c for c in gemm_choices(hw,(self.group,),(512,512,512))}
        normal=choices(self.hw)
        slow=choices(replace(self.hw,hbm_bandwidth_bytes_s_per_stack=self.hw.hbm_bandwidth_bytes_s_per_stack/2))
        self.assertTrue(normal)
        for key,a in normal.items():
            b=slow[key]
            self.assertAlmostEqual((b.w_s-a.w_s)/a.memory_s,1,places=9)
            self.assertAlmostEqual((b.base_s-a.base_s)/a.memory_s,1,places=9)
            self.assertEqual(a.w_resource.time_s,b.w_resource.time_s)

    def test_real_endpoint_bottleneck_and_same_phase_ceiling(self):
        normal=gemm_choices(self.hw,(self.group,),(512,512,512))
        slow_hw=replace(self.hw,dte_bandwidth_bytes_s_per_core=1e8)
        slow={c.sigma.key:c for c in gemm_choices(slow_hw,(self.group,),(512,512,512))}
        for c in normal:
            r=c.w_resource
            self.assertLessEqual(r.serial_s/r.time_s,2+1e-9)
            self.assertGreaterEqual(r.time_s+1e-15,r.resource_floor_s)
            self.assertGreater(slow[c.sigma.key].w_s,c.w_s)
            self.assertIn(':'+c.sigma.orientation+':',r.schedule_key)

    def test_transit_consumes_NoC_without_endpoint_DTE_or_SRAM(self):
        result=replay_on_hardware(self.hw,'no_partition_placed',0.,0.,0.,
                                 transit=(('W','E',4e8),))
        self.assertGreater(result.time_s,0)
        self.assertEqual(result.max_dte_bytes,0)
        self.assertEqual(result.max_sram_bytes,0)

    def test_EP_attaches_only_to_forward_and_dx_boundaries(self):
        traffic=a2a_traffic(self.hw,(self.group,),1e6).scaled(.5)
        variants=linear_variants(self.hw,self.group,64,128,256,'expert_up_gate',True,'full','W',
                                 attached_a2a=traffic)
        self.assertTrue(variants)
        for v in variants:
            for k in v.kernels:
                self.assertEqual(k.w_resource.attached_a2a,k.role!='dW')
            self.assertEqual(sum(k.w_resource.attached_a2a for k in v.kernels),3)
        # A per-slot split conserves every physical directed-link byte.
        for edge,value in traffic.links:
            self.assertAlmostEqual(value*2,dict(a2a_traffic(self.hw,(self.group,),1e6).links)[edge])

if __name__=='__main__': unittest.main()
