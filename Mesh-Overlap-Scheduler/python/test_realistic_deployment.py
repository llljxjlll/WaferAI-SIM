import json
import math
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from dataclasses import replace

from deployment_space import Hardware, Model, Scenario, instance_groups
from deployment_search import Domain, DeploymentResult, search_deployment, export_result
from realistic_deployment import (Placement, fleet_placements, kv_transport, reserved_hardware,
    instance_profiles, serving_score, cache_bytes_per_token, place_instance)


class ResourceDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.hw=Hardware(die_rows=2,die_cols=2)
        self.model=Model('toy','Toy',2,32,64,4,4,8,64,40000,value_dim=8)

    def test_physical_geometry_rejects_area_only_feasible_pair(self):
        # 9+24<36 is insufficient: these rectangles cannot share a 6x6.
        self.assertFalse(fleet_placements(Hardware(),(3,3),(4,6),1))
        self.assertTrue(fleet_placements(Hardware(),(3,6),(3,6),1))
        self.assertTrue(fleet_placements(Hardware(),(6,6),(6,6),2))

    def test_fleet_replicas_are_independent_of_request_batch(self):
        choices=fleet_placements(self.hw,(1,1),(1,1),1)
        self.assertTrue(any(p.counts==(2,2) for p in choices))
        for p in choices:
            occupied=set()
            for w,g in p.prefill+p.decode:
                for coord in g.coords:
                    self.assertNotIn((w,coord),occupied)
                    occupied.add((w,coord))

    def test_disabled_dies_never_placed(self):
        hw=replace(self.hw,disabled_dies=((0,0),))
        for p in fleet_placements(hw,(1,1),(1,1),2):
            self.assertTrue(all((0,0) not in g.coords for _,g in p.prefill+p.decode))

    def test_KV_reservation_and_cross_wafer_bottleneck(self):
        hw=Hardware(die_rows=1,die_cols=2,inter_wafer_bandwidth_bytes_s=1e6)
        a,b=instance_groups(hw,1,2,(1,1))
        local=Placement(((0,a),),((0,b),))
        remote=Placement(((0,a),),((1,b),))
        lt,_=kv_transport(hw,local,.25);rt,_=kv_transport(hw,remote,.25)
        self.assertGreater(rt,lt*100)
        self.assertAlmostEqual(rt,1/(.25e6))
        service=reserved_hardware(hw,.25)
        self.assertAlmostEqual(service.local_bandwidth_per_die,hw.local_bandwidth_per_die*.75)
        self.assertEqual(service.hbm_bytes_per_die,hw.hbm_bytes_per_die)

    def test_joint_score_enforces_SLO_and_transport_capacity(self):
        sc=Scenario('prefill',16,2)
        pc=instance_profiles(self.model,self.hw,sc,(1,1),Counter())['W']
        ds=Scenario('decode',1,4,context_length=23)
        dc=instance_profiles(self.model,self.hw,ds,(1,1),Counter())['W']
        p=fleet_placements(self.hw,(1,1),(1,1),1)[0]
        args=((pc,sc),(dc,ds),p,self.hw,16,8,self.model)
        score=serving_score(*args,100,1,.25,.8,transport=(1e-4,0))
        self.assertIsNotNone(score)
        self.assertAlmostEqual(score['capacity_requests_s'],1/(16*cache_bytes_per_token(self.model)*1e-4))
        self.assertIsNone(serving_score(*args,1e-20,1,.25,.8))
        self.assertIsNone(serving_score(*args,100,1e-20,.25,.8))
        self.assertFalse(score['queue_slo_verified'])

    def test_training_budget_and_fixed_global_batch(self):
        sc=Scenario('training',16,16,micro_batch=2)
        result=search_deployment(self.model,sc,self.hw,Domain(max_wafers=1,weight_padding=True))
        for c in (result.config_base,result.config_W):
            self.assertLessEqual(c.pp_degree,1)
            self.assertEqual(c.dp_degree*c.micro_batches*sc.micro_batch,16)

    def test_prefill_cache_is_resident_until_handoff(self):
        sc=Scenario('prefill',128,2)
        c=instance_profiles(self.model,self.hw,sc,(1,1),Counter())['W']
        expected=sc.global_batch*sc.sequence_length*cache_bytes_per_token(self.model)
        self.assertAlmostEqual(c.stages[0].saved_activation_or_kv_bytes_per_die,expected)

    def test_export_uses_own_mode_batch_and_translated_origin(self):
        bs=Scenario('prefill',16,1);ws=Scenario('prefill',16,2)
        bc=instance_profiles(self.model,self.hw,bs,(1,1),Counter())['base']
        wc=instance_profiles(self.model,self.hw,ws,(1,1),Counter())['W']
        destination=instance_groups(self.hw,1,4,(1,1))[-1]
        wc=place_instance(wc,destination)
        self.assertTrue(all(k.group.coords==destination.coords for s in wc.stages for l in s.layers for k in l.kernels))
        result=DeploymentResult(self.model,ws,self.hw,Domain(),bc,wc,(bc,),(wc,),(),(),{},bs,ws)
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root);export_result(result,directory)
            b=json.loads((directory/'config_base_star.json').read_text())
            w=json.loads((directory/'config_W_star.json').read_text())
            self.assertEqual(b['scenario']['global_batch'],1)
            self.assertEqual(w['scenario']['global_batch'],2)
            pairs=json.loads((directory/'deployment_gemm_submesh_pairs.json').read_text())['pairs']
            self.assertTrue(all(p['scenario']['global_batch']==(1 if p['selected_by']==['base'] else 2) for p in pairs))


if __name__=='__main__':
    unittest.main()
