"""Hard TP bounds apply to parents, experts, all phases and physical traces."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deployment_space import Hardware,Model,Scenario,instance_groups
from deployment_search import Domain,search_deployment,_StageSolver
from realistic_deployment import instance_profiles,training_domain
from run_realistic_deployment import run_job,consolidate
from audit_operator_resources import audit_tp_constraints

class MinimumTPTests(unittest.TestCase):
    def setUp(self):
        self.hw=Hardware(die_rows=2,die_cols=2)
        self.model=Model('tp_toy','TP toy',2,32,64,4,4,8,64,200000,value_dim=8,experts=4,top_k=2)

    def test_explicit_TP1_candidates_are_excluded_before_optimization(self):
        dense=replace(self.model,experts=0)
        d=Domain(tp_sizes=(1,2,4),dp_degrees=(1,),pp_degrees=(1,),zero_stages=(0,),
                 recompute_modes=('selective',),min_tp_degree=2,min_expert_tp_degree=2)
        a=search_deployment(dense,Scenario('prefill',16,1),self.hw,d)
        b=search_deployment(dense,Scenario('prefill',16,1),self.hw,replace(d,tp_sizes=(2,4)))
        for mode in ('base','W'):
            x=getattr(a,'config_'+mode);y=getattr(b,'config_'+mode)
            self.assertGreaterEqual(x.tp_degree,2);self.assertEqual(x.id,y.id)
        with self.assertRaises(ValueError):Domain(min_tp_degree=0)
        with self.assertRaises(ValueError):Domain(min_expert_tp_degree=0)

    def test_expert_TP1_is_removed_even_when_parent_TP_is_four(self):
        g=instance_groups(self.hw,4,1,(2,2))
        s=Scenario('prefill',16,1)
        solver=_StageSolver(self.model,s,self.hw,g,0,'none','W',Domain(min_tp_degree=2,min_expert_tp_degree=2))
        self.assertTrue(solver.feasible)
        self.assertTrue(all(p.ep_tp.tp_degree>=2 for p in solver.options['moe']))
        blocked=_StageSolver(self.model,s,self.hw,g,0,'none','W',Domain(ep_degrees=(4,),min_tp_degree=2,min_expert_tp_degree=2))
        self.assertFalse(blocked.feasible)
        one=instance_groups(self.hw,1,1,(1,1))
        self.assertFalse(_StageSolver(self.model,s,self.hw,one,0,'none','W',Domain(min_tp_degree=2)).feasible)

    def test_PD_single_die_is_rejected_without_cost_evaluation(self):
        with patch('realistic_deployment.gemm_choices',side_effect=AssertionError('TP1 evaluated')):
            self.assertEqual(instance_profiles(self.model,self.hw,Scenario('decode',1,1,16),(1,1),Counter(),2,2),{})

    def test_constraints_reach_parallel_training_domain(self):
        d=training_domain({'wafer_budgets':{'tp_toy':2},'min_tp_degree':2,'min_expert_tp_degree':2},'tp_toy')
        self.assertEqual((d.min_tp_degree,d.min_expert_tp_degree,d.pp_degrees),(2,2,(1,2)))

    def test_PD_export_and_audit_validate_actual_groups(self):
        settings={'lengths':{'SS':16},'training':{'global_batch':4,'micro_batches':[1],
            'wafer_budgets':{'tp_toy':1},'min_tp_degree':2,'min_expert_tp_degree':2},
            'serving':{'wafer_budgets':{'tp_toy':1},'prefill_batches':[1],'decode_batches':[1,2],
            'output_tokens':4,'ttft_limits_s':{'SS':2},'tpot_limit_s':.05,'kv_bandwidth_fraction':.25,
            'capacity_headroom':.8,'min_tp_degree':2,'min_expert_tp_degree':2}}
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);job=run_job((self.model,self.hw,settings,'SS',16,'pd',out,'test',False))
            consolidate(out,[job],[self.model],self.hw,settings,'test')
            for relative in job['cases']:
                tops=json.loads((out/relative/'topologies.json').read_text())['topologies']
                for mode in ('base','W'):
                    c=json.loads((out/relative/f'config_{mode}_star.json').read_text())
                    self.assertGreater(audit_tp_constraints(c,settings['serving'],tops)['kernel_TP_minimum_groups'],0)
                    k=c['stages'][0]['global_sigma_assignment'][0]['GEMMs'][0]
                    tops[k['topology_id']]['rank_coordinates']=[[0,0]]
                    with self.assertRaises(AssertionError):audit_tp_constraints(c,settings['serving'],tops)
                    # Reload so the next config is checked against clean data.
                    tops=json.loads((out/relative/'topologies.json').read_text())['topologies']

if __name__=='__main__':unittest.main()
