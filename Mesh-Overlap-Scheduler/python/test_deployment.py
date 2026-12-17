import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
import paper_scheduler as paper
from dataclasses import replace

from deployment_space import Hardware,Group,Model,Scenario,instance_groups,nested_groups
from deployment_dp import (Layout,Variant,chain_dp,chain_exhaustive,linear_variants,
                            conversion,layer_plans,gemm_choices,_pick_linear_chain,
                            weight_storage_shape,layer_padding)
from deployment_search import (Domain,search_deployment,export_result,parameter_state_bytes,
                                _StageSolver,pipeline_dp,_prune_layer_labels,_LayerLabel,_native_frontier)
from deployment_pair_selection import select_case_pairs


class GeometryTests(unittest.TestCase):
    def test_image_hardware_units(self):
        hw=Hardware()
        self.assertEqual(hw.peak_flops_per_die,131.072e12)
        self.assertEqual(hw.hbm_bytes_per_die,64_000_000_000)
        self.assertEqual(hw.sram_bytes_per_die,48*1024**2)
        self.assertEqual(hw.hbm_bandwidth_per_die,3.2768e12)

    def test_ep_nesting_changes_real_hops(self):
        hw=Hardware()
        group=instance_groups(hw,36,1,(6,6))[0]
        compact=nested_groups(group,8,4,'compact_ep')
        sparse=nested_groups(group,8,4,'compact_tp')
        self.assertEqual(max(g.describe(hw)['max_pair_hops'] for g in compact.ep_groups),2)
        self.assertEqual(max(g.describe(hw)['max_pair_hops'] for g in sparse.ep_groups),6)
        self.assertTrue(all(g.describe(hw)['dilation_one'] for g in compact.ep_groups))
        self.assertTrue(any(not g.describe(hw)['dilation_one'] for g in sparse.ep_groups))

    def test_folded_and_oversized_arrays_are_rejected(self):
        hw=Hardware()
        for shape in ((1,32),(4,8),(8,4),(32,1),(3,12)):
            self.assertFalse(instance_groups(hw,math.prod(shape),1,shape))
        self.assertFalse(instance_groups(Hardware(die_rows=3,die_cols=5),6,2,(2,3)))
        invalid=Group(tuple(hw.coords[:32]),(1,32))
        with self.assertRaises(ValueError):invalid.describe(hw)

    def test_arbitrary_wafer_dimensions_and_anisotropic_links(self):
        hw=Hardware(die_rows=3,die_cols=5,d2d_bandwidth_bytes_s_x=2e11,d2d_bandwidth_bytes_s_y=7e11)
        group=instance_groups(hw,6,2,(3,2))
        self.assertEqual(len(group),2)
        self.assertTrue(set(group[0].coords).isdisjoint(group[1].coords))
        self.assertEqual(hw.bandwidth(((0,0),(1,0))),2e11)
        self.assertEqual(hw.bandwidth(((0,0),(0,1))),7e11)

    def test_disabled_dies_are_not_packed_into_rectangles(self):
        hw=Hardware(die_rows=3,die_cols=4,disabled_dies=((0,0),))
        groups=instance_groups(hw,4,1,(2,2))
        self.assertTrue(groups)
        self.assertNotIn((0,0),groups[0].coords)
        self.assertEqual(groups[0].coords,((0,1),(0,2),(1,1),(1,2)))
        self.assertFalse(instance_groups(Hardware(die_rows=3,die_cols=3,disabled_dies=((1,1),)),4,1,(2,2)))


class GlobalDPTests(unittest.TestCase):
    def setUp(self):
        self.hw=Hardware(die_rows=2,die_cols=2,hbm_bytes_per_stack=1000000)
        self.model=Model('toy','Toy',3,32,64,4,4,8,64,40000,value_dim=8)
        self.group=instance_groups(self.hw,4,1,(2,2))[0]

    def test_viterbi_matches_bruteforce_and_beats_local_greedy(self):
        r=Layout();s=Layout(1,2,'','all')
        nodes=((Variant(r,s,1),Variant(r,r,3)),(Variant(r,r,1),Variant(s,r,9)))
        transition=lambda a,b,i:0 if a==b else 10
        result=chain_dp(nodes,(r,s),transition,start=r)
        reference=chain_exhaustive(nodes,(r,),transition)
        self.assertEqual(result.cost_s,reference)
        self.assertEqual(result.cost_s,4)
        self.assertEqual(result.variants[0].cost_s,3)  # local best=1 is globally worse

    def test_linear_forward_backward_storage_is_bound(self):
        variants=linear_variants(self.hw,self.group,16,32,64,'linear',True,'selective','W')
        self.assertTrue(variants)
        for v in variants:
            fwd=next(k for k in v.kernels if k.role=='fwd')
            dx=next(k for k in v.kernels if k.role=='dX')
            dw=next(k for k in v.kernels if k.role=='dW')
            self.assertEqual(dx.weight_layout,fwd.weight_layout.transpose())
            self.assertEqual(dw.output_layout,fwd.weight_layout)

    def test_pipeline_partition_dp_matches_all_cuts(self):
        solver=_StageSolver(self.model,Scenario('training',16,4),self.hw,(self.group,),
                             0,'selective','W',Domain())
        results=pipeline_dp(solver,(1,2,3))
        for pp,value,stages in results:
            reference=math.inf
            for cuts in itertools.combinations(range(1,self.model.layers),pp-1):
                boundaries=(0,)+cuts+(self.model.layers,)
                choices=[solver.solve(a,b,pp-i-1) for i,(a,b) in
                         enumerate(zip(boundaries,boundaries[1:]))]
                if any(v is None for v in choices):
                    continue
                time=(solver.micro_batches+pp-1)*max(v.cost_s for v in choices)+max(v.tail_s for v in choices)
                reference=min(reference,time)
            self.assertAlmostEqual(value,reference)
            self.assertEqual(stages[0].start,0)
            self.assertEqual(stages[-1].end,self.model.layers)
            self.assertTrue(all(a.end==b.start for a,b in zip(stages,stages[1:])))

    def test_automatic_degrees_and_independent_base_W_search(self):
        result=search_deployment(self.model,Scenario('prefill',16,1),self.hw,
                                 Domain(zero_stages=(0,),recompute_modes=('selective',)))
        self.assertGreater(result.stats['feasible_configs'],2)
        self.assertLessEqual(result.config_W.objective_s,result.config_base.objective_s+1e-15)
        for config in (result.config_base,result.config_W):
            self.assertTrue(all(s.hbm_peak_bytes_per_die<=self.hw.usable_hbm_bytes_per_die for s in config.stages))
            self.assertEqual(config.wafer_count,config.pp_degree)

    def test_kv_memory_rejects_insufficient_capacity(self):
        scenario=Scenario('decode',1,64,32768)
        constrained=Hardware(die_rows=1,die_cols=1,hbm_bytes_per_stack=10000)
        with self.assertRaises(ValueError):
            search_deployment(self.model,scenario,constrained,Domain(tp_sizes=(1,)))

    def test_export_pairs_union_roles_and_actual_paths(self):
        result=search_deployment(self.model,Scenario('training',16,4),self.hw,
                                 Domain(tp_sizes=(2,),dp_degrees=(1,),zero_stages=(0,),
                                        recompute_modes=('selective',)))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            summary=export_result(result,path)
            pairs=json.loads((path/'deployment_gemm_submesh_pairs.json').read_text())['pairs']
            representatives=json.loads((path/'gemm_submesh_pairs.json').read_text())['pairs']
            tops=json.loads((path/'topologies.json').read_text())['topologies']
            self.assertFalse(summary['simulation_invoked'])
            self.assertTrue({'fwd','dX','dW'}<={p['role'] for p in pairs})
            self.assertTrue(all(pair['topology_id'] in tops for pair in pairs))
            self.assertTrue(all(pair['selected_by'] for pair in pairs))
            self.assertTrue((path/'config_base_star.json').exists())
            self.assertTrue((path/'config_W_star.json').exists())
            self.assertEqual(len(representatives),len({(p['M'],p['N'],p['K']) for p in pairs if p['occurrences'].get('W',0)}))
            self.assertTrue(all(p['source_config']=='config_W_star.json' for p in representatives))
            self.assertAlmostEqual(sum(p['benchmark_work_share_W'] for p in representatives),1)
            self.assertEqual(sum(p['covered_W_occurrences'] for p in representatives),sum(p['occurrences'].get('W',0) for p in pairs))

    def test_zero_state_formula(self):
        self.assertEqual(parameter_state_bytes(True,0,4),16)
        self.assertEqual(parameter_state_bytes(True,3,4),4)
        self.assertEqual(parameter_state_bytes(False,3,4),2)

    def test_single_case_representative_uses_W_frequency_and_preserves_coverage(self):
        def pair(identity,topology,w_count,base_count):
            return dict(id=identity,M=8,N=16,K=32,name='linear',role='fwd',topology_id=topology,
                        EP_group_topology_ids=[],EP_TP_nesting=None,occurrences={'W':w_count,'base':base_count},
                        analytic_gemm_work_s={'W':w_count/10})
        pairs=[pair('base_only','a',0,1000),pair('less','a',2,0),pair('more','b',3,0)]
        topologies={'a':{'rank_coordinates':[[0,0],[0,1]],'logical_shape':[1,2]},
                    'b':{'rank_coordinates':[[0,0],[1,0]],'logical_shape':[2,1]}}
        config={'id':'W_case_1','parallelism':{'logical_instance_shape':[2,2]}}
        selected=select_case_pairs(pairs,topologies,config)
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]['id'],'more')
        self.assertEqual(selected[0]['covered_W_pair_ids'],['less','more'])
        self.assertEqual(selected[0]['covered_W_occurrences'],5)
        self.assertEqual(selected[0]['scenario_parent_array'],[2,2])
        self.assertEqual(selected[0]['benchmark_work_share_W'],1)
        self.assertNotIn('source_config',pairs[2])

    def test_moe_global_search_and_ep_topology_export(self):
        model=replace(self.model,id='toy_moe',experts=4,top_k=2,dense_prefix=1,parameter_count=200000)
        result=search_deployment(model,Scenario('decode',1,8,16),self.hw,
                                 Domain(tp_sizes=(4,),dp_degrees=(1,)))
        with tempfile.TemporaryDirectory() as directory:
            export_result(result,Path(directory))
            config=json.loads((Path(directory)/'config_W_star.json').read_text())
            layers=[layer for stage in config['stages'] for layer in stage['global_sigma_assignment']]
            moe=[layer for layer in layers if layer['kind']=='moe']
            self.assertTrue(moe)
            self.assertTrue(all(layer['EP_TP'] for layer in moe))
            tops=json.loads((Path(directory)/'topologies.json').read_text())['topologies']
            self.assertTrue(all(key in tops for layer in moe for key in layer['EP_TP']['EP_group_topology_ids']))

    def test_outer_bound_preserves_each_resource_optimum(self):
        scenario=Scenario('training',16,4)
        domain=Domain(tp_sizes=(4,2,1),zero_stages=(0,),recompute_modes=('selective',))
        fast=search_deployment(self.model,scenario,self.hw,domain)
        full=search_deployment(self.model,scenario,self.hw,domain,prune_outer=False)
        self.assertAlmostEqual(fast.config_base.objective_s,full.config_base.objective_s)
        self.assertAlmostEqual(fast.config_W.objective_s,full.config_W.objective_s)
        for name in ('resource_pareto_base','resource_pareto_W'):
            self.assertEqual([(r['wafers'],r['objective_s']) for r in getattr(fast,name)],
                             [(r['wafers'],r['objective_s']) for r in getattr(full,name)])

    def test_indexed_memory_frontier_matches_naive_dominance(self):
        import random
        rng=random.Random(31)
        layouts=(Layout(),Layout(1,2,'','all'))
        labels=[_LayerLabel(rng.randrange(20),rng.randrange(20),rng.randrange(10),rng.choice(layouts),())
                for _ in range(200)]
        actual={(v.time,v.memory,v.transient,v.layout) for v in _prune_layer_labels(labels)}
        expected=set()
        for v in labels:
            if not any(o.layout==v.layout and o.time<=v.time and o.memory<=v.memory and
                       o.transient<=v.transient and (o.time,o.memory,o.transient)!=(v.time,v.memory,v.transient)
                       for o in labels):
                expected.add((v.time,v.memory,v.transient,v.layout))
        self.assertEqual(actual,expected)

    def test_native_frontier_preserves_python_labels_and_tie_order(self):
        if _native_frontier() is None:
            self.skipTest('optional C++ frontier not built')
        import random
        rng=random.Random(918)
        for uniform in (False,True):
            labels=[_LayerLabel(rng.randrange(100),rng.randrange(100),
                               3 if uniform else rng.randrange(8),
                               rng.choice((Layout(),Layout(1,2,'','all'))),()) for _ in range(4000)]
            expected=_prune_layer_labels(labels,use_native=False)
            actual=_prune_layer_labels(labels,use_native=True)
            self.assertEqual([id(v) for v in actual],[id(v) for v in expected])

    def test_vocabulary_tail_padding_is_explicit_and_resident(self):
        model=replace(self.model,vocab=67)
        solver=_StageSolver(model,Scenario('prefill',16,1),self.hw,(self.group,),0,'none','W',Domain())
        cost,head=solver._head(Layout())
        self.assertTrue(math.isfinite(cost))
        self.assertEqual(head.kernels[0].shape[1],67)
        self.assertEqual(head.kernels[0].padded_shape[1],68)
        self.assertIn('extra logits masked',head.kernels[0].note)

    def test_custom_hardware_drives_full_search(self):
        hw=Hardware(die_rows=3,die_cols=5,core_rows=1,core_cols=2,
                    matrix_engine_pes_per_core=1024,clock_hz=1.2e9,
                    d2d_bandwidth_bytes_s_x=1e10,d2d_bandwidth_bytes_s_y=2e10)
        result=search_deployment(self.model,Scenario('prefill',16,1),hw,
                                 Domain(tp_sizes=(1,2,4),pp_degrees=(1,2,3)))
        self.assertEqual(result.hardware.peak_flops_per_die,4.9152e12)
        for group in result.config_W.groups:
            self.assertTrue(set(group.coords)<=set(hw.coords))
        self.assertTrue(result.config_W.objective_s>0)

    def test_capacity_certificate_matches_full_memory_frontier(self):
        model=replace(self.model,kv_heads=1)
        for capacity in (8000,20000,50000):
            hw=replace(self.hw,hbm_bytes_per_stack=capacity)
            group=instance_groups(hw,4,1,(2,2))[0]
            for scenario in (Scenario('decode',1,16,32),Scenario('training',16,4)):
                fast=_StageSolver(model,scenario,hw,(group,),0,'selective','W',Domain())
                exact=_StageSolver(model,scenario,hw,(group,),0,'selective','W',Domain())
                exact.use_fast_paths=False
                exact.use_capacity_lower_bound=False
                exact.reuse_boundary_states=False
                for start,end in ((0,1),(0,3),(1,3)):
                    a=fast.solve(start,end,2);b=exact.solve(start,end,2)
                    self.assertEqual(a is None,b is None)
                    if a is not None:
                        self.assertAlmostEqual(a.cost_s,b.cost_s)

    def test_low_rank_branch_joint_search_matches_pair_enumeration(self):
        r=Layout();s=Layout(1,4,'','all')
        # Ending the first projection at the eventual attention interface r
        # would gather and then immediately redistribute its intermediate.
        nodes=((Variant(r,s,1),Variant(r,r,3)),
               (Variant(s,r,1),Variant(r,r,5)))
        selected=_pick_linear_chain(nodes,(32,64,32),self.hw,self.group,r,r,16,False)
        reference=min(a.cost_s+b.cost_s+
                      conversion(self.hw,self.group,r,a.input_layout,16,32)+
                      conversion(self.hw,self.group,a.output_layout,b.input_layout,16,64)+
                      conversion(self.hw,self.group,b.output_layout,r,16,32)
                      for a,b in itertools.product(*nodes))
        self.assertAlmostEqual(selected.cost_s,reference)
        self.assertEqual(selected.cost_s,2)


class WeightPaddingTests(unittest.TestCase):
    def test_36_die_candidate_and_cost_use_physical_dimensions(self):
        hw=Hardware();group=instance_groups(hw,36,1,(6,6))[0]
        self.assertFalse(gemm_choices(hw,(group,),(16,64,64)))
        choices=gemm_choices(hw,(group,),(16,64,64),weight_padding=True)
        self.assertTrue(choices)
        for choice in choices:
            self.assertEqual(choice.valid_shape,(16,64,64))
            self.assertEqual(choice.padded_shape[1:],(72,72))
            self.assertAlmostEqual(choice.compute_s,2*math.prod(choice.padded_shape)/(36*hw.peak_flops_per_die))
            self.assertGreaterEqual(choice.base_s,choice.compute_s)
            self.assertLessEqual(choice.w_s,choice.base_s)
            self.assertEqual(choice.w_resource.local_shape,
                paper.local_shape(paper.Workload(*choice.padded_shape),paper.Mesh(6,6),
                    paper.Structure(paper.Partition(choice.sigma.comp,choice.sigma.comm),
                                    'grid',(paper.Mechanism.RHO,)*len(choice.sigma.comp),choice.sigma.orientation)))

    def test_fused_forward_dx_dw_share_parameter_shape(self):
        hw=Hardware(die_rows=1,die_cols=3);group=instance_groups(hw,3,1,(1,3))[0]
        variants=linear_variants(hw,group,2,5,10,'mlp_up_gate',True,'full','W',
                                 weight_padding=True,output_blocks=2)
        self.assertTrue(variants)
        for variant in variants:
            for kernel in variant.kernels:
                self.assertEqual(kernel.parameter_valid_shape,(5,10))
                self.assertEqual(kernel.parameter_padded_shape,(6,12))
                self.assertEqual(kernel.parameter_output_blocks,2)
                shape=kernel.padded_shape
                if kernel.role in ('fwd','recompute_fwd'):
                    self.assertEqual(shape[1:],(12,6))
                elif kernel.role=='dX':
                    self.assertEqual(shape[1:],(6,12))
                elif kernel.role=='dW':
                    self.assertEqual(shape[:2],(6,12))

    def test_masked_fused_padding_preserves_forward_and_gradients(self):
        def transpose(a):return list(map(list,zip(*a)))
        def multiply(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
        x=[[i+j-2 for j in range(5)] for i in range(2)]
        w=[[i-2*j for j in range(10)] for i in range(5)]
        dy=[[i+j+1 for j in range(10)] for i in range(2)]
        kp,np=weight_storage_shape(5,10,3,2)
        columns=[(j//5)*(np//2)+j%5 for j in range(10)]
        xp=[row+[0]*(kp-5) for row in x];wp=[[0]*np for _ in range(kp)]
        dyp=[[0]*np for _ in range(2)]
        for i in range(5):
            for j,c in enumerate(columns):wp[i][c]=w[i][j]
        for i in range(2):
            for j,c in enumerate(columns):dyp[i][c]=dy[i][j]
        yp=multiply(xp,wp)
        self.assertEqual([[row[c] for c in columns] for row in yp],multiply(x,w))
        self.assertEqual([row[:5] for row in multiply(dyp,transpose(wp))],multiply(dy,transpose(w)))
        dwp=multiply(transpose(xp),dyp)
        self.assertEqual([[dwp[i][c] for c in columns] for i in range(5)],multiply(transpose(x),dy))
        self.assertTrue(all(value==0 for value in dwp[5]))
        self.assertTrue(all(row[5]==row[11]==0 for row in dwp))

    def test_moe_padding_counts_inactive_resident_experts(self):
        hw=Hardware(die_rows=2,die_cols=3);group=instance_groups(hw,6,1,(2,3))[0]
        model=Model('toy','Toy',1,10,7,2,2,5,18,100000,experts=4,top_k=1,value_dim=5)
        nested=nested_groups(group,4,2,'compact_tp')
        padding,scratch=layer_padding(model,Scenario('decode',1,1,16),group,'moe',nested)
        expected=(4*(12*12-10*10)+(12*6-10*4))/6
        expected+=4*((12*24-10*14)+(12*12-7*10))/6
        self.assertAlmostEqual(padding,expected)
        self.assertGreater(scratch,0)
        # The shared instance format keeps resident bytes and DP/FSDP tail
        # independent of EP choice, as required by the stage dominance rule.
        other=layer_padding(model,Scenario('decode',1,1,16),group,'moe',nested_groups(group,4,1,'compact_tp'))
        self.assertEqual((padding,scratch),other)

    def test_padding_search_keeps_exact_candidates_and_never_degrades(self):
        hw=Hardware(die_rows=3,die_cols=3,hbm_bytes_per_stack=1000000)
        model=Model('toy','Toy',2,32,64,4,4,8,67,40000,value_dim=8)
        scenario=Scenario('prefill',16,1)
        domain=Domain(tp_sizes=(9,4,3),dp_degrees=(1,),zero_stages=(0,),recompute_modes=('selective',))
        exact=search_deployment(model,scenario,hw,domain)
        padded=search_deployment(model,scenario,hw,replace(domain,weight_padding=True))
        self.assertLessEqual(padded.config_base.objective_s,exact.config_base.objective_s+1e-15)
        self.assertLessEqual(padded.config_W.objective_s,exact.config_W.objective_s+1e-15)
        self.assertGreater(padded.stats['padded_outer_families'],0)
        self.assertGreater(padded.stats['exact_outer_families'],0)

    def test_padded_hbm_and_fast_certificate_match_full_frontier(self):
        hw=Hardware(die_rows=3,die_cols=3,hbm_bytes_per_stack=25000)
        group=instance_groups(hw,9,1,(3,3))[0]
        model=Model('toy','Toy',3,12,24,3,3,4,24,10000,value_dim=4)
        domain=Domain(weight_padding=True)
        for scenario in (Scenario('training',16,4),Scenario('decode',1,16,32),Scenario('prefill',16,1)):
            fast=_StageSolver(model,scenario,hw,(group,),0,'selective','W',domain)
            full=_StageSolver(model,scenario,hw,(group,),0,'selective','W',domain)
            full.use_fast_paths=False;full.use_capacity_lower_bound=False;full.reuse_boundary_states=False
            for start,end in ((0,1),(0,3),(1,3)):
                a,b=fast.solve(start,end,2),full.solve(start,end,2)
                self.assertEqual(a is None,b is None)
                if a:
                    self.assertAlmostEqual(a.cost_s,b.cost_s)
                    self.assertAlmostEqual(a.hbm_peak_bytes_per_die,a.weight_bytes_per_die+
                                           a.saved_activation_or_kv_bytes_per_die+a.transient_bytes_per_die)
                    factor=parameter_state_bytes(scenario.phase=='training',0,1)
                    self.assertAlmostEqual(a.layer_parameter_padding_state_bytes_per_die,
                                           factor*sum(v.parameter_padding_elements_per_die for v in a.layers))


if __name__=='__main__':
    unittest.main()
