from __future__ import annotations

from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from deployment_inputs import DeploymentCatalog,legacy_parameters
from gemm_metrics import compare_gemms
from evaluate import (build_results,training_performance,joint_pd_performance,validate_fleet,
                      Hardware,Group,Placement,MODEL_ORDER)


def kernel(name='linear',role='fwd',m=8,n=4,k=4,multiplicity=1,base=4.0,w=2.0):
    return dict(name=name,role=role,M=m,N=n,K=k,multiplicity=multiplicity,T_base_s=base,T_W_s=w)


def config(mode,kernels,shape=(1,1)):
    return dict(mode=mode,scenario=dict(phase='training'),parallelism=dict(logical_instance_shape=list(shape)),stages=[dict(global_sigma_assignment=[dict(layer_index=0,GEMMs=kernels)],lm_head=[])])


class GEMMTests(unittest.TestCase):
    def test_all_real_GEMM_roles_and_head_included_but_non_GEMMs_excluded(self):
        ks=[kernel('linear','fwd'),kernel('linear','dX'),kernel('linear','dW'),
            kernel('attention_qk','attention_fwd'),kernel('router','fwd')]
        b=config('base',ks);w=config('W',deepcopy(ks))
        for c in (b,w):
            c['stages'][0]['lm_head']=[kernel('lm_head')]
            c['stages'][0]['global_sigma_assignment'][0].update(cost_s=1e9,conversion_s=1e8,non_gemm_s=1e7,EP_TP={'EP':4,'TP':2})
        r=compare_gemms([b],[w])
        self.assertEqual(r['gemm_operator_count'],6)
        self.assertEqual(r['mean_gemm_speedup'],2)
        self.assertTrue(all(item['name'] not in ('A2A','DISPATCH_GEMM','norm') for item in r['selected_GEMMs']))

    def test_multiplicity_already_in_service_time_and_work_normalization(self):
        b=config('base',[kernel(multiplicity=8,base=8)])
        w=config('W',[kernel(multiplicity=16,w=8)])
        r=compare_gemms([b],[w]);item=r['selected_GEMMs'][0]
        self.assertEqual(item['baseline_service_s'],8)
        self.assertEqual(item['optimized_service_s'],8)
        self.assertEqual(r['mean_gemm_speedup'],2)

    def test_recompute_is_part_of_forward_node_not_mismatched_new_operator(self):
        b=config('base',[kernel()]);w=config('W',[kernel(),kernel(role='recompute_fwd')])
        r=compare_gemms([b],[w])
        self.assertEqual(r['gemm_operator_count'],1)
        self.assertEqual(r['optimized_unmatched'],[])
        self.assertEqual(r['selected_GEMMs'][0]['optimized_recompute_matrices'],1)
        self.assertEqual(r['mean_gemm_speedup'],2)

    def test_controlled_comparison_keeps_W_core_mapping(self):
        ks=[dict(kernel(base=4,w=2),same_schedule_T_base_s=9)]
        r=compare_gemms([config('base',ks)],[config('W',deepcopy(ks))])
        self.assertEqual(r['mean_gemm_speedup'],2)
        self.assertEqual(r['same_W_deployment_mean_overlap_speedup'],4.5)

    def test_time_weighted_mean_follows_service_time_not_node_count(self):
        # Long node: 8s -> 2s (4x); short node: 1s -> 1s (1x).
        ks_b=[kernel('long',base=8),kernel('short',base=1)]
        ks_w=[kernel('long',w=2),kernel('short',w=1)]
        r=compare_gemms([config('base',ks_b)],[config('W',ks_w)])
        self.assertEqual(r['mean_gemm_speedup'],2.5)
        self.assertEqual(r['time_weighted_gemm_speedup'],3)

    def test_time_weighted_mean_normalizes_different_work(self):
        # W does half the work in half the time: equal FLOP/s, speedup 1.
        b=config('base',[kernel(m=8,base=4)]);w=config('W',[kernel(m=4,w=2)])
        r=compare_gemms([b],[w])
        self.assertEqual(r['time_weighted_gemm_speedup'],1)

    def test_per_die_speedup_removes_larger_instance_mesh(self):
        # W runs the same GEMM 4.5x faster on 9 dies instead of 2.
        b=config('base',[kernel(base=9)],shape=(2,1));w=config('W',[kernel(w=2)],shape=(3,3))
        r=compare_gemms([b],[w])
        self.assertEqual(r['time_weighted_gemm_speedup'],4.5)
        self.assertEqual(r['time_weighted_per_die_gemm_speedup'],1)
        self.assertEqual(r['selected_GEMMs'][0]['optimized_instance_dies'],9)

    def test_different_meshes_can_reduce_individual_GEMM_speed_despite_system_gain(self):
        b=config('base',[kernel(base=1)])
        w=config('W',[kernel(base=4,w=2)])
        r=compare_gemms([b],[w])
        self.assertEqual(r['mean_gemm_speedup'],.5)
        self.assertEqual(r['same_W_deployment_mean_overlap_speedup'],2)


class FullEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat=DeploymentCatalog();cls.data=build_results()

    def test_all_current_parent_and_expert_TP_groups_are_at_least_two(self):
        settings=self.cat.inputs['experiment']
        for phase in ('training','serving'):
            self.assertGreaterEqual(settings[phase]['min_tp_degree'],2)
            self.assertGreaterEqual(settings[phase]['min_expert_tp_degree'],2)
        for model in MODEL_ORDER:
            for tag in ('SS','LS'):
                for phase in ('training','prefill','decode'):
                    for mode in ('base','W'):
                        entry=self.cat.load(model,tag,phase,mode);c=entry['config']
                        self.assertGreaterEqual(c['parallelism']['dense_TP'],2)
                        for stage in c['stages']:
                            for layer in stage['global_sigma_assignment']:
                                if layer['EP_TP']:self.assertGreaterEqual(layer['EP_TP']['TP'],2)
                            kernels=stage['lm_head']+[k for l in stage['global_sigma_assignment'] for k in l['GEMMs']]
                            for k in kernels:
                                self.assertGreaterEqual(len(entry['topologies'][k['topology_id']]['rank_coordinates']),2)

    def test_exact_case_matrix_uses_current_deployment_recipes(self):
        for key in ('training','inference','prefill','decode'):
            rows=self.data[key]
            self.assertEqual(len(rows),12)
            self.assertEqual({(r['model_id'],r['length_tag']) for r in rows},
                {(m,t) for m in MODEL_ORDER for t in ('SS','LS')})
            self.assertEqual({r['sequence_length'] for r in rows},{2048,32768})
        self.assertEqual(legacy_parameters()['TRAIN_SEQUENCE_LENGTHS'],(2304,36864))
        self.assertEqual(self.data['validation']['configs_verified'],72)

    def test_each_side_references_its_own_independent_optimum(self):
        for row in self.data['training']:
            self.assertTrue(row['baseline_source']['path'].endswith('config_base_star.json'))
            self.assertTrue(row['optimized_source']['path'].endswith('config_W_star.json'))
            self.assertEqual(row['global_batch'],1024)
            self.assertEqual(row['baseline']['tokens_per_iteration'],row['optimized']['tokens_per_iteration'])
        for row in self.data['inference']:
            for p in ('prefill','decode'):
                self.assertTrue(row['baseline_sources'][p]['path'].endswith('config_base_star.json'))
                self.assertTrue(row['optimized_sources'][p]['path'].endswith('config_W_star.json'))

    def test_system_speedup_is_optimized_over_baseline_throughput(self):
        for key in ('training','inference','prefill','decode'):
            for r in self.data[key]:
                self.assertAlmostEqual(r['system_speedup'],r['performance_optimized']/r['performance_base'])

    def test_inference_includes_prefill_full_decode_KV_and_headroom(self):
        for row in self.data['inference']:
            for mode in ('baseline','optimized'):
                p=row[mode]
                self.assertEqual(p['decode_steps'],511)
                self.assertEqual(p['output_tokens'],512)
                self.assertEqual(p['decode_context_length'],p['prompt_length']+511)
                expected=.8*min(p[k] for k in ('prefill_capacity_requests_s','decode_capacity_requests_s','KV_capacity_requests_s'))
                self.assertAlmostEqual(p['requests_per_s'],expected)
                self.assertAlmostEqual(p['output_tokens_per_s'],512*expected)
                self.assertAlmostEqual(p['request_service_latency_s'],p['TTFT_service_s']+511*p['decode_step_s'])
                self.assertFalse(p['queue_SLO_verified'])
                self.assertGreater(p['KV_handoff_s'],0)

    def test_prefill_or_KV_can_limit_inference_even_when_decode_is_fast(self):
        cat=self.cat;model='llama2_7b';tag='SS'
        b=cat.load(model,tag,'prefill','base')['config'];d=cat.load(model,tag,'decode','base')['config']
        import evaluate
        hw=Hardware.from_dict(cat.inputs['hardware']);settings=cat.inputs['experiment']['serving']
        m=next(m for m in evaluate.load_models(evaluate.REPO/cat.inputs['experiment']['model_manifest_directory']) if m.id==model)
        with patch('evaluate.close'):
            with patch('evaluate.kv_transport',return_value=(1e-6,0)):
                # Raising TTFT's service threshold isolates the bandwidth
                # bottleneck; does not change original persisted inputs.
                settings=deepcopy(settings);settings['ttft_limits_s']['SS']=1e10
                p=joint_pd_performance(b,d,hw,settings,m)
                self.assertEqual(p['bottleneck'],'KV')
                self.assertLess(p['requests_per_s'],p['decode_capacity_requests_s'])

    def test_overlapping_fleets_and_csv_config_mixups_are_rejected(self):
        hw=Hardware(die_rows=2,die_cols=2);g=Group(((0,0),),(1,1))
        with self.assertRaises(ValueError): validate_fleet(Placement(((0,g),),((0,g),)),hw,1)
        cat=self.cat
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'resolved_inputs.json').write_text(json.dumps(cat.inputs))
            entry=cat.load('llama2_7b','SS','training','base');row=dict(entry['row'])
            row['file']='config_W_star.json'
            (root/'config_W_star.json').write_text(json.dumps(entry['config']))
            with (root/'optimal_configs.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
            wrong=DeploymentCatalog(root)
            with self.assertRaises(ValueError): wrong.load('llama2_7b','SS','training','base')

    def test_all_logical_GEMMs_have_both_sides_and_figures_have_correct_labels(self):
        for r in self.data['prefill']:
            self.assertEqual(r['workload'],'prefill_same_instance_capacity')
            for point in ('same_instance_at_W_point','same_instance_at_base_point'):
                self.assertGreater(r[point]['speedup'],1)
        for key in ('training','inference','decode'):
            for r in self.data[key]:
                self.assertFalse(r['baseline_unmatched']);self.assertFalse(r['optimized_unmatched'])
                self.assertGreater(r['gemm_operator_count'],0)
        figure=(ROOT/'figures/inference_request_e2e.svg').read_text()
        self.assertNotIn('GEMM speedup',figure)
        self.assertEqual(figure.count('data-role="ideal-bound-point"'),12)
        self.assertIn('normalized throughput (log)',figure)
        prefill=(ROOT/'figures/inference_prefill_e2e.svg').read_text()
        self.assertIn('normalized latency (log)',prefill)
        self.assertNotIn('normalized throughput',prefill)
        for key in ('training','inference','prefill','decode'):
            for r in self.data[key]:
                self.assertGreaterEqual(r['ideal_overlap_bound_speedup'],r['system_speedup']-1e-12)
        self.assertNotIn('operator-speedup',figure)
        self.assertIn('system speedup',figure)
        self.assertNotIn('mean operator speedup',figure)
        self.assertIn('prefill + full decode + KV transfer',figure)


if __name__=='__main__':
    unittest.main()
