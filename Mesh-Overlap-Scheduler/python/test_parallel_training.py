"""Execution-only parallelism must preserve original training selection."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from deployment_space import Hardware,Model,Scenario
from deployment_search import Domain
import realistic_deployment as realistic
from run_parallel_training import compute_micro,merge_case

class ParallelTrainingTest(unittest.TestCase):
    def test_out_of_order_micro_results_preserve_config_ids_and_times(self):
        model=Model('toy_parallel','Toy',2,32,64,4,4,8,64,200000,value_dim=8,experts=4,top_k=2)
        hw=Hardware(die_rows=2,die_cols=2)
        settings={'training':{'global_batch':4,'micro_batches':[1,2],'wafer_budgets':{model.id:1}}}
        original=realistic.search_deployment
        with redirect_stdout(io.StringIO()):
            reference=realistic.search_training(model,hw,settings['training'],16,'SS')
            with tempfile.TemporaryDirectory() as td:
                output=Path(td);cache=output/'cache';cache.mkdir();paths={}
                for micro in (2,1):
                    key,path=compute_micro((model,hw,Scenario('training',16,4,micro_batch=micro,tag='SS'),
                        Domain(pp_degrees=(1,),max_wafers=1,weight_padding=True),cache,'test'))
                    paths[key]=path
                merge_case(model,hw,settings,16,'SS',paths,output,'test')
                for mode,config in (('base',reference.config_base),('W',reference.config_W)):
                    actual=json.loads((output/model.id/'training_SS_s16'/f'config_{mode}_star.json').read_text())
                    self.assertEqual(actual['id'],config.id)
                    self.assertEqual(actual['objective_time_s'],config.objective_s)
        self.assertIs(realistic.search_deployment,original)

if __name__=='__main__':unittest.main()
