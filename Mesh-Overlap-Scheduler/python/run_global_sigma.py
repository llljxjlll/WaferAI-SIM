"""Run deployment search and produce audited consolidated result tables."""
import argparse
from pathlib import Path
try:
    from .deployment_search import main as search_main,ROOT
    from .audit_deployment_results import finalize
except ImportError:
    from deployment_search import main as search_main,ROOT
    from audit_deployment_results import finalize

if __name__=='__main__':
    search_main()
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output',type=Path,default=ROOT/'exps/new_exp1/res')
    args,_=parser.parse_known_args()
    report=finalize(args.output)
    print('Result audit:',report['checks'])
