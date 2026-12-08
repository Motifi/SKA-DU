"""Audit serving AP counts on the full deterministic K=10 and K=30 test sets."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
from cf_mimo.evaluation import EvalConfig,generate_test_set
from cf_mimo.evaluation.util import build_topk_association_batch

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert not args.output.exists();torch.set_num_threads(1);report={}
    for k in [10,30]:
        cfg=EvalConfig(K_list=[k]);counts=[];hasher=hashlib.sha256()
        for i in range(100):
            cf,h=generate_test_set(cfg,k,i);s=build_topk_association_batch(h,cf)
            hasher.update(s.numpy().tobytes());counts.append(s.sum(1).numpy())
        n=np.concatenate(counts)
        stats={'observations':int(n.size),'no_serving_AP':int((n==0).sum()),
               'mean_serving_APs':float(n.mean()),'support_sha256':hasher.hexdigest()}
        if k==30:
            source=ROOT/'compare/results/per_user_cdf_20261106/per_user_rates_K30.csv'
            df=pd.read_csv(source);stats['rate_data_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
            stats['rate_checks']={}
            for name,g in df.groupby('algorithm'):
                r=g.sort_values(['sample_id','user_idx']).rate_bps_hz.to_numpy().reshape(1000,k);low=r<1e-6
                stats['rate_checks'][name]={'near_zero_rate':int(low.sum()),
                    'unserved_near_zero_rate':int((low&(n==0)).sum()),'served_near_zero_rate':int((low&(n>0)).sum())}
        report[k]=stats
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
