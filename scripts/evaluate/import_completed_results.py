"""Promote completed K10/K30 quality results into the existing data files.

No solver or timing run is performed. Historical timing values are preserved
with an explicit unverified pairing flag whenever quality is replaced.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
LABELS={'SKA-DU':'TopK Association + AS-DUGNN','WMMSE (100 iters)':'TopK Association + WMMSE',
        'G-R-WMMSE (100 iters)':'TopK Association + G-R-WMMSE','DeepFP-CF':'TopK Association + DeepFP-CF'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    backup=ROOT/'.build/completed_result_import_20261107'
    backup.mkdir(parents=True,exist_ok=False)
    sources={30:ROOT/'compare/results/per_user_cdf_20261106/per_user_rates_K30.csv',
             10:ROOT/'compare/results/user_rate_diagnostics_20261106/K10/per_user_rates_K10.csv'}
    m30=json.loads((sources[30].parent/'manifest.json').read_text())
    m10=json.loads((sources[10].parents[1]/'manifest.json').read_text())
    assert m30.get('finished_utc') and m10.get('finished_utc')
    assert sha(sources[30])==m30['output_sha256']
    assert sha(sources[10])==m10['results']['10']['data_sha256']
    frames=[];quality={};source_names={k:str(p.relative_to(ROOT)).replace('\\','/') for k,p in sources.items()}
    for k,path in sources.items():
        d=pd.read_csv(path);assert len(d)==4*1000*k
        assert not d.duplicated(['algorithm','sample_id','user_idx']).any()
        assert set(d.algorithm)==set(LABELS)
        assert np.isfinite(d.rate_bps_hz).all() and (d.rate_bps_hz>=0).all()
        d['K']=k;d['Algorithm']=d.algorithm.map(LABELS);d['weighted_rate']=d.alpha*d.rate_bps_hz
        for name,g in d.groupby('Algorithm'):
            vals=g.groupby('sample_id').weighted_rate.sum()
            assert len(vals)==1000
            quality[k,name]={'mean':float(vals.mean()),'std':float(vals.std(ddof=1)),
                             'n':1000,'source':source_names[k]}
        frames.append(d)
    allrates=pd.concat(frames,ignore_index=True)
    pending={};changes=[]
    def stage_csv(rel,new,old=None):
        path=ROOT/rel
        if old is None:old=pd.read_csv(path)
        target=backup/'staged'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        new.to_csv(target,index=False)
        pending[rel]=target
        changes.append({'path':rel,'old_rows':len(old),'new_rows':len(new),'before_sha256':sha(path),
                        'after_sha256':sha(target)})
    def stage_json(rel,new):
        path=ROOT/rel;target=backup/'staged'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(new,indent=2)+'\n',encoding='utf-8')
        pending[rel]=target;changes.append({'path':rel,'before_sha256':sha(path),'after_sha256':sha(target)})
    for folder,names in [('baseline_v3',list(LABELS.values())[:3]),('deepfp_cf_allK',[LABELS['DeepFP-CF']])]:
        selected=allrates[allrates.Algorithm.isin(names)].copy()
        rel=f'compare/results/{folder}/detailed_wsr_per_sample_allK.csv'
        old=pd.read_csv(ROOT/rel);mask=old.K.isin([10,30])&old.Algorithm.isin(names)
        newrows=selected.groupby(['K','map_idx','fade_idx','sample_id','Algorithm'],as_index=False).weighted_rate.sum().rename(columns={'weighted_rate':'WSR'})
        new=pd.concat([old[~mask],newrows[old.columns]],ignore_index=True).sort_values(['K','map_idx','fade_idx','Algorithm'],kind='stable')
        assert len(new)==len(old)
        stage_csv(rel,new,old)
        rel=f'compare/results/{folder}/detailed_sinr_per_user_allK.csv'
        old=pd.read_csv(ROOT/rel);mask=old.K.isin([10,30])&old.Algorithm.isin(names)
        selected['SINR']=np.expm1(selected.rate_bps_hz*np.log(2.0))
        selected['SINR_dB']=10*np.log10(selected.SINR.clip(lower=1e-12))
        assert np.allclose(np.log2(1+selected.SINR),selected.rate_bps_hz,rtol=1e-12,atol=1e-12)
        new=pd.concat([old[~mask],selected[old.columns]],ignore_index=True).sort_values(['K','map_idx','fade_idx','Algorithm','user_idx'],kind='stable')
        assert not new.duplicated(['K','sample_id','user_idx','Algorithm']).any()
        stage_csv(rel,new,old)
        rel=f'compare/results/{folder}/comparison_metrics_all_K.csv'
        old=pd.read_csv(ROOT/rel);new=old.copy()
        for k in [10,30]:
            for name in names:
                mask=new.K.eq(k)&new.Algorithm.eq(name);assert mask.sum()==1
                new.loc[mask,'Mean WSR']=quality[k,name]['mean']
        stage_csv(rel,new,old)
    gr=quality[30,LABELS['G-R-WMMSE (100 iters)']]
    assert abs(gr['mean']-202.98763886098396)<1e-8
    rel='compare/results/wmmse_iter_sweep_v2_K30.csv'
    old=pd.read_csv(ROOT/rel);new=old.copy();mask=new.algo.eq('G-R-WMMSE')&new['iter'].eq(100);assert mask.sum()==1
    new.loc[mask,'wsr']=gr['mean']
    new['quality_source']='unchanged historical record';new.loc[mask,'quality_source']=source_names[30]
    new['latency_status']='historical measurement; not rerun by data import'
    new['quality_latency_pair_verified']=False
    stage_csv(rel,new,old)
    rel='compare/results/main_table_K30.csv'
    old=pd.read_csv(ROOT/rel);new=old.copy()
    rows={'WMMSE@100':LABELS['WMMSE (100 iters)'],'G-R-WMMSE@100':LABELS['G-R-WMMSE (100 iters)'],
          'DeepFP-CF':LABELS['DeepFP-CF'],'AS-DUGNN v2 (Ours)':LABELS['SKA-DU']}
    wm=quality[30,LABELS['WMMSE (100 iters)']]['mean']
    for row,name in rows.items():
        mask=new.row.eq(row);assert mask.sum()==1
        new.loc[mask,'mean_wsr_bps_hz']=quality[30,name]['mean']
        new.loc[mask,'pct_of_WMMSE100']=round(100*quality[30,name]['mean']/wm,2)
        new.loc[mask,'wsr_source']=source_names[30]+'; '+name
    new['latency_status']='historical measurement; not rerun by data import'
    new['quality_latency_pair_verified']=False
    stage_csv(rel,new,old)
    rel='compare/results/baseline_v3/parallel_latency_K30.json'
    new=json.loads((ROOT/rel).read_text(encoding='utf-8'))
    block=new['wmmse_grwmmse_wsr_1000_K30']['results']['100']
    block.update(mean_wsr=gr['mean'],std_wsr=gr['std'],n=1000,quality_source=source_names[30])
    block['source_csv_wsr']=gr['mean'];block['abs_diff_vs_source_csv']=0.0;block['matches_source_csv']=True
    for row in new['main_table_K30']:
        if row['model']=='G-R-WMMSE@100':
            row.update(wsr_K30=gr['mean'],wsr_source=source_names[30],quality_latency_pair_verified=False,
                       latency_status='historical measurement; no new timing in completed source experiment')
    new['completed_quality_import']={'updated_utc':datetime.now(timezone.utc).isoformat(),
        'sources':source_names,'timing_rerun':False,'timing_fields_preserved':True,
        'note':'Quality fields were replaced from completed experiments; historical timing and identity checks do not verify the new quality/timing pairing.'}
    stage_json(rel,new)
    report={'updated_utc':datetime.now(timezone.utc).isoformat(),'timing_rerun':False,
        'backup_directory':str(backup),'source_sha256':{source_names[k]:sha(p) for k,p in sources.items()},
        'quality':{f'K{k}:{name}':v for (k,name),v in quality.items()},'changed_files':changes,
        'timing_note':'All timing fields retained as historical, not claimed as new measurements. New WSR/timing pairing remains unverified.'}
    # Validate staged files before replacing any original.
    for rel,path in pending.items():
        if path.suffix=='.csv':assert len(pd.read_csv(path))>0
        else:json.loads(path.read_text(encoding='utf-8'))
    for rel,path in pending.items():
        original=ROOT/rel;saved=backup/'before'/rel;saved.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,saved)
        temp=original.with_name(original.name+'.importing');shutil.copy2(path,temp);temp.replace(original)
        assert sha(original)==sha(path)
    (backup/'import_manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    (ROOT/'compare/results/baseline_v3/completed_quality_import_20261107.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'changed_files':len(changes),'G-R-WMMSE_K30':gr,'G-R-WMMSE_K10':quality[10,LABELS['G-R-WMMSE (100 iters)']],
                      'timing_rerun':False,'backup':str(backup)},indent=2))

if __name__=='__main__':main()
