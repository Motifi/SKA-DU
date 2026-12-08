"""Plot unsmoothed per-user rate ECDFs and report paired lower-tail outcomes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ORDER = ['WMMSE (100 iters)', 'G-R-WMMSE (100 iters)', 'DeepFP-CF', 'SKA-DU']
STYLES = {
    'WMMSE (100 iters)':('#2B2B2B','--'),
    'G-R-WMMSE (100 iters)':('#0072B2','-.'),
    'DeepFP-CF':('#009E73',(0,(5,1.8))),
    'SKA-DU':('#D55E00','-'),
}


def empirical_cdf(values):
    x, counts = np.unique(values, return_counts=True)
    y = np.cumsum(counts) / len(values)
    assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0) and y[-1]==1
    return np.r_[0,x], np.r_[0,y]


def analyze(df):
    keys=['sample_id','user_idx']
    assert set(df.algorithm)==set(ORDER)
    assert not df.duplicated(keys+['algorithm']).any()
    matrices={}
    alpha=None
    for name in ORDER:
        g=df[df.algorithm.eq(name)].sort_values(keys)
        assert len(g)==30000
        assert np.array_equal(g.sample_id,np.repeat(np.arange(1000),30))
        assert np.array_equal(g.user_idx,np.tile(np.arange(30),1000))
        assert np.array_equal(g.map_idx,g.sample_id//10)
        assert np.array_equal(g.fade_idx,g.sample_id%10)
        r=g.rate_bps_hz.to_numpy(float).reshape(1000,30)
        assert np.isfinite(r).all() and (r>=0).all()
        a=g.alpha.to_numpy(float).reshape(1000,30)
        assert np.isfinite(a).all() and (a>0).all()
        if alpha is None: alpha=a
        else: assert np.array_equal(a,alpha)
        matrices[name]=r
    summary=[]
    for name,r in matrices.items():
        q=np.quantile(r,[.01,.05,.1,.5,.9,.95],method='linear')
        summary.append({'algorithm':name,'observations':r.size,'mean_user_rate':r.mean(),
            'p1':q[0],'p5':q[1],'p10':q[2],'median':q[3],'p90':q[4],'p95':q[5],
            'mean_wsr':(r*alpha).sum(1).mean(),
            'fraction_below_0p1':(r<.1).mean(),'fraction_below_1':(r<1).mean(),
            'fraction_below_1e_minus6':(r<1e-6).mean()})
    paired=[]
    rng=np.random.default_rng(42)
    bootstrap_indices=rng.integers(0,100,(2000,100))
    proposed=matrices['SKA-DU'].reshape(100,10,30)
    for reference in ORDER[:-1]:
        ref=matrices[reference].reshape(100,10,30)
        # Fix 3 physical users per map using reference rates averaged over
        # the same 10 fades, then retain those identities for both methods.
        selected=np.argsort(ref.mean(1),axis=1,kind='stable')[:,:3]
        ix=np.broadcast_to(selected[:,None,:],(100,10,3))
        rb=np.take_along_axis(ref,ix,axis=2)
        rp=np.take_along_axis(proposed,ix,axis=2)
        delta=rp-rb
        per_map_delta=delta.mean(axis=(1,2))
        ci=np.quantile(per_map_delta[bootstrap_indices].mean(1),[.025,.975])
        paired.append({'reference':reference,'selection':'3 lowest reference mean-rate users per map (mean over 10 fades)',
            'maps':100,'physical_users':300,'user_fade_observations':3000,
            'reference_mean':rb.mean(),'ska_du_mean':rp.mean(),'mean_delta':delta.mean(),
            'mean_gain_percent':100*(rp.mean()/rb.mean()-1),
            'paired_improvement_fraction':(delta>1e-6).mean(),
            'paired_loss_fraction':(delta< -1e-6).mean(),
            'mean_delta_ci95_low':ci[0],'mean_delta_ci95_high':ci[1],
            'ci_method':'2000 bootstrap resamples of whole maps; seed 42'})
    return matrices,pd.DataFrame(summary),pd.DataFrame(paired)


def draw(ax,matrices):
    for name in ORDER:
        x,y=empirical_cdf(matrices[name].ravel())
        color,ls=STYLES[name]
        ax.step(x,y,where='post',color=color,linestyle=ls,
                linewidth=1.8 if name=='SKA-DU' else 1.4,label=name,
                zorder=5 if name=='SKA-DU' else 3)
    ax.grid(True,linestyle='--',linewidth=.45,alpha=.35)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    df=pd.read_csv(args.data)
    matrices,summary,paired=analyze(df)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    names=['per_user_rate_cdf_K30.pdf','per_user_rate_cdf_K30.png',
           'per_user_rate_cdf_K30_tail.pdf','per_user_rate_cdf_K30_tail.png',
           'per_user_rate_summary_K30.csv','paired_low_rate_users_K30.csv','plot_metadata.json']
    for name in names:
        if (out/name).exists(): raise FileExistsError(out/name)
    summary.to_csv(out/names[4],index=False)
    paired.to_csv(out/names[5],index=False)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
        'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'xtick.labelsize':9,
        'ytick.labelsize':9,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
        'savefig.dpi':300})
    xmax=np.ceil(max(float(r.max()) for r in matrices.values()))
    fig,ax=plt.subplots(figsize=(4.3,3.3))
    draw(ax,matrices)
    ax.set(xlabel='Per-user spectral efficiency (bps/Hz)',ylabel='Empirical CDF',
           xlim=(0,xmax),ylim=(0,1.02))
    ax.legend(loc='lower right',framealpha=.95,edgecolor='black')
    fig.tight_layout(pad=.5)
    fig.savefig(out/names[0],bbox_inches='tight')
    fig.savefig(out/names[1],bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(4.3,3.3))
    draw(ax,matrices)
    tail_x=np.ceil(max(np.quantile(r,.2) for r in matrices.values())*2)/2
    ax.set(xlabel='Per-user spectral efficiency (bps/Hz)',ylabel='Empirical CDF',
           xlim=(0,tail_x),ylim=(0,.2))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.legend(loc='lower right',framealpha=.95,edgecolor='black')
    fig.tight_layout(pad=.5)
    fig.savefig(out/names[2],bbox_inches='tight')
    fig.savefig(out/names[3],bbox_inches='tight')
    plt.close(fig)
    meta={'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'cdf':'right-continuous empirical CDF, no smoothing or clipping',
          'quantiles':'numpy linear interpolation',
          'population':'100 maps x 10 fades x 30 users; 30000 observations per algorithm',
          'metric':'unweighted log2(1+SINR); algorithm optimization retains original priority weights',
          'note':'Tail plots and marginal quantiles do not imply every paired user improves.',
          'outputs_sha256':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names[:-1]}}
    (out/names[-1]).write_text(json.dumps(meta,indent=2)+'\n')
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__=='__main__': main()
