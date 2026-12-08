"""Compare unweighted user-rate ECDFs at K=10 and K=30; audit power diagnostics."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ORDER=['WMMSE (100 iters)','G-R-WMMSE (100 iters)','DeepFP-CF','SKA-DU']
STYLES={ORDER[0]:('#2B2B2B','--'),ORDER[1]:('#0072B2','-.'),
        ORDER[2]:('#009E73',(0,(5,1.8))),ORDER[3]:('#D55E00','-')}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_data(df,k):
    result={};alpha=None
    assert set(df.algorithm)==set(ORDER)
    for name in ORDER:
        d=df[df.algorithm.eq(name)].sort_values(['sample_id','user_idx'])
        assert len(d)==1000*k
        assert np.array_equal(d.sample_id,np.repeat(np.arange(1000),k))
        assert np.array_equal(d.user_idx,np.tile(np.arange(k),1000))
        assert np.array_equal(d.map_idx,d.sample_id//10) and np.array_equal(d.fade_idx,d.sample_id%10)
        r=d.rate_bps_hz.to_numpy().reshape(1000,k);a=d.alpha.to_numpy().reshape(1000,k)
        assert np.isfinite(r).all() and (r>=0).all() and np.isfinite(a).all() and (a>0).all()
        if alpha is None:alpha=a
        else:assert np.array_equal(alpha,a)
        result[name]=r
    return result,alpha


def draw(ax,rates):
    for name in ORDER:
        x,c=np.unique(rates[name],return_counts=True);y=np.cumsum(c)/rates[name].size
        assert y[-1]==1
        # Explicit endpoint at zero; every sample, including exact zeros, is retained.
        x=np.r_[0,x];y=np.r_[0,y]
        color,style=STYLES[name]
        ax.step(x,y,where='post',color=color,ls=style,label=name,
                lw=1.8 if name=='SKA-DU' else 1.4,zorder=5 if name=='SKA-DU' else 3)
    ax.grid(True,ls='--',lw=.45,alpha=.35)
    ax.set(xlabel='Per-user spectral efficiency (bps/Hz)',ylabel='CDF')


def paired_analysis(rates,k):
    proposed=rates['SKA-DU'].reshape(100,10,k)
    rng=np.random.default_rng(42);indices=rng.integers(0,100,(2000,100));rows=[]
    for name in ORDER[:-1]:
        ref=rates[name].reshape(100,10,k)
        selected=np.argsort(ref.mean(1),axis=1,kind='stable')[:,:k//10]
        take=np.broadcast_to(selected[:,None,:],(100,10,k//10))
        r=np.take_along_axis(ref,take,axis=2);p=np.take_along_axis(proposed,take,axis=2)
        delta=p-r;ci=np.quantile(delta.mean((1,2))[indices].mean(1),[.025,.975])
        rows.append({'K':k,'reference':name,'selected_users_per_map':k//10,
                     'selection':'lowest reference mean rates across ten fades in each map',
                     'reference_mean':r.mean(),'ska_du_mean':p.mean(),'mean_delta':delta.mean(),
                     'paired_loss_fraction':(delta < -1e-6).mean(),
                     'paired_improvement_fraction':(delta > 1e-6).mean(),
                     'mean_delta_ci95_low':ci[0],'mean_delta_ci95_high':ci[1]})
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--k10',type=Path,required=True);p.add_argument('--k30',type=Path,required=True)
    p.add_argument('--k30-diagnostics',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    data={10:pd.read_csv(args.k10),30:pd.read_csv(args.k30)};rates={};summary=[];paired=[]
    for k,df in data.items():
        rates[k],alpha=check_data(df,k)
        for name,r in rates[k].items():
            summary.append({'K':k,'algorithm':name,'observations':r.size,
                 'mean_wsr':float((r*alpha).sum(1).mean()),'mean_user_rate':float(r.mean()),
                 'p1':float(np.quantile(r,.01)),'p5':float(np.quantile(r,.05)),
                 'p10':float(np.quantile(r,.1)),'median':float(np.median(r)),
                 'near_zero_rate_count':int((r<1e-6).sum()),
                 'fraction_below_0p1':float((r<.1).mean()),'fraction_below_1':float((r<1).mean())})
        paired.extend(paired_analysis(rates[k],k))
    diag=pd.read_csv(args.k30_diagnostics)
    joined=diag.merge(data[30],on=['sample_id','map_idx','fade_idx','user_idx','algorithm'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(joined)==12000
    discrepancy=float((joined.rate_bps_hz_new-joined.rate_bps_hz_old).abs().max())
    assert discrepancy<1e-3
    pd.DataFrame(summary).to_csv(out/'user_rate_summary_by_load.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_low_rate_users_by_load.csv',index=False)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
        'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'xtick.labelsize':9,'ytick.labelsize':9,
        'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    fig,ax=plt.subplots(figsize=(4.3,3.3))
    draw(ax,rates[10]);ax.set(xlim=(0,np.ceil(max(x.max() for x in rates[10].values()))),ylim=(0,1.02))
    ax.text(.04,.95,r'$K=10$',va='top',transform=ax.transAxes,fontsize=11)
    ax.legend(loc='lower right',framealpha=.95,edgecolor='black')
    fig.tight_layout(pad=.5)
    for suffix in ['pdf','png']:fig.savefig(out/f'per_user_rate_cdf_K10.{suffix}',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
    for ax,k in zip(axes,[10,30]):
        draw(ax,rates[k]);xmax=np.ceil(max(np.quantile(r,.2) for r in rates[k].values())*2)/2
        ax.set(xlim=(0,xmax),ylim=(0,.2),title=rf'$K={k}$')
        ax.yaxis.set_major_locator(MultipleLocator(.05))
    axes[1].set_ylabel('');axes[1].tick_params(labelleft=True)
    axes[0].legend(loc='upper left',framealpha=.95,edgecolor='black',fontsize=7.2)
    fig.tight_layout(pad=.5,w_pad=1.4)
    for suffix in ['pdf','png']:fig.savefig(out/f'per_user_rate_cdf_load_tail.{suffix}',bbox_inches='tight')
    plt.close(fig)
    outputs=sorted(x.name for x in out.iterdir())
    meta={'input_sha256':{'K10':digest(args.k10),'K30':digest(args.k30),'K30_diagnostics':digest(args.k30_diagnostics)},
          'script_sha256':digest(__file__),'CDF':'unsmoothed right-continuous empirical CDF; no users dropped',
          'y_axis_label':'CDF',
          'metric':'unweighted log2(1+SINR); original WSR priority weights retained during optimization',
          'population':{'K10':'100 maps x 10 fades x 10 users','K30':'100 maps x 10 fades x 30 users'},
          'K30_diagnostic_population':'first 10 maps x 10 fades x 30 users, chosen before computing power diagnostics',
          'K30_diagnostic_rate_max_difference_from_full_CDF':discrepancy,
          'tail_plot':'CDF range 0 to 0.2; separate x-axis ranges to resolve each load',
          'paired_CI':'2000 bootstrap resamples of whole maps; seed42; descriptive selection on same test set',
          'interpretation':'Marginal quantiles and mean low-user gains do not imply every user improves.',
          'output_sha256':{name:digest(out/name) for name in outputs}}
    (out/'plot_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(paired).to_string(index=False))


if __name__=='__main__':main()
