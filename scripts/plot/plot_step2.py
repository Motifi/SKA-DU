"""Step 2 figures from the audited data. No fitting or smoothing."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from cf_mimo.evaluation.step2 import KS, OUT, SKA, read
from cf_mimo.evaluation.final_r3 import OUT as R3, TRANSFER, LABEL

INK = "#193247"
TEAL = "#007A72"
RED = "#B34026"
BLUE = "#4169AC"
PURPLE = "#83498D"
GOLD = "#AB6C00"
SLATE = "#697880"
C = {SKA:TEAL,"WMMSE100":INK,"GR100":RED,"deepfp":BLUE,"gat":PURPLE,
     "WMMSE5":GOLD,"paper":SLATE}
N = {SKA:"SKA-DGU · L=10", "WMMSE100":"WMMSE-100","GR100":"G-R-WMMSE-100",
     "deepfp":"DeepFP","gat":"Bipartite-GAT","WMMSE5":"WMMSE-5","paper":"Original · L=10"}
MARK = {SKA:"o","WMMSE100":"s","GR100":"^","deepfp":"v","gat":"D","WMMSE5":"P","paper":"x"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#BFCAD0","legend.frameon":False,
                     "lines.markersize":5,"axes.titleweight":"bold","axes.titlepad":12})


def stroke(ax, key, x, y, label=None, cdf=False, ls=None):
    ax.plot(x,y,marker=None if cdf else MARK[key],color=C[key],label=label or N[key],
            linestyle=ls or ("--" if key=="paper" else "-"),markersize=4.5,
            zorder=6 if key==SKA else 3, lw=2.4 if key==SKA else 1.55)


def finish(fig,axes,n,columns=4):
    entries = {}
    for ax in np.atleast_1d(axes):
        ax.set_axisbelow(True)
        ax.grid(True,axis="y",color="#E1E8EB",lw=.75)
        hs,ls = ax.get_legend_handles_labels()
        entries.update(dict(zip(ls,hs)))
    fig.legend(entries.values(),entries.keys(),loc="lower center",ncol=columns,
               bbox_to_anchor=(.5,.003),fontsize=9.6,columnspacing=1.45,handlelength=2.4)
    nrow = (len(entries)+columns-1)//columns
    fig.tight_layout(rect=(0,.047+.058*nrow,1,1),pad=1.1)
    path = OUT/f"fig{n}/figure.png"
    if not path.exists():
        fig.savefig(path,dpi=195,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


def loadplot():
    df = read(OUT/"fig3/summary.csv")
    fig,ax = plt.subplots(figsize=(8.1,5.1))
    for key in (SKA,"WMMSE100","GR100","deepfp","gat"):
        f=df[df.key==key].sort_values("K")
        stroke(ax,key,f.K,f.mean_wsr)
    ref = read(OUT/"fig3/paper_deltas.csv")
    ref=ref[ref["mode"]=="per_K"]
    stroke(ax,"paper",ref.K,ref.paper_mean)
    ax.set(xticks=KS,xlabel="Users K",ylabel="Mean WSR (bps/Hz)",title="Performance after training at each load")
    finish(fig,ax,3,3)


def pareto():
    df = read(OUT/"fig4/pareto.csv")
    fig,ax = plt.subplots(figsize=(9.3,5.6))
    for start,key,label in (("L",SKA,"SKA-DGU"),("WMMSE","WMMSE100","WMMSE"),
                             ("GR","GR100","G-R-WMMSE")):
        f=df[df.key.str.startswith(start)].sort_values("mean_wsr")
        stroke(ax,key,f.cpu_mean_ms,f.mean_wsr,label)
        if start=="L":
            for r in f.itertuples():
                ax.annotate(f"L{int(r.depth)}",(r.cpu_mean_ms,r.mean_wsr),xytext=(-7,7),
                            textcoords="offset points",color=TEAL,ha="right",fontsize=8.5)
    for k,color,symbol,label in (("deepfp",BLUE,"v","DeepFP"),("gat",PURPLE,"D","Bipartite-GAT"),
                                  ("deepfp_large",GOLD,"*","DeepFP-Large")):
        p=df[df.key==k].iloc[0]
        ax.scatter(p.cpu_mean_ms,p.mean_wsr,s=90,edgecolors="white",color=color,marker=symbol,
                   zorder=8,label=label)
    ax.set(xscale="log",xlabel="Single-thread CPU latency (ms, log scale)",
           ylabel="Mean WSR (bps/Hz)",title="Accuracy and latency at K = 30")
    ax.set_xticks([5,10,20,50,100,200,500,1000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.margins(y=.1,x=.07)
    finish(fig,ax,4,3)


def cdf():
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.9),sharey=True)
    for ax,k in zip(axes,(10,30)):
        df=read(OUT/f"fig5/cdf_K{k}.csv")
        for key in (SKA,"WMMSE100","GR100","deepfp","gat"):
            g=df[df.key==key]
            stroke(ax,key,g.rate,g.cdf,cdf=True)
        ax.set(title=f"K = {k}",xlabel="Unweighted user rate (bps/Hz)",ylim=(0,1.01),xlim=(0,df.rate.max()))
    axes[0].set_ylabel("Empirical CDF")
    finish(fig,axes,5,5)


def history():
    df=read(OUT/"fig6/validation.csv")
    fig,ax=plt.subplots(figsize=(8.9,5.25))
    for k,color,label,marker in (("L4_K30",TEAL,"SKA-DGU · L=4","o"),("deepfp",BLUE,"DeepFP","v"),
                                ("arm2",GOLD,"MMSE-UW + MLP-V","s"),("arm1",PURPLE,"Direct-UW + MLP-V","D")):
        f=df[df.key==k]
        ax.plot(f.step,f.val_wsr,marker=marker,markersize=3.4,color=color,label=label,lw=1.8)
    ax.set(xlabel="Optimizer step",ylabel="Validation WSR (bps/Hz)",title="Measured validation points at K = 30")
    ax.margins(x=.015)
    finish(fig,ax,6,2)


def transfer():
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    df=read(OUT/"fig7/summary.csv")
    old=read(R3/"fig7/summary.csv")
    per=read(OUT/"fig3/summary.csv")
    for ax,src in zip(axes,(50,30)):
        for key in (SKA,"deepfp","gat"):
            if src==50 and key!=SKA:
                f=old[old.algorithm==TRANSFER[key]]
            else:
                f=df[(df.train_K==src)&(df.key==key)]
            stroke(ax,key,f.K,f.mean_wsr, label="SKA-DGU · fixed" if key==SKA else N[key])
        g=per[per.key==SKA]
        stroke(ax,"paper",g.K,g.mean_wsr,"SKA-DGU · per K")
        ax.axvline(src,color="#BCC9D0",ls=":",zorder=0)
        ax.set(xticks=KS,xlabel="Test users K",title=f"Trained at K = {src}",xlim=(8,52))
    axes[0].set_ylabel("Mean WSR (bps/Hz)")
    finish(fig,axes,7,4)


def ood(n):
    df=read(OUT/f"fig{n}/comparison.csv")
    channels = n==8
    items = ([("rayleigh","Rayleigh scale · η"),("rician","Rician factor · κ"),("los","LoS strength · γ")]
             if channels else [("random","Random non-serving links"),("targeted","Weakest coefficients")])
    fig,axes=plt.subplots(1,len(items),figsize=(12.5 if channels else 10.4,4.9),sharey=True)
    for ax,(key,title) in zip(axes,items):
        f=df[df.panel==key].sort_values("x")
        x=f.x if channels else 100*f.x
        methods=[SKA,"paper","GR100","deepfp","gat"]+([] if channels else ["WMMSE5"])
        for m in methods:
            y=f["mean_wsr" if m==SKA else "full_mean" if m=="paper" else LABEL[m]]
            stroke(ax,m,x,100*y/f.gr100 if channels else y)
        ax.set_title(title)
        if not channels:
            ax.set_xlabel("Dropped fraction (%)")
    axes[0].set_ylabel("WSR relative to G-R-WMMSE-100 (%)" if channels else "Mean WSR (bps/Hz)")
    finish(fig,axes,n,5 if channels else 3)


if __name__=="__main__":
    loadplot()
    pareto()
    cdf()
    history()
    transfer()
    ood(8)
    ood(9)
