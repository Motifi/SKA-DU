"""Vector TCOM figures and release checks. Run from the repository root.

Timing is deliberately separate. Run python -m scripts.measure.measure_tcom_paper_final
once, then python scripts/plot/plot_tcom_paper_final.py. Use --pack after PNG review.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT/"src"), str(PROJECT)]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

from cf_mimo.evaluation.final_r3 import OUT as R3, TRANSFER
from scripts.measure.tables_tcom_paper_final import (
    ROOT, S2, S3, LAYERS, read, read_json, main as build_table, timings,
)

S1 = S2.parent/"step1_sparse_graph"
SIZE = {
    "compare_wsr":(3.50,2.65), "pareto_wsr_latency_K30":(3.50,2.65),
    "per_user_rate_cdf_dual":(7.10,2.45), "convergence_K30":(3.50,2.50),
    "load_generalization_dual":(7.10,2.50), "channel_generalization_percent":(7.10,2.35),
    "robustness_combined_3panel":(7.10,2.50), "gpu_batch_throughput":(3.50,2.45),
    "sparse_graph_scaling":(3.50,2.45),
}
NAMES = list(SIZE)
K = [10,20,30,40,50]
S = "SKA-DGU"
W, G, D, A, P = "WMMSE100","GR100","deepfp","gat","pmmse"
RED, STEEL, INK = "#D62728", "#467899", "#161616"
LABEL = {W:"WMMSE (100 iters)", G:"G-R-WMMSE (100 iters)", S:"SKA-DGU (L=10)",
         D:"DeepFP", A:"Bipartite-GAT", P:"Centralized P-MMSE", "WMMSE5":"WMMSE (5 iters)",
         "ft":"SKA-DGU (L=10, FT)", "deepfp_deep":"DeepFP-Deep (12L)",
         "deepfp_large":"DeepFP-Large", "L4":"SKA-DGU (L=4)", "L5":"SKA-DGU (L=5)",
         "arm1":"SKA-DGU (Direct-UW + MLP-V)", "arm2":"SKA-DGU (MMSE-UW + MLP-V)"}
# Color, dash pattern, marker, filled
STYLE = {W:("#111111","--","^",False), G:(STEEL,"-.","o",False),
         S:(RED,"-","o",True), D:("#008B8B","-","s",False), A:("#7560A6","-","D",False),
         P:("#8C564B",":","v",False), "WMMSE5":("#535353","--","^",False),
         "ft":("#8C1D40","-","*",True), "deepfp_deep":("#00565A","-","s",True),
         "deepfp_large":("#587184","-","p",False), "per":("#A44319","--","o",False),
         "arm2":("#B76E09","--","^",False), "arm1":("#6955A0","-.","D",False),
         "L4":("#C55E15","-","^",True), "L5":("#952B54","-","v",True)}
FONT = next(f for f in ("Times New Roman","STIXGeneral","DejaVu Serif")
            if f in {x.name for x in fontManager.ttflist})
plt.rcParams.update({
    "font.family":"serif", "font.serif":[FONT,"STIXGeneral","DejaVu Serif"],
    "pdf.fonttype":42, "ps.fonttype":42, "mathtext.fontset":"stix", "pdf.use14corefonts":False,
    "font.size":8, "text.color":INK, "axes.labelcolor":INK, "axes.labelsize":9,
    "xtick.labelsize":8, "ytick.labelsize":8, "axes.titlesize":9, "axes.titlepad":4,
    "axes.labelpad":1.6, "axes.edgecolor":"#252525", "axes.linewidth":.75,
    "xtick.direction":"out", "ytick.direction":"out", "xtick.major.size":2.5, "ytick.major.size":2.5,
    "xtick.major.width":.75, "ytick.major.width":.75, "xtick.major.pad":2, "ytick.major.pad":2,
    "axes.axisbelow":True, "axes.grid":True, "grid.linestyle":"--", "grid.alpha":.30,
    "grid.color":"#99A2AC", "grid.linewidth":.55, "legend.frameon":False, "legend.fontsize":7.5,
    "legend.handlelength":2.1, "legend.handletextpad":.45, "legend.columnspacing":1.25,
    "legend.borderpad":.05, "legend.labelspacing":.25, "lines.linewidth":1.4,
    "lines.markersize":4.6, "lines.markeredgewidth":.95, "path.simplify":False,
    "savefig.bbox":"tight", "savefig.pad_inches":.02, "svg.fonttype":"none",
})
PAD = .02
NOTE = 7.5
SOURCES = {}


def load(path):
    SOURCES[path.relative_to(PROJECT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return read(path)


def canvas(idx, n=1, *, left=.44, right=.07, bottom=.76, top=.06, gap=.17):
    width, height = SIZE[NAMES[idx]]
    # An invisible bounding rectangle fixes the media box under tight cropping.
    w, h = width-2*PAD+1e-7, height-2*PAD+1e-7
    fig = plt.figure(figsize=(w,h), dpi=150)
    fig.add_artist(Rectangle((0,0),1,1, transform=fig.transFigure, linewidth=0,
                             facecolor="white", edgecolor="none", zorder=-100))
    dx = (w-left-right-(n-1)*gap)/n
    axes = [fig.add_axes([(left+i*(dx+gap))/w,bottom/h,dx/w,(h-bottom-top)/h]) for i in range(n)]
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    return fig, axes


def style(key, **kw):
    c, ls, m, filled = STYLE[key]
    opts = dict(color=c, ls=ls, marker=m, markerfacecolor=c if filled else "white",
                markeredgecolor=c, ms=5.5 if m=="*" else 4.6, mew=.9,
                lw=1.55 if key in (S,"ft") else 1.3, zorder=6 if key==S else 7 if key=="ft" else 3)
    opts.update(kw)
    return opts


def line(ax, key, x, y, **kwargs):
    assert len(x)==len(y) and np.isfinite(y).all()
    return ax.plot(x,y,**style(key,**kwargs))[0]


def legend(fig, keys, n, *, y=.008, names=None, scatter=(), **kwargs):
    handles = [Line2D([],[],**style(k, **({"ls":"None"} if k in scatter else {}))) for k in keys]
    labels = [(names or {}).get(k) or LABEL[k] for k in keys]
    return fig.legend(handles, labels, ncol=n, loc="lower center",
                      bbox_to_anchor=(.5,y), borderaxespad=0, **kwargs)


def export(fig, idx, frame=None):
    name = NAMES[idx]
    if frame is not None:
        frame.to_csv(ROOT/f"data/{name}.csv", index=False)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    margins = np.array([-box.x0,-box.y0,box.x1-fig.get_figwidth(),box.y1-fig.get_figheight()])
    if max(margins)>.0001:
        print(name,"overflow L,B,R,T (pt)", (margins*72).round(2))
    for extension in ("pdf","png"):
        fig.savefig(ROOT/f"{extension}s/{name}.{extension}", dpi=300, bbox_inches="tight", pad_inches=PAD,
                    metadata={"Creator":"TCOM figure export","CreationDate":None} if extension=="pdf" else None)
    plt.close(fig)


def endpoints(ax, data):
    # Fit a monotone column of labels in display points rather than rescaling data.
    order = sorted(data, key=data.get)
    target = np.array([data[k] for k in order])
    lo, hi = ax.get_ylim()
    dy = 9.1*(hi-lo)/(ax.get_position().height*ax.figure.get_figheight()*72)
    y = target.copy()
    for i in range(1,len(y)):
        y[i] = max(y[i], y[i-1]+dy)
    y[-1] = min(y[-1],hi-dy*.6)
    for i in range(len(y)-2,-1,-1):
        y[i] = min(y[i], y[i+1]-dy)
    for k, val, pos in zip(order, target, y):
        color = STYLE[k][0]
        ax.plot([50.6,52.35],[val,pos], lw=.65, color=color, zorder=2)
        ax.text(52.7,pos,f"{val:.1f}", ha="left",va="center",color=color,fontsize=NOTE)


def loads():
    fig, (ax,) = canvas(0, bottom=.81, top=.05, left=.445, right=.05)
    f = load(S2/"fig3/summary.csv")
    p = load(S3/"3a/summary.csv")
    f = pd.concat([f,p[p.key.eq("pmmse_weighted")].assign(key=P)[list(f.columns.intersection(p.columns))]])
    assert f.n.eq(1000).all()
    y = f.pivot(index="K", columns="key",values="mean_wsr").loc[K]
    ax.set(xlim=(8,59), ylim=(32,244), xticks=K, yticks=[50,100,150,200],
           xlabel="Number of users, $K$",ylabel="Mean WSR (bps/Hz)")
    for k in (W,G,D,A,P,S):
        line(ax,k,K,y[k],ms=5.5 if k in (G,D) else 4.5, mew=1.05 if k==G else .9)
    endpoints(ax,y.loc[50].to_dict())
    zoom = ax.inset_axes([.355,.095,.535,.255],zorder=12)
    zoom.set(xlim=(28.8,51.2),ylim=(200,220.6),xticks=K[2:],yticks=[204,216])
    zoom.tick_params(labelsize=8, length=1.75,pad=1)
    for key in (G,S):
        line(zoom,key,K[2:],y.loc[30:,key],ms=5.4 if key==G else 4.5)
    for spine in zoom.spines.values():
        spine.set_color("#60676E")
    legend(fig,[W,G,P,S,D,A],2, columnspacing=2)
    export(fig,0,y.reset_index())


def pareto():
    fig, (ax,) = canvas(1, bottom=.94, top=.055, left=.435, right=.06)
    df = load(ROOT/"data/fig4.csv").set_index("key")
    tab = load(ROOT/"unified_table_II.csv").set_index("key")
    assert df.pid.nunique()==1
    for k in df.index.intersection(tab.index):
        assert df.loc[k,"cpu_mean_ms"]==tab.loc[k,"cpu_mean_ms"]
    ax.set_xscale("log")
    ax.set(xlim=(2.5,2500),ylim=(100,225),yticks=[100,125,150,175,200,225],
           xlabel="Single-thread CPU latency (ms)",ylabel="Mean WSR (bps/Hz)")
    ax.xaxis.set_major_locator(FixedLocator([3,10,30,100,300,1000,2000]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    for k, prefix in [(W,"WMMSE"),(G,"GR")]:
        vals = df.loc[[prefix+str(t) for t in (1,2,3,5,10,20,50,100)]]
        line(ax,k,vals.cpu_mean_ms,vals.mean_wsr)
    f = df.loc[[f"L{i}_K30" for i in LAYERS]]
    line(ax,S,f.cpu_mean_ms,f.mean_wsr,ms=4.55)
    for k in (D,"deepfp_deep","deepfp_large",A):
        v = df.loc[k]
        line(ax,k,[v.cpu_mean_ms],[v.mean_wsr],ls="None",ms=4.5 if k in (D,A) else 5.25,zorder=7)
    for d, r, offset in zip(LAYERS,f.itertuples(),[(12,-5),(-2,10),(-21,4),(-14,13),(-2,18),(10,14),(22,7)]):
        ax.annotate(f"L={d}",(r.cpu_mean_ms,r.mean_wsr),xytext=offset,textcoords="offset points",
                    ha="center",va="center",fontsize=NOTE,color="#AB2021",zorder=9,
                    arrowprops=dict(arrowstyle="-",lw=.55,color="#A73A35",shrinkA=.2,shrinkB=2.8))
    legend(fig,[W,G,S,D,"deepfp_deep","deepfp_large",A],2, scatter=(D,"deepfp_deep","deepfp_large",A),
           names={W:"WMMSE (AP-seq., 1–100 iters)",G:"G-R-WMMSE (AP-par., 1–100 iters)",S:"SKA-DGU"},
           columnspacing=.8, handlelength=1.95)
    export(fig,1)


def cdf():
    fig, axes = canvas(2,2,left=.385,right=.07,gap=.18,bottom=.535,top=.215)
    rows = []
    for j, (ax,k,title) in enumerate(zip(axes,(10,30),("Light Load","Default Load"))):
        frame=load(S2/f"fig5/rates_K{k}.csv")
        ax.set(xlim=(0,22 if k==10 else 20), ylim=(0,1.015), xticks=range(0,21,4),
               yticks=np.arange(0,1.01,.2),xlabel=r"User spectral efficiency $R_k$ (bps/Hz)",
               title=f"({'ab'[j]}) {title} ($K = {k}$)")
        if not j:
            ax.set_ylabel("Empirical CDF")
        p10 = {}
        for idx,key in enumerate((W,G,D,A,S)):
            x=np.sort(frame.loc[frame.key==key,"rate"].to_numpy())
            assert len(x)==1000*k and x[0]>=0 and x[-1]<ax.get_xlim()[1]
            y=np.arange(1,len(x)+1)/len(x)
            line(ax,key,np.r_[0,x,ax.get_xlim()[1]],np.r_[0,y,1],drawstyle="steps-post",marker=None)
            q=np.arange(.075+.026*idx,1,.155)
            if j:
                q=q[q>.17]
            ids=np.minimum((q*len(x)).astype(int),len(x)-1)
            line(ax,key,x[ids],y[ids],ls="None",ms=4.5,zorder=9)
            p10[key]=np.quantile(x,.1)
            rows.append(dict(K=k,key=key,n=len(x),p10=p10[key]))
        if j:
            assert round(p10[S],3)==.910 and round(p10[W],3)==.015
            ax.text(.043,.937,"10th percentile (bps/Hz)",transform=ax.transAxes,va="top",fontsize=NOTE)
            for i,key in enumerate((S,W)):
                name = "SKA-DGU" if key==S else "WMMSE"
                ax.text(.043,.844-i*.092,name,transform=ax.transAxes,va="top",
                        fontsize=NOTE,color=STYLE[key][0])
                ax.text(.299,.844-i*.092,f"{p10[key]:.3f}",transform=ax.transAxes,va="top",ha="right",
                        fontsize=NOTE,color=STYLE[key][0])
            ax.hlines(.1,0,2.25,ls=":",lw=.75,color="#666")
            for key in (S,W):
                line(ax,key,[p10[key]],[.1],ls="None",clip_on=False,zorder=10)
    legend(fig,[W,G,S,D,A],5,y=.012,columnspacing=1.4)
    export(fig,2,pd.DataFrame(rows))


def convergence():
    fig, (ax,) = canvas(3,bottom=.765,top=.065, left=.44, right=.14)
    f=load(S2/"fig6/validation.csv")
    keys=["L4_K30",D,"arm2","arm1"]
    f=f[f.key.isin(keys)]
    assert f.val_equal.all()
    for i,k in enumerate(keys):
        g=f[f.key==k].sort_values("step")
        assert g.step.tolist()==[1,*range(200,6001,200)]
        line(ax,S if k==keys[0] else k,g.step,g.val_wsr,markevery=list(range(1+i%3,30,4)),ms=4.55)
    ax.set(xlim=(0,6000),ylim=(57,194),xticks=range(0,6001,1000),yticks=range(60,191,20),
           xlabel="Training step",ylabel="Validation WSR (bps/Hz)")
    legend(fig,[S,D],2,y=.112,names={S:"SKA-DGU (L=4)"},columnspacing=2)
    legend(fig,["arm2","arm1"],1,y=.005)
    export(fig,3,f[["key","step","val_wsr"]])

def generalization():
    fig, axes = canvas(4,2,left=.445,right=.06,gap=.16,bottom=.555,top=.22)
    own = load(S2/"fig3/summary.csv")
    zero = load(S2/"fig7/summary.csv")
    r3 = load(R3/"fig7/summary.csv")
    frames = []
    for ax, train, title in zip(axes,(50,30),("(a) Trained at Peak Load","(b) Trained at Default Load")):
        ax.set(ylim=(95,235), xlim=(8,52), xticks=K, yticks=range(100,231,20),
               title=title+rf" ($K_{{\mathrm{{train}}}}={train}$)",
               xlabel=r"Test load, $K_{\mathrm{test}}$")
        if train==30:
            ax.axvline(30,ls="--",lw=1.05,color="#A8A8A8",zorder=1)
        for key in (W,"per",D,A,S):
            if key in (W,"per"):
                f=own[own.key==(W if key==W else S)]
            elif train==50 and key in (D,A):
                f=r3[r3.algorithm==TRANSFER[key]]
            else:
                f=zero[(zero.key==key)&(zero.train_K==train)]
            f=f.sort_values("K")
            assert f.K.tolist()==K and f.n.eq(1000).all()
            frame = f[["K","mean_wsr"]].assign(source_K=train, series=key)
            frames.append(frame)
            if key in (D,A,S):
                ref=own.loc[(own.K==train)&(own.key==key),"mean_wsr"].item()
                assert abs(f.loc[f.K==train,"mean_wsr"].item()-ref)<.005
            line(ax,key,f.K,f.mean_wsr,ms=5.5 if key in ("per",D) else 4.5)
    axes[0].set_ylabel("Mean WSR (bps/Hz)")
    names = {"per":r"SKA-DGU (L=10, $K_{\mathrm{train}}=K_{\mathrm{test}}$)",S:"SKA-DGU (L=10, fixed)"}
    legend(fig,[W,"per",S,D,A],5,names=names,y=.01,columnspacing=1.1)
    export(fig,4,pd.concat(frames))


COL = {S:"mean_wsr", A:"Bipartite-GAT", D:"DeepFP", G:LABEL[G],"WMMSE5":LABEL["WMMSE5"]}


def channels():
    fig, axes = canvas(5,3,left=.41,right=.06,top=.22,bottom=.55,gap=.16)
    f=load(S2/"fig8/comparison.csv")
    rows = []
    for ax,(name,title,xlabel) in zip(axes,(
            ("rayleigh","(a) Rayleigh Scaling",r"Rayleigh scale, $\eta_{\mathrm{Ray}}$"),
            ("rician","(b) Rician K-Factor",r"Rician factor, $\kappa$"),
            ("los","(c) LoS Strength",r"LoS strength, $\gamma_{\mathrm{LoS}}$"))):
        g=f[f.panel==name].sort_values("x")
        x=g.x.to_numpy()
        assert np.array_equal(x,np.arange(0,4.1,.5) if name=="los" else np.arange(.5,9.6,.5))
        assert g.n.eq(1000).all() and np.allclose(g.gr100,g[COL[G]])
        ax.set(ylim=(70,103),yticks=np.arange(70,101,5),title=title,xlabel=xlabel)
        if name=="los":
            ax.set(xlim=(-.14,4.14),xticks=[0,1,2,3,4])
        else:
            ax.set(xlim=(.18,9.82),xticks=[.5,2,4,6,8,9.5])
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.axhline(100,ls="--",lw=.85,c="#858585",zorder=1)
        for k in (G,D,A,S):
            y=100*g[COL[k]].to_numpy()/g.gr100.to_numpy()
            assert y.min()>=70 and y.max()<=103
            if k==S:
                assert np.allclose(y,g.pct)
            every = 2 if name=="los" else 3
            start = 1 if k in (A,G) else 0
            line(ax,k,x,y,markevery=(start,every),ms=4.5)
            rows.extend(dict(panel=name,x=u,key=k,relative_pct=v) for u,v in zip(x,y))
    axes[0].set_ylabel("Relative WSR (%)")
    legend(fig,[S,D,A,G],4,y=.012,names={G:"G-R-WMMSE baseline"},columnspacing=2)
    export(fig,5,pd.DataFrame(rows))


def robustness():
    fig, axes = canvas(6,3,left=.43,right=.07,top=.22,bottom=.68,gap=.165)
    f=load(S2/"fig9/comparison.csv")
    rows = []
    keys=(G,"WMMSE5",D,A,S)
    for ax,(name,title,xlabel) in zip(axes,(
            ("random","(a) Random Non-Serving Link Drop",r"Link drop, $\rho_{\mathrm{rand}}$ (%)"),
            ("targeted","(b) Weakest CSI Coefficient Drop",r"Coefficient drop, $\rho_{\mathrm{targ}}$ (%)"))):
        g=f[f.panel==name].sort_values("x")
        x=100*g.x.to_numpy()
        assert np.allclose(x,np.arange(0,101,10)) and g.n.eq(1000).all()
        ax.set(xlim=(-4,104),xticks=np.arange(0,101,20),title=title,xlabel=xlabel)
        for k in keys:
            y=g[COL[k]].to_numpy()
            line(ax,k,x,y,markevery=(1 if k in (G,A) else 0,2),ms=4.55)
            rows.extend(dict(panel=name,x=u,key=k,mean_wsr=v) for u,v in zip(x,y))
    ax=axes[2]
    dbs = [-25,-20,-15,-10,-5]
    ax.set(xlim=(-26,-4),xticks=dbs,title="(c) Continuous MMSE CSI Error",
           xlabel="Per-Link MMSE NMSE (dB)")
    df=pd.concat([load(S3/f"3b/{group}.csv") for group in ["zero","ft"]])
    for k in (*keys,P,"ft"):
        tag={S:"ska30",G:"gr100","WMMSE5":"wmmse5"}.get(k,k)
        g=df[df.key==tag].set_index("scenario").loc[[f"nmse{db}" for db in dbs]]
        assert g.n.eq(1000).all()
        y=g.mean_wsr.to_numpy()
        line(ax,k,dbs,y,ms=5.5 if k=="ft" else 4.5)
        rows.extend(dict(panel="nmse",x=u,key=k,mean_wsr=v) for u,v in zip(dbs,y))
    for ax in axes:
        ax.set(ylim=(-9,217),yticks=[0,40,80,120,160,200])
    axes[0].set_ylabel("Mean WSR (bps/Hz)")
    legend(fig,[G,"WMMSE5",S,"ft",D,A,P],4,y=.012,columnspacing=1.55)
    export(fig,6,pd.DataFrame(rows))


def throughput():
    fig,(ax,) = canvas(7,bottom=.93,top=.065,left=.48,right=.105)
    f=load(S3/"tables/3d_throughput.csv")
    f=f[~f.compiled]
    assert len(f)==32 and f.n.eq(20).all() and np.allclose(f.ms_rb,f.mean_ms/f.batch)
    t=f.pivot(index="batch",columns="key",values="ms_rb")
    keys = [S,"L5","L4",P,D,"deepfp_large",A,G]
    ax.set_yscale("log")
    ax.set(xlim=(-.15,3.15),ylim=(.032,1450),xticks=np.arange(4),
           xlabel="Batch size, $B$",ylabel="Per-RB GPU latency (ms/RB)")
    ax.set_xticklabels([1,16,32,64])
    ax.yaxis.set_major_locator(FixedLocator([.1,1,10,100,1000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.axhline(.5,color="#888888",ls="--",lw=.85,zorder=1)
    ax.annotate("0.5 ms (5G NR slot)",(.84,.5),xytext=(1.27,.242),ha="center",va="center",
                fontsize=NOTE,color="#444",arrowprops=dict(arrowstyle="-",color="#777",lw=.65,
                                                         shrinkA=.75,shrinkB=0))
    markers = {"L4":[1,3], "L5":[0,2], D:[0,3], "deepfp_large":[1,3], A:[0,1,2]}
    for k in keys:
        line(ax,k,np.arange(4),t[{S:"ska30",G:"gr100"}.get(k,k)],ms=4.55,markevery=markers.get(k))
    legend(fig,keys,2,y=.007,columnspacing=1.8)
    export(fig,7,t.reset_index())


def scaling():
    fig,axes = canvas(8,2,left=.805,right=.10,top=.235,bottom=.365,gap=.215)
    l4=load(S1/"table_1a.csv").set_index("name")
    l10=load(S1/"table_1c.csv").set_index("name")
    big=load(S3/"tables/3c_network.csv").set_index("key")
    log=load(S3/"tables/3c_sparsity.csv").set_index("key")
    rows = []
    for m,depth,train,df,small,large in (
            (50,4,30,l4,"L4_C8","L4_C50"),(50,10,30,l10,"L10_C8","L10_C50"),
            (100,4,60,big,"l4_sparse","l4_dense"),(100,10,50,big,"ska50","ska50_dense")):
        a,b=df.loc[small],df.loc[large]
        cpu="cpu_ms" if m==50 else "cpu_mean_ms"
        speedup=b[cpu]/a[cpu]
        assert b.density_pct==100
        if m==100:
            assert abs(log.loc[small,"cpu_factor"]-speedup)<1e-8
        rows.append(dict(M=m,depth=depth,source_K=train,drop=100-a.density_pct,speedup=speedup,
                         sparse_ms=a[cpu],dense_ms=b[cpu],retention=100*a.mean_wsr/b.mean_wsr))
    df=pd.DataFrame(rows)
    assert np.allclose(df.speedup.round(2),[1.74,1.82,2.97,3.18])
    y=np.array([3.4,2.4,1.,0.])
    for i,(ax,col,title,limit,ticks,xlabel) in enumerate(zip(axes,["drop","speedup"],
        ["Edge reduction","CPU speedup"],[100,4],[[0,50,100],[0,1,2,3,4]],["Reduction (%)","Speedup (×)"])):
        ax.set(xlim=(0,limit),xticks=ticks,ylim=(-.55,3.95),yticks=y,title=title,xlabel=xlabel)
        ax.tick_params(axis="y",length=0,pad=3)
        ax.grid(False,axis="y")
        ax.axhline(1.7,lw=.6,c="#A7A7A7")
        if not i:
            ax.set_yticklabels([f"M={m}, L={d}" for m,d in zip(df.M,df.depth)])
        ax.barh(y,df[col],height=.65,color=([STEEL]*2+["#2E607E"]*2) if not i else ["#E6550D"]*2+[RED]*2,
                zorder=3)
        for pos,v in zip(y,df[col]):
            txt=f"{v:.1f}%" if not i else f"{v:.2f}×"
            ax.text(v-.045*limit,pos,txt,color="white",fontsize=NOTE,va="center",ha="right",zorder=4)
    export(fig,8,df)


def check_artwork():
    report = []
    for i,(name,(width,height)) in enumerate(SIZE.items()):
        pdf = PdfReader(ROOT/f"pdfs/{name}.pdf")
        assert len(pdf.pages)==1
        p = pdf.pages[0]
        box = p.mediabox
        assert np.allclose([float(box.width),float(box.height)],np.multiply([width,height],72),
                           rtol=0,atol=.001), (name,box)
        resources = p["/Resources"]
        fonts = []
        for font in resources["/Font"].get_object().values():
            f = font.get_object()
            assert f["/Subtype"]=="/Type0", (name,f)
            cid = f["/DescendantFonts"][0].get_object()
            assert cid["/Subtype"]=="/CIDFontType2" and "/FontFile2" in cid["/FontDescriptor"]
            fonts.append(str(f["/BaseFont"]))
        assert len(fonts)>0
        objects = resources["/XObject"].get_object()
        assert all(o.get_object()["/Subtype"]=="/Form" for o in objects.values())
        text = p.extract_text()
        assert (S in text or i==8) and S.replace("DGU","DU") not in text
        with Image.open(ROOT/f"pngs/{name}.png") as im:
            assert im.size==(round(300*width),round(300*height)), (name, im.size)
            assert np.allclose(im.info["dpi"],[300,300],atol=.01)
            im.verify()
            report.append(dict(figure=name,inches=[width,height],pixels=im.size,
                               embedded_cid_type2=fonts,raster_images=0))
    return report


def manifest():
    meta = read_json(ROOT/"timing/protocol.json")
    pid = meta["pid"]
    loads = read(ROOT/"data/compare_wsr.csv").set_index("K")
    gap = (loads[S]-loads[G]).loc[30:].values
    assert (gap>0).all()
    depth = read(ROOT/"data/fig4.csv")
    assert len(depth)==27 and depth.pid.eq(pid).all()
    speed = read(ROOT/"data/sparse_graph_scaling.csv")
    through = read(ROOT/"data/gpu_batch_throughput.csv")
    rb = through.loc[through.batch==64,"ska30"].item()
    rows = [
        ("3","2/fig3 + 3/3a",f"6 条曲线。K=30/40/50 的放大区间内，SKA-DGU 高出 G-R-WMMSE "
            + "/".join(f"{v:.2f}" for v in gap)+" bps/Hz"),
        ("4","统一表 + 2/fig4",f"27 个点的 CPU 均值均来自 PID {pid}，含两组各 8 个迭代预算"),
        ("5","2/fig5/rates_K10、K30","每方法 1 万和 3 万个未加权速率。K=30 的 P10 为 0.910 与 0.015"),
        ("6","2/fig6/validation","4 条实测轨迹，每条 31 点。首点为第 1 步，未插补第 0 步"),
        ("7","2/fig3、fig7 + R3/fig7","两种训练负载，K=50 的 DeepFP 和 GAT 复用 R3"),
        ("8","2/fig8/comparison","19 + 19 + 9 个坐标，逐点除以 G-R-WMMSE-100"),
        ("9","2/fig9/comparison + 3/3b","两组各 11 个丢弃率，5 档标称 NMSE。FT 与 P-MMSE 只出现在 (c)"),
        ("A","3/3d_throughput","8 种方法 × 4 个批量，L=10 在 B=64 为 "+f"{rb:.3f} ms/RB"),
        ("B","1/1A、1C + 3/3C","C=8 对稠密图，CPU 加速为 "+"、".join(f"{v:.2f}×" for v in speed.speedup)),
    ]
    lines = ["## 图件清单", "",
             "来源中的 1、2、3 对应 Step 1–3。PDF 位于 pdfs/，同名 300 DPI 预览位于 pngs/。", "",
             "| 图 | PDF | 尺寸 (in) | 数据源 | 核验摘要 |", "|---|---|---|---|---|"]
    for (name,(w,h)),(fig,src,check) in zip(SIZE.items(),rows,strict=True):
        lines.append(f"| {fig} | {name}.pdf | {w:.2f} × {h:.2f} | {src} | {check} |")
    lines += ["",f"9 张 PDF 均为矢量，嵌入 {FONT} 和所需的 STIX 字形，未发现 Type 3 字体或栅格图像。"
              "9 张 PNG 已逐张复核排版。",
              "", "Fig. 9(c) 使用每链路标称 NMSE，原 1,000 个样本的逐实现比值均值偏高 6.82%–11.92%。"
              "补充图 A 的 0.5 ms 为参考线，折合每 RB 的耗时不代表批次总延迟。"
              "补充图 B 中 M=100、L=10 使用 K=50 权重零样本迁移，L=4 为匹配重训。"]
    return "\n".join(lines)+"\n"


def audit():
    spec,_ = timings()
    for rel in ("table_II.csv","fig4/pareto.csv"):
        load(S2/rel)
    for rel in ("tables/3d_depth.csv","timing/finished.json","3b/nmse_audit.csv"):
        p=S3/rel
        SOURCES[p.relative_to(PROJECT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    meta=dict(artwork=check_artwork(), sources=SOURCES, pid=spec["pid"], logical_cpu=6,
              max_wsr_difference=spec["max_wsr_diff"],
              table_cost_notes="Step 2 arithmetic convention. P-MMSE uses padded 32 x 32 solves.",
              reproduction=["python -m scripts.measure.measure_tcom_paper_final (once, on a fresh output)",
                            "python scripts/plot/plot_tcom_paper_final.py",
                            "python scripts/plot/plot_tcom_paper_final.py --pack (after PNG review)"])
    (ROOT/"audit.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")


def pack():
    current=read_json(ROOT/"audit.json")
    for rel,expected in current["sources"].items():
        assert hashlib.sha256((PROJECT/rel).read_bytes()).hexdigest()==expected, rel
    assert json.loads(json.dumps(check_artwork()))==current["artwork"]
    timings()
    (ROOT/"figures_manifest.md").write_text(manifest(),encoding="utf-8")
    for file in ["plot/plot_tcom_paper_final.py","measure/tables_tcom_paper_final.py",
                 "measure/measure_tcom_paper_final.py"]:
        dst=ROOT/"scripts"/file
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((PROJECT/"scripts"/file).read_bytes())
    hashes = {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(ROOT.rglob("*")) if path.is_file() and path.name!="SHA256SUMS"}
    (ROOT/"SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k,v in hashes.items()),encoding="utf-8")
    zipped=ROOT.with_suffix(".zip")
    with ZipFile(zipped,"w",compression=ZIP_DEFLATED,compresslevel=8) as z:
        for k in [*hashes,"SHA256SUMS"]:
            z.write(ROOT/k,arcname=k)
    with ZipFile(zipped) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(hashes)|{"SHA256SUMS"}
        for k,v in hashes.items():
            assert hashlib.sha256(z.read(k)).hexdigest()==v
        assert sum(k.endswith(".pdf") for k in hashes)==sum(k.endswith(".png") for k in hashes)==9
    print(zipped, len(hashes)+1, "files", zipped.stat().st_size, "bytes")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pack",action="store_true",help="Seal a visually reviewed release")
    if p.parse_args().pack:
        pack()
        return
    for folder in ("pdfs","pngs","data"):
        (ROOT/folder).mkdir(exist_ok=True,parents=True)
    build_table()
    for draw in (loads,pareto,cdf,convergence,generalization,channels,robustness,throughput,scaling):
        draw()
    audit()
    print("Validated nine figure pairs")


if __name__=="__main__":
    main()

