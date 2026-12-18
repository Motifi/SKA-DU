"""Replot the frozen Table II release with the original R3 artwork settings.

From the repository root run python scripts/plot/plot_tcom_paper_final_v2.py.
Review the eleven PNGs, then repeat with --pack. No training or timing code.
Requires Times New Roman and pypdf in addition to the plotting dependencies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, ScalarFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT/"src"), str(PROJECT)]
from cf_mimo.viz import tcom_r2 as paper
from scripts.plot.plot_r2_history import empirical_cdf, smooth_train_log

V1 = PROJECT/"results_tcom_v2/paper_figures_export"
OUT = V1.with_name("paper_figures_export_v2")
TABLES = ("unified_table_II.csv", "unified_table_II.md")
SOURCES = {
    "3": ("compare_wsr", 4.8, 3.55),
    "4": ("pareto_wsr_latency_K30", 5.4, 4.0),
    "5": ("per_user_rate_cdf_dual", 10.5, 3.4),
    "6": ("convergence_K30", 4.6, 3.3),
    "7": ("load_generalization_dual", 10.5, 3.4),
    "8": ("channel_generalization_percent", 9.2, 2.85),
    "9": ("robustness_combined_3panel", 11.5, 3.3),
    "A": ("gpu_batch_throughput", 5.4, 4.0),
    "B": ("sparse_graph_scaling", 5.4, 4.0),
}
CSV_FILES = {key: ("fig4" if key == "4" else spec[0]) + ".csv"
             for key, spec in SOURCES.items()}
FIGURES = {
    "3": SOURCES["3"],
    "4": ("pareto_wsr_latency_K30_v14_cpu20",4.8,3.55),
    "5": ("per_user_rate_cdf_K10",4.6,3.3),
    "6": ("convergence_v2_K30",4.6,3.3),
    "7": ("diff_user_compare",4.6,3.3),
    "8": SOURCES["8"],
    "9": ("robustness_combined_abs",4.8,5.5),
    "C": ("imperfect_csi_nmse",4.8,3.55),
    "D": ("load_generalization_K30",4.6,3.3),
    "A": SOURCES["A"], "B": SOURCES["B"],
}


def folder(number, fmt):
    return fmt+"s"+("" if number.isdigit() else "_new")



W, G, S, D, A = "WMMSE100", "GR100", "SKA-DGU", "deepfp", "gat"
CORE = (W, G, S, D, A)
KS = [10,20,30,40,50]
DEPTHS = [1,2,4,6,8,10]
WSR = "Weighted Sum Rate (bps/Hz)"
STYLE = {W:"wmmse", G:"gr", S:"ska", D:"deepfp", A:"gat", "WMMSE5":"wmmse",
         "per":"ska", "L4_K30":"ska", "L4":"ska", "L5":"ska", "ft":"ska",
         "arm1":"gr", "arm2":"gat", "deepfp_deep":"deepfp", "deepfp_large":"deepfp"}
LABEL = {W:"WMMSE (100 iters)", G:"G-R-WMMSE (100 iters)", S:"SKA-DGU (L=10)",
         D:"DeepFP", A:"Bipartite-GAT", "WMMSE5":"WMMSE (5 iters)",
         "ft":"SKA-DGU (L=10, FT)", "L4_K30":"SKA-DGU (L=4)",
         "arm1":"SKA-DGU (Direct-UW + MLP-V)", "arm2":"SKA-DGU (MMSE-UW + MLP-V)",
         "deepfp_deep":"DeepFP-Deep (12L)", "deepfp_large":"DeepFP-Large",
         "L4":"SKA-DGU (L=4)", "L5":"SKA-DGU (L=5)"}
EXTRA = {
    "arm1": ("#8FB8D8", "-.", "P", 4.6, 1., False),
    "arm2": ("#4E86B8", "-", "D", 4.6, 1., False),
    "deepfp_deep": ("#006B4F", "-", "s", 5.7, .75, True),
    "deepfp_large": ("#4A7C7E", ":", "p", 5.4, 1., False),
    "ft": ("#8C1D40", "-", "*", 7.8, .65, True),
    "L4": ("#BA861C", ":", "^", 4.8, 1., False),
    "L5": ("#B34A1B", "-.", "v", 4.9, 1., False),
}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load_sources():
    known = {file:sha for sha,file in (s.split("  ",1) for s in
             (V1/"SHA256SUMS").read_text(encoding="utf-8").splitlines())}
    paths = {**{k: "data/"+name for k,name in CSV_FILES.items()},
             "table":TABLES[0], "md":TABLES[1], "audit":"audit.json"}
    src = {rel:known[rel] for rel in paths.values()}
    for rel, sha in src.items():
        if digest(V1/rel)!=sha:
            raise ValueError(f"Archive changed: {rel}")
    data = {k:pd.read_csv(V1/rel,float_precision="round_trip")
            for k,rel in paths.items() if rel.endswith(".csv")}
    if not (data["table"].pid.eq(27028).all() and data["table"].logical_cpu.eq(6).all()
            and len(data["table"])==18 and data["table"].key.eq("pmmse").sum()==1):
        raise ValueError("Unexpected Table II")
    # The original Fig. 5 CSV only stores P10. Recover its actual observations
    # using the two SHA-256-pinned input CSVs of the first export.
    audit = json.loads((V1/"audit.json").read_text(encoding="utf-8"))
    sources = {str((V1/name).relative_to(PROJECT).as_posix()):sha for name,sha in src.items()}
    for k in (10,):
        rel = f"results_tcom_v2/step2_main_and_ablation/fig5/rates_K{k}.csv"
        sources[rel] = audit["sources"][rel]
        if digest(PROJECT/rel)!=sources[rel]:
            raise ValueError(f"Changed rate archive K={k}")
        data[f"rates{k}"] = pd.read_csv(PROJECT/rel, usecols=["key","rate"],float_precision="round_trip")
    return plot_inputs(data), sources


def plot_inputs(data):
    """Restrict the plotted series without touching the archived table."""
    return {
        **data,
        "3": data["3"][["K", *CORE]],
        "9": data["9"].loc[data["9"].key.isin([G, "WMMSE5", S, D, A, "ft"])].copy(),
        "A": data["A"][["batch", "L4", "L5", "ska30", D, "deepfp_large", A, "gr100"]],
    }


def fmt(key):
    opts = paper.style(STYLE[key])
    if key in EXTRA:
        c,ls,m,ms,mew,fill = EXTRA[key]
        opts.update(color=c,ls=ls,marker=m,ms=ms,mew=mew,
                    mfc=c if fill else "white",mec="white" if fill else c,
                    lw=1.8 if key=="ft" else 1.35, zorder=12 if fill else 4)
    return opts


def draw(ax, key, x, y, label=None, *, marks=None, **opts):
    if not len(x) or len(x)!=len(y) or not np.isfinite(y).all():
        raise ValueError(key)
    style = fmt(key) | opts
    line, = ax.plot(x,y,label=label or LABEL[key],**style)
    # Keep the full path. Paint the selected symbols above all lines so
    # near-coincident traces do not cut through white marker faces.
    if marks is not None:
        line.set_markevery([])
        ax.plot(x,y,**(style | dict(markevery=marks,ls="none",zorder=13,label="_nolegend_")))
    return line


def bottom(fig, handles, cols=2, y=.02, **kw):
    params = dict(ncol=cols,columnspacing=1.05,labelspacing=.27,borderpad=.38,
                  borderaxespad=0,loc="lower center",bbox_to_anchor=(.5,y))
    return paper.legend(fig, handles=handles, **(params|kw))


def figure(key, n=1, sharey=False, **margins):
    _, w, h = FIGURES[key]
    fig,axs = plt.subplots(1,n,figsize=(w,h),sharey=sharey)
    fig.subplots_adjust(**margins)
    for ax in fig.axes:
        paper.axes(ax)
    return fig,axs


def fig3(data):
    f = data["3"].sort_values("K")
    assert f.K.tolist()==KS and (f[S].iloc[-3:]>f[G].iloc[-3:]).all()
    fig,ax = figure("3",left=.139,right=.985,bottom=.304,top=.967)
    ax.set(xlim=(8,57.5),ylim=(105,238),xticks=KS,xlabel=r"Number of Users ($K$)",ylabel=WSR)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    marks = {G:[1,3], S:[0,2,4], D:[0,1,3], A:[1,2,4]}
    handles = [draw(ax,key,f.K,f[key],marks=marks.get(key)) for key in CORE]
    rank = sorted(CORE,key=lambda k:f[k].iloc[-1],reverse=True)
    assert [round(f[k].iloc[-1],2) for k in rank]==[228.13,217.76,215.98,196.31,193.88]
    for key,level in zip(rank,(232,221,210,198,187)):
        y = f[key].iloc[-1]
        c = fmt(key)["color"]
        ax.annotate(f"{y:.2f}", xy=(50,y),xytext=(52.25,level),color=c,
                    ha="left",va="center",fontsize=8.5,zorder=14,
                    bbox=dict(boxstyle="square,pad=.025",fc="white",ec="none"),
                    arrowprops=dict(arrowstyle="-",color=c,lw=.55,shrinkA=.8,shrinkB=2.9))
    zoom = paper.axes(ax.inset_axes([.449,.133,.488,.365],zorder=19))
    zoom.set(xlim=(28.5,51.5),ylim=(200.5,221),xticks=[30,40,50],yticks=[204,211,218])
    zoom.tick_params(labelsize=8.5,length=2.5,pad=1.8)
    for spine in zoom.spines.values():
        spine.set(linewidth=.75,edgecolor="#111111")
    for key in (G,S):
        draw(zoom,key,f.K.iloc[-3:],f[key].iloc[-3:],ms=3.5,lw=1.1 if key==G else 1.35,
             mew=.7 if key==G else .5)
    bottom(fig,handles)
    return fig


def fig4(data):
    tab = data["table"].set_index("key")
    df = data["4"].set_index("key")
    assert len(df)==27 and df.index.is_unique and df.pid.eq(27028).all()
    common=df.index.intersection(tab.index)
    assert len(common)==15
    for col in ("mean_wsr","cpu_mean_ms"):
        np.testing.assert_array_equal(df.loc[common,col],tab.loc[common,col])
        df.loc[common,col]=tab.loc[common,col]
    fig,ax = figure("4",left=.139,right=.959,bottom=.31,top=.97)
    ax.set_xscale("log")
    ax.set(xlim=(2.8,2000),ylim=(100,226),xlabel="CPU Single-Thread Latency (ms/sample)",ylabel=WSR)
    ax.set_xticks([5,10,20,50,100,200,500,1000,2000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(20))
    lines = []
    for key, prefix, label in ((W,"WMMSE","WMMSE (AP-seq., 1–100 iters)"),
                               (G,"GR","G-R-WMMSE (AP-par., 1–100 iters)")):
        d=df.loc[[f"{prefix}{n}" for n in (1,2,3,5,10,20,50,100)]]
        lines.append(draw(ax,key,d.cpu_mean_ms,d.mean_wsr,label))
    d=df.loc[[f"L{n}_K30" for n in DEPTHS]]
    lines.append(draw(ax,S,d.cpu_mean_ms,d.mean_wsr,"SKA-DGU"))
    offsets = [(12,-10),(-15,8),(-18,9),(-16,14),(-2,18),(23,10)]
    for n,r,offset in zip(DEPTHS,d.itertuples(),offsets):
        arrow = (dict(arrowstyle="-",lw=.45,color="#A44D16",shrinkA=.6,shrinkB=3.3) if n>=4 else None)
        ax.annotate(rf"$L={n}$",(r.cpu_mean_ms,r.mean_wsr),xytext=offset,textcoords="offset points",
                    color="#863907",fontsize=8.5,ha="center",va="center",zorder=14,arrowprops=arrow)
    for k in (D,A):
        pt=df.loc[k]
        lines.append(draw(ax,k,[pt.cpu_mean_ms],[pt.mean_wsr],ls="none",zorder=11))
    bottom(fig,lines)
    return fig


def fig5(data):
    fig,ax=figure("5",left=.132,right=.98,top=.966,bottom=.164)
    handles,points=[],[]
    k=10
    raw=data[f"rates{k}"]
    summary=data["5"].loc[data["5"].K.eq(k)].set_index("key")
    for key in CORE:
        values=raw.loc[raw.key==key,"rate"].to_numpy()
        assert np.isfinite(values).all() and values.min()>=0
        assert len(values)==summary.loc[key,"n"]==k*1000
        assert abs(np.quantile(values,.1)-summary.loc[key,"p10"])<1e-12
        x,y=empirical_cdf(values)
        points.append(pd.DataFrame(dict(K=k,key=key,rate=x,cdf=y)))
        h,=ax.step(x,y,where="post",label=LABEL[key],**(fmt(key)|{"marker":""}))
        handles.append(h)
    ax.set(xlim=(0,raw.rate.max()*1.025),ylim=(0,1.025),
           xlabel="Per-user spectral efficiency (bps/Hz)")
    ax.set_ylabel("CDF")
    paper.legend(ax,handles=handles,loc="upper left",bbox_to_anchor=(.024,.962),
                 borderaxespad=0,borderpad=.38,labelspacing=.27)
    pd.concat(points).to_csv(OUT/"data/fig5_ecdf.csv",index=False)
    return fig


def fig6(data):
    fig,ax = figure("6",left=.143,right=.975,top=.965,bottom=.156)
    curves=[]
    for k in ("L4_K30",D,"arm2","arm1"):
        d=data["6"].loc[data["6"].key==k].sort_values("step")
        assert d.step.tolist()==[1,*range(200,6001,200)]
        hist=smooth_train_log(d)
        draw(ax,k,hist["grid"],hist["plotted"],markevery=(30 if k=="arm2" else 0,30))
        curves.append(pd.DataFrame(dict(key=k,step=hist["grid"],val_wsr_display=hist["plotted"])))
    ax.set(xlim=(-180,6180),ylim=(57,194),xticks=range(0,6001,1000),
           xlabel="Training Step",ylabel="Validation Weighted Sum Rate (bps/Hz)")
    paper.legend(ax,loc="lower right")
    pd.concat(curves).to_csv(OUT/"data/fig6_display.csv",index=False)
    return fig


def fig7(data, src=50):
    fig,ax=figure("7" if src==50 else "D",left=.141,right=.977,top=.967,bottom=.167)
    f=data["7"].loc[data["7"].source_K==src].pivot(index="K",columns="series",values="mean_wsr")
    assert f.index.tolist()==KS and f.loc[src,"per"]==f.loc[src,S]
    if src==30:
        ax.axvline(30,color="#BEBEBE",lw=.8,ls="--",alpha=.55,zorder=1)
    train = rf"$K_{{\mathrm{{train}}}}={src}$"
    names={"per":r"SKA-DGU ($L=10$, $K_{\mathrm{train}}=K_{\mathrm{test}}$)",
           S:f"SKA-DGU ($L=10$, {train})", D:f"DeepFP ({train})", A:f"Bipartite-GAT ({train})"}
    opts={"per":dict(ms=7.5,mew=1.2,mfc="white",mec=fmt(S)["color"],ls="--",lw=1.35,zorder=9,marks=1),
          S:dict(ms=4.5,marks=1),D:dict(marks=(0,2)),A:dict(marks=(1,2))}
    handles=[draw(ax,k,f.index,f[k],names.get(k),**opts.get(k,{})) for k in (W,"per",S,D,A)]
    ax.set(xticks=KS,xlim=(8,52),ylim=(91,237),ylabel=WSR,
           xlabel=r"Test Number of Users ($K_{\mathrm{test}}$)")
    paper.legend(ax,handles=handles,loc="lower right",bbox_to_anchor=(.976,.034),
                 borderaxespad=0,borderpad=.38,labelspacing=.27)
    return fig


def fig8(data):
    fig,axes=figure("8",3,sharey=True,left=.067,right=.986,bottom=.295,top=.878,wspace=.108)
    handles=[]
    panels=[("rayleigh","(a) Rayleigh",r"Rayleigh Scale ($\eta_{\mathrm{Ray}}$)"),
            ("rician","(b) Rician",r"Rician $K$-Factor ($\kappa$)"),
            ("los","(c) LoS",r"LoS Strength ($\gamma_{\mathrm{LoS}}$)")]
    for i,(ax,(kind,title,xlabel)) in enumerate(zip(axes,panels)):
        f=data["8"].loc[data["8"].panel==kind].pivot(index="x",columns="key",values="relative_pct")
        np.testing.assert_allclose(f.index,np.arange(0,4.1,.5) if i==2 else np.arange(.5,9.6,.5))
        np.testing.assert_allclose(f[G],100)
        assert f.min().min()>70 and f.max().max()<103.5
        for key in (S,D,A,G):
            label="G-R-WMMSE baseline" if key==G else LABEL[key]
            h=draw(ax,key,f.index,f[key],label,marks=(int(key in (G,A)),2))
            if not i:
                handles.append(h)
        ax.set_title(title,pad=4)
        ax.set_xlabel(xlabel)
        ax.set_xticks([0,1,2,3,4] if i==2 else [.5,2,4,6,8,9.5])
        ax.margins(x=.044)
    axes[0].set(ylabel="Relative WSR (%)",ylim=(70,103.5),yticks=[70,80,90,100])
    bottom(fig,handles,4,.022)
    return fig


def fig9(data, nmse=False):
    if nmse:
        fig,ax=figure("C",left=.139,right=.976,top=.967,bottom=.304)
        axes=[ax]
    else:
        fig,axes=plt.subplots(2, 1, figsize=FIGURES["9"][1:])
        fig.subplots_adjust(left=.14,right=.963,top=.942,bottom=.177,hspace=.48)
        for ax in axes:
            paper.axes(ax)
    handles={}
    panels=[("random","(a) Random Interference Link Drop",r"$\rho_{\mathrm{rand}}$ (%)",(55,215)),
            ("targeted","(b) Weakest CSI Coefficient Drop",r"$\rho_{\mathrm{targ}}$ (%)",(-8,215)),
            ("nmse","(c) Continuous MMSE CSI Error","Per-Link MMSE NMSE (dB)",(55,205))]
    keys=[G,"WMMSE5",S,D,A]
    # Several paths cross or coincide (especially at 100% drop).
    # Stagger only marker indices, never the x or y coordinates.
    markers = {
        "random": {G:[1,3,5,7,9],"WMMSE5":(0,2),S:(0,2),D:[1,3,5,7],A:[3,5,7,9]},
        "targeted": {G:[1,3,5,9],"WMMSE5":[0,3,5,7],S:(0,2),D:[1,4,6,9],A:[2,5,7]},
        "nmse": {G:[2,3,4],"WMMSE5":[0,1,2,3],S:[0,2,3,4],"ft":1,D:[0,2,4],A:[1,3]},
    }
    for i,(ax,(kind,title,xlabel,ylim)) in enumerate(zip(axes,panels[2:] if nmse else panels[:2]),start=2 if nmse else 0):
        f=data["9"].loc[data["9"].panel==kind].pivot(index="x",columns="key",values="mean_wsr")
        np.testing.assert_allclose(f.index,[-25,-20,-15,-10,-5] if i==2 else np.arange(0,101,10))
        expected=keys+(["ft"] if i==2 else [])
        assert set(f)==set(expected)
        for key in expected:
            line=draw(ax,key,f.index,f[key],marks=markers[kind][key],
                      ms=7 if key=="ft" else .89*fmt(key)["ms"])
            handles.setdefault(key,line)
        if not nmse:
            ax.set_title(title,pad=5)
            ax.set_yticks([75,100,125,150,175,200] if i==0 else [0,50,100,150,200])
        ax.set(xlim=(-26,-4) if i==2 else (-3,103),ylim=ylim,xlabel=xlabel,ylabel=WSR)
        ax.set_xticks(f.index if i==2 else range(0,101,20))
    if nmse:
        bottom(fig,[handles[k] for k in (G,"WMMSE5",S,"ft",D,A)])
    else:
        bottom(fig,[handles[k] for k in (G,D,"WMMSE5",A,S)],3,.014,
               handlelength=1.95,columnspacing=.78,handletextpad=.42)
    return fig


def gpu(data):
    fig,ax=figure("A",left=.129,right=.969,top=.967,bottom=.314)
    f=data["A"].set_index("batch")
    assert f.index.tolist()==[1,16,32,64]
    assert f.min().min()>.15 and f.max().max()<1000
    assert f.loc[64,"ska30"]<.5<f.loc[32,"ska30"]
    ax.set_yscale("log")
    ax.set(xlim=(-1,66),ylim=(.15,1000),xticks=f.index,
           xlabel=r"Batch Size ($B$)",ylabel="Per-RB GPU Latency (ms/RB)")
    ax.set_yticks([.2,.5,1,2,5,10,20,50,100,200,500,1000])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.axhline(.5,ls="--",color="#8A8A8A",lw=.8,zorder=1)
    ax.text(.8,.42,"0.5 ms (5G NR slot)",ha="left",va="top",fontsize=8.5,color="#505050")
    lines=[]
    marks={S:1,G:1,"L4":[1,2],"L5":[0,2,3],D:[0,3],"deepfp_large":[1,3],A:[1,2,3]}
    for key in (S,"L5","L4",G,D,"deepfp_large",A):
        col={S:"ska30",G:"gr100"}.get(key,key)
        lines.append(draw(ax,key,f.index,f[col],marks=marks[key],
                          ms=fmt(key)["ms"] if key in (S,G) else .8*fmt(key)["ms"]))
    ax.annotate(f"{f.loc[64,'ska30']:.3f}",xy=(64,f.loc[64,"ska30"]),xytext=(-13,5),
                textcoords="offset points",ha="right",va="bottom",color=fmt(S)["color"],
                fontsize=8.5,zorder=15,arrowprops=dict(arrowstyle="-",color=fmt(S)["color"],
                                                     lw=.5,shrinkA=1,shrinkB=3))
    bottom(fig,lines,2,.017)
    return fig


def scaling(data):
    fig,axes=figure("B",2,sharey=True,left=.128,right=.964,top=.942,bottom=.246,wspace=.16)
    df=data["B"].sort_values(["M","depth"])
    np.testing.assert_allclose(df.speedup,df.dense_ms/df.sparse_ms)
    np.testing.assert_allclose(df.speedup.round(2),[1.74,1.82,2.97,3.18])
    bars=[]
    for j,(ax,col,ticks,limit,label) in enumerate(zip(
            axes,("drop","speedup"),([0,25,50,75,100],[0,1,2,3,4]),(112,4.4),
            ("Edge Density Reduction (%)","CPU Speedup (×)"))):
        ax.set(xlim=(0,limit),xticks=ticks,ylim=(-.55,1.55),yticks=[1,0],xlabel=label)
        ax.grid(False,axis="y")
        ax.set_yticklabels([r"$M=50$",r"$M=100$"])
        ax.axhline(.5,color="#B0B0B0",ls="--",lw=.5,alpha=.35)
        for i,depth in enumerate((4,10)):
            vals=df[df.depth==depth][col].to_numpy()
            pos=np.array([1.,0.])+(.18 if i==0 else -.18)
            color=fmt(G if i==0 else S)["color"]
            group=ax.barh(pos,vals,height=.29,fc=color,ec="white",lw=.6,
                          label=rf"SKA-DGU ($L={depth}$, $C=8$)")
            if not j:
                bars.append(group)
            for y,v in zip(pos,vals):
                txt=f"{v:.1f}%" if not j else f"{v:.2f}×"
                ax.text(v+.021*limit,y,txt,ha="left",va="center",fontsize=8.5,color=color)
    bottom(fig,bars,2,y=.03,handlelength=1.65,columnspacing=1.55)
    return fig


DRAW = dict(zip(FIGURES,(fig3,fig4,fig5,fig6,fig7,fig8,fig9,lambda d:fig9(d,True),lambda d:fig7(d,30),gpu,scaling),strict=True))


def render(fig_id, data):
    name,w,h = FIGURES[fig_id]
    fig = DRAW[fig_id](data)
    try:
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        if min(bbox.x0,bbox.y0,w-bbox.x1,h-bbox.y1)<0:
            raise ValueError((name,"Content outside page",bbox.bounds))
        options = {}
        if fig_id == "9":
            # Include the printable area in tight cropping to keep the exact column width.
            pad = .03
            fig.add_artist(plt.Rectangle((pad/w,pad/h),1-2*pad/w,1-2*pad/h,
                                         transform=fig.transFigure,fill=False,edgecolor="none"))
            options = dict(bbox_inches="tight", pad_inches=pad)
        fig.savefig(OUT/folder(fig_id,"pdf")/f"{name}.pdf",metadata={"CreationDate":None,"ModDate":None},**options)
        fig.savefig(OUT/folder(fig_id,"png")/f"{name}.png",dpi=300)
        print(name, "saved",flush=True)
    finally:
        plt.close(fig)


def check_artwork():
    from pypdf import PdfReader

    artwork = {}
    for number, (name, width, height) in FIGURES.items():
        pdf = OUT/f"{folder(number,'pdf')}/{name}.pdf"
        png = OUT/f"{folder(number,'png')}/{name}.png"
        reader = PdfReader(pdf)
        assert len(reader.pages) == 1
        page = reader.pages[0]
        box = page.mediabox
        np.testing.assert_allclose([float(box.width), float(box.height)],
                                   np.multiply([width, height], 72), rtol=0, atol=.001)
        resources = page["/Resources"]
        fonts = []
        for ref in resources["/Font"].get_object().values():
            font = ref.get_object()
            assert font["/Subtype"] == "/Type0"
            child = font["/DescendantFonts"][0].get_object()
            assert child["/Subtype"] == "/CIDFontType2" and "/FontFile2" in child["/FontDescriptor"]
            fonts.append(str(font["/BaseFont"]).split("+")[-1])
        assert any("TimesNewRoman" in f for f in fonts)
        assert all("TimesNewRoman" in f or "STIX" in f for f in fonts)
        assert all(ref.get_object()["/Subtype"] == "/Form"
                   for ref in resources["/XObject"].get_object().values())
        text = "".join(page.extract_text().split())
        assert S in text and S.replace("DGU", "DU") not in text
        assert "PMMSE" not in text.upper().replace("-", "")
        assert ("(L=10,FT)" in text) == (number == "C")
        with Image.open(png) as im:
            assert im.size == (round(300*width), round(300*height))
            np.testing.assert_allclose(im.info["dpi"], [300, 300], atol=.01)
            artwork[number] = dict(name=name, inches=[width,height], pixels=list(im.size),
                                   embedded_true_type=fonts, pdf_sha256=digest(pdf),
                                   png_sha256=digest(png))
            im.verify()
    return artwork


def manifest():
    notes = {
        "3": "五种方法，放大图比较 K = 30、40、50 的两条曲线。",
        "4": "24 个同进程 CPU 延迟点。为显示 L = 1，横轴下限扩至 2.8 ms。",
        "5": "K = 10，每种方法 10,000 条逐用户速率。",
        "6": "四条验证轨迹，每条 31 个实测点，首点为第 1 步。",
        "7": "固定训练负载为 50，空心圆为各负载单独训练的结果。",
        "8": "三个子图依次包含 19、19、9 个坐标，各自以 G-R-WMMSE 为 100%。",
        "9": "两组各 11 个丢弃率。",
        "C": "连续估计误差，5 档标称 NMSE。酒红星标表示微调。",
        "D": "固定训练负载为 30，灰线标出训练负载。",
        "A": "七种方法。L = 10、B = 64 时为 0.471 ms/RB。虚线代表 0.5 ms 参考值。",
        "B": "比较 C = 8 与稠密图。M = 100 时 L = 4 采用匹配重训，L = 10 从 K = 50 迁移。",
    }
    rows = [
        "# TCOM 实验图 · 第二版", "",
        "每张图均有嵌入 TrueType 字体的矢量 PDF 和 300 DPI PNG。", "",
        "| 图号 | PDF | PNG | 画幅 (in) | 读图说明 |", "|---|---|---|---|---|",
    ]
    for number, (name, w, h) in FIGURES.items():
        rows.append(f"| {number} | [{name}]({folder(number,'pdf')}/{name}.pdf) | [预览]({folder(number,'png')}/{name}.png) "
                    f"| {w:g} × {h:g} | {notes[number]} |")
    rows += [
        "", "## 数据与复现", "",
        "- [Table II](unified_table_II.md) 的完整 [CSV](unified_table_II.csv) 按字节保留第一版，Markdown 省略集中式部分 MMSE。"
        "沿用 PID 27028、逻辑核 6 的测量，未训练或测速。",
        "- data/ 沿用第一版源表文件名，图 4 使用 fig4.csv 和 Table II。"
        "曲线接近时交错显示标记，保留全部坐标。",
        "- 图 5 的第一版 CSV 仅含样本数和 P10。使用第一版 audit.json 指定的 Step 2 "
        "原始速率，核对 SHA-256、样本数和 P10 后计算右连续经验 CDF，见 data/fig5_ecdf.csv。",
        "- 图 6 的原始验证值见 data/convergence_K30.csv。显示曲线沿用原稿 EMA "
        "（α = 0.45）和 PCHIP 插值（20 步间隔），另存于 data/fig6_display.csv。",
        "- 补充图 C 横轴为逐链路标称 NMSE。原版记录的 1,000 个样本中，"
        "逐实现误差比值的均值较标称值高 6.82%–11.92%。",
        "- 补充图 A 的纵轴为总批次耗时除以 RB 数，不能据此推断整批在 0.5 ms 内完成。",
        "- 在含原存档的仓库根目录运行 python scripts/plot/plot_tcom_paper_final_v2.py，"
        "检查预览后追加 --pack 参数打包。输入摘要与图件规格见 [audit.json](audit.json)。",
    ]
    return "\n".join(rows) + "\n"


def table_bytes(table):
    raw = (V1/table).read_bytes()
    if table.endswith(".csv"):
        return raw
    return b"".join(row for row in raw.splitlines(True) if b"P-MMSE" not in row)


def copy_inputs(data):
    for table in TABLES:
        (OUT/table).write_bytes(table_bytes(table))
        assert (OUT/table).read_bytes() == table_bytes(table)
    for number, name in CSV_FILES.items():
        path = Path("data")/name
        if number in ("3","9","A"):
            data[number].to_csv(OUT/path, index=False)
        else:
            shutil.copyfile(V1/path, OUT/path)
        restored = pd.read_csv(OUT/path, float_precision="round_trip")
        pd.testing.assert_frame_equal(data[number].reset_index(drop=True), restored, check_exact=True)
        assert "pmmse" not in (OUT/path).read_text(encoding="utf-8").lower().replace("-", "")


def export():
    data, sources = load_sources()
    for folder in ("data", "pdfs", "pngs", "pdfs_new", "pngs_new", "scripts/plot"):
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    copy_inputs(data)
    paper.setup()
    for number in FIGURES:
        render(number, data)
    script = Path(__file__).resolve().relative_to(PROJECT)
    shutil.copyfile(PROJECT/script, OUT/script)
    for path in (script.as_posix(), "scripts/plot/plot_final_r3.py",
                 "scripts/plot/plot_r2_history.py", "src/cf_mimo/viz/tcom_r2.py"):
        sources[path] = digest(PROJECT/path)
    (OUT/"figures_manifest.md").write_text(manifest(), encoding="utf-8")
    csv_names = [*CSV_FILES.values(), "fig5_ecdf.csv", "fig6_display.csv"]
    report = dict(sources=sources, artwork=check_artwork(), table_pid=27028, logical_cpu=6,
                  data={name:digest(OUT/"data"/name) for name in csv_names})
    (OUT/"audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("Checked 11 vector PDFs and 11 PNGs at 300 DPI. Inspect previews before --pack.")


def pack():
    """Seal the reviewed files without re-rendering or adding unrelated files."""
    report = json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    for rel, sha in report["sources"].items():
        if digest(PROJECT/rel) != sha:
            raise ValueError(f"Source changed since rendering: {rel}")
    assert check_artwork() == report["artwork"]
    files = [*TABLES, "audit.json", "figures_manifest.md"]
    for table in TABLES:
        assert (OUT/table).read_bytes() == table_bytes(table)
    script = Path(__file__).resolve().relative_to(PROJECT).as_posix()
    assert digest(OUT/script) == report["sources"][script]
    files.append(script)
    for name, sha in report["data"].items():
        assert digest(OUT/"data"/name) == sha
        files.append(f"data/{name}")
    for number, (name, _, _) in FIGURES.items():
        files.extend([f"{folder(number,'pdf')}/{name}.pdf", f"{folder(number,'png')}/{name}.png"])
    hashes = {name:digest(OUT/name) for name in sorted(files)}
    sums = OUT/"SHA256SUMS"
    sums.write_text("".join(f"{sha}  {name}\n" for name,sha in hashes.items()), encoding="utf-8")
    hashes[sums.name] = digest(sums)
    dest = OUT.with_suffix(".zip")
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
        for name in hashes:
            archive.write(OUT/name, arcname=name)
    with ZipFile(dest) as archive:
        assert archive.testzip() is None and archive.namelist() == list(hashes)
        for name, sha in hashes.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == sha, name
    print(dest, len(hashes), "files", dest.stat().st_size, "bytes", digest(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true", help="Verify and package reviewed artwork")
    if not __debug__:
        raise RuntimeError("Validation needs assertions enabled")
    if parser.parse_args().pack:
        pack()
    else:
        export()


if __name__ == "__main__":
    main()
