"""Presentation-only helpers: use original calibration kernels and saved report tables.
No timing benchmark is rerun when this module is imported or the slides render.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import HTML, display
from plotly.offline import get_plotlyjs
from entropy_calibration.dual import (
    posterior_probabilities, analytical_evaluation, analytical_gradient,
    analytical_hessian, automatic_gradient, automatic_hessian, direct_hessian,
    log_normalizer, dual_objective,
)
from entropy_calibration.solvers import custom_newton

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
validation = pd.read_csv(ROOT / "results/validation.csv")
optim = pd.read_csv(ROOT / "results/optimization.csv")
scaling = pd.read_csv(ROOT / "results/scaling.csv")
precision = pd.read_csv(ROOT / "results/precision.csv")
hardware = pd.read_csv(ROOT / "results/hardware.csv")
hardware_accuracy = pd.read_csv(ROOT / "results/hardware_accuracy.csv")
assert len(optim) == 13 and len(scaling) == 40 and len(precision) == 12 and len(hardware) == 12
assert not scaling.duplicated(["n", "k", "Method", "Differentiation"]).any()
assert not hardware.duplicated(["k", "Precision", "Device"]).any()

C = dict(ink="#172D42", muted="#66788A", grid="#E4EBF0", gray="#8394A3",
         teal="#00897B", blue="#3567AD", amber="#C48218", red="#B84040",
         purple="#7965A8")
_first_figure = True

def present(fig, height=420, bottom=84, top=55, legend_y=-0.19):
    """Display responsive interactive charts that work in the standalone deck."""
    global _first_figure
    fig.update_layout(template="plotly_white", width=None, height=height,
        autosize=True,
        font=dict(family="Arial, sans-serif", size=18, color=C['ink']),
        margin=dict(l=78,r=48,t=top,b=bottom),
        legend=dict(orientation="h", y=legend_y, x=0, font=dict(size=15)),
        hoverlabel=dict(namelength=-1), paper_bgcolor="white", plot_bgcolor="white")
    fig.update_annotations(font_size=17)
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor=C['grid'], automargin=True)
    # Plotly's automatic log ticks can land at fractional decades and are
    # easily mistaken for linear values. Use clean decade ticks on every log axis.
    fig.for_each_yaxis(
        lambda axis: axis.update(dtick=1, tickformat="~g")
        if axis.type == "log" else None
    )
    # Use one shared Plotly bundle. Inlining Plotly.js in every notebook output
    # caused Reveal.js to render all the chart scripts before its slide DOM.
    if _first_figure:
        # Keep the library script separate from the graph markup. Quarto lifts
        # script-bearing HTML outputs out of Reveal sections; combining them
        # would lift the first graph (and its slider) out of the deck as well.
        display(HTML(f"<script>{get_plotlyjs()}</script>"))
    html = fig.to_html(full_html=False, include_plotlyjs=False,
        config=dict(displaylogo=False, responsive=True,
                    modeBarButtonsToRemove=['lasso2d','select2d']))
    display(HTML(html))
    _first_figure = False
    return fig


def ok(frame):
    return frame['Success'] & frame['Calibration achieved']


def plot_derivatives_jit():
    fig=make_subplots(rows=1,cols=2,subplot_titles=("Trust-exact", "BFGS"),horizontal_spacing=.14)
    for j,method in enumerate(['trust-exact','BFGS'],1):
        for deriv,color in [('AD',C['blue']),('Analytical',C['teal'])]:
            d=optim[(optim.Method==method)&(optim.Differentiation==deriv)&(optim.Scaling=='Raw')&ok(optim)].sort_values('JIT')
            fig.add_trace(go.Scatter(x=['No JIT','JIT'],y=d['Runtime (ms)'],name=deriv,mode='lines+markers+text',
              line=dict(color=color,width=2.8),marker=dict(color=color,size=11),legendgroup=deriv,showlegend=j==1,
              text=[f'{x:.1f}' for x in d['Runtime (ms)']],textposition='top right' if deriv=='AD' else 'bottom left',cliponaxis=False,
              customdata=d[['Runtime IQR (ms)','Iterations']].to_numpy(),
              hovertemplate='%{y:.3f} ms<br>IQR: %{customdata[0]:.3f} ms<br>Iterations: %{customdata[1]}<extra>%{fullData.name}</extra>'),1,j)
    fig.update_layout(barmode='group')
    fig.update_xaxes(range=[-.4,1.4])
    fig.update_yaxes(type='log',dtick=1,tickformat='.0e',range=[0.45,3.55],title_text='Median runtime (ms, log scale)',row=1,col=1)
    fig.update_yaxes(type='log',dtick=1,tickformat='.0e',range=[0.45,3.55],row=1,col=2)
    return present(fig, 420)

def plot_standardization():
    selected=[('Custom Newton','Analytical'),('trust-exact','Analytical'),('BFGS','AD')]
    labels=['Newton','Trust-exact','BFGS']
    fig=make_subplots(rows=1,cols=2,subplot_titles=('Median runtime','Iterations'),horizontal_spacing=.14)
    for scale,color in [('Raw',C['gray']),('Standardized',C['teal'])]:
        d=pd.DataFrame([optim[(optim.Method==meth)&(optim.Differentiation==deriv)&(optim.Scaling==scale)&optim.JIT].iloc[0] for meth,deriv in selected])
        for j,col in [(1,'Runtime (ms)'),(2,'Iterations')]:
            fig.add_trace(go.Scatter(x=np.arange(3)+(-.13 if scale=='Raw' else .13),y=d[col],name=scale,legendgroup=scale,showlegend=j==1,mode='markers+text',
                marker=dict(color=color,size=11),text=[f'{x:.1f}' if j==1 else str(int(x)) for x in d[col]],
                textposition='top left' if scale=='Raw' else 'bottom right',cliponaxis=False,customdata=d[['Runtime IQR (ms)','Moment residual']].to_numpy(),
                hovertext=labels,hovertemplate='%{hovertext}: %{y:.3g}<br>Runtime IQR: %{customdata[0]:.3g} ms<br>Moment residual: %{customdata[1]:.2e}<extra>%{fullData.name}</extra>'),1,j)
    fig.update_layout(barmode='group')
    fig.update_xaxes(tickvals=[0,1,2],ticktext=labels,range=[-.55,2.55])
    fig.update_yaxes(type='log',range=[0.3,2.15],title_text='ms (log scale)',row=1,col=1)
    fig.update_yaxes(type='log',range=[0.3,2.85],title_text='Iterations (log scale)',row=1,col=2)
    return present(fig, 420)

def plot_scaling():
    methods=[('Custom Newton','Analytical','Custom Newton',C['teal'],'solid'),
     ('trust-exact','Analytical','Trust-exact · analytical',C['blue'],'solid'),
     ('trust-exact','AD','Trust-exact · AD',C['purple'],'dash'),
     ('BFGS','AD','BFGS · AD',C['amber'],'solid'),
     ('CVXPY primal','Solver-managed','CVXPY / CLARABEL',C['gray'],'solid')]
    fig=make_subplots(rows=1,cols=2,subplot_titles=('Vary n · k = 50','Vary k · n = 2,510'),horizontal_spacing=.13,shared_yaxes=True)
    for j,x,mask in [(1,'n',scaling.k==50),(2,'k',scaling.n==2510)]:
        for method,deriv,label,color,dash in methods:
            d=scaling[mask & (scaling.Method==method)&(scaling.Differentiation==deriv)].sort_values(x)
            y=d['Runtime (ms)'].where(ok(d))
            fig.add_trace(go.Scatter(x=d[x],y=y,mode='lines+markers',name=label,legendgroup=label,showlegend=j==1,
              line=dict(color=color,width=2.8,dash=dash),marker=dict(size=8),connectgaps=False,
              customdata=d[['Iterations','Condition number','Adjustment scale','Feasibility margin']].to_numpy(),
              hovertemplate=f'{x}=%{{x}}<br>%{{y:.3f}} ms<br>Iterations: %{{customdata[0]}}<br>Initial κ: %{{customdata[1]:.1f}}<br>Target scale: %{{customdata[2]}}<br>Feasibility margin: %{{customdata[3]:.3f}}<extra>%{{fullData.name}}</extra>'),1,j)
    fig.update_xaxes(title_text='Scenarios n',tickvals=[250,500,1000,2510],row=1,col=1)
    fig.update_xaxes(title_text='Constraints k',tickvals=[10,50,100,200,469],row=1,col=2)
    fig.update_yaxes(type='log',range=[0,4.4],title_text='Median warm runtime (ms, log scale)',row=1,col=1)
    fig.update_yaxes(type='log',range=[0,4.4],row=1,col=2)
    return present(fig, 440, bottom=100, legend_y=-.22)

def plot_precision():
    fig=make_subplots(rows=1,cols=2,subplot_titles=('Strict: 10⁻⁸ · residual / tolerance','Relaxed: 10⁻⁶ · valid runtime'),horizontal_spacing=.15)
    strict=precision[np.isclose(precision.Tolerance,1e-8,rtol=0,atol=1e-12)].copy()
    relaxed=precision[np.isclose(precision.Tolerance,1e-6,rtol=0,atol=1e-12)].copy()
    strict['ratio']=strict[['Moment residual','Normalization error']].max(axis=1)/strict.Tolerance
    for dtype,color in [('float64',C['blue']),('float32',C['amber'])]:
        d=strict[(strict.Precision==dtype)&strict.Success].sort_values('k')
        fig.add_trace(go.Scatter(x=d.k,y=d.ratio,mode='lines+markers',name=dtype,legendgroup=dtype,
          line=dict(color=color,width=2.5),marker=dict(color=[color if v else C['red'] for v in d['Calibration achieved']],
          symbol=['circle' if v else 'x' for v in d['Calibration achieved']],size=11),
          customdata=d[['Moment residual','Normalization error']].to_numpy(),
          hovertemplate='k=%{x}<br>Ratio: %{y:.3g}<br>Moment: %{customdata[0]:.2e}<br>Normalization: %{customdata[1]:.2e}<extra>%{fullData.name}</extra>'),1,1)
        d=relaxed[(relaxed.Precision==dtype)&ok(relaxed)].sort_values('k')
        fig.add_trace(go.Bar(x=d.k.astype(str),y=d['Runtime (ms)'],name=dtype,legendgroup=dtype,showlegend=False,marker_color=color,
           text=[f'{x:.1f}' for x in d['Runtime (ms)']],textposition='outside',cliponaxis=False,
           customdata=d[['Iterations','Runtime IQR (ms)']].to_numpy(),hovertemplate='%{y:.2f} ms<br>Iterations: %{customdata[0]}<br>IQR: %{customdata[1]:.2f} ms<extra>%{fullData.name}</extra>'),1,2)
    fig.add_hline(y=1,line_dash='dash',line_color=C['red'],row=1,col=1)
    fig.add_annotation(x=469,y=0.84,xref='x',yref='y domain',text='FP32: max iterations<br>(no residual returned)',showarrow=False,font=dict(color=C['red'],size=12),xanchor='right')
    fig.update_layout(barmode='group')
    fig.update_xaxes(title_text='Constraints k',tickvals=[50,200,469],row=1,col=1)
    fig.update_xaxes(title_text='Constraints k',row=1,col=2)
    fig.update_yaxes(type='log',title_text='Residual / tolerance (log scale)',row=1,col=1)
    fig.update_yaxes(title_text='Median runtime (ms)',range=[0,125],row=1,col=2)
    return present(fig, 420)

def plot_hardware():
    fig=make_subplots(rows=1,cols=2,subplot_titles=('GPU speedup at fixed precision','Approximate runtime per iteration'),horizontal_spacing=.14)
    for dtype,color in [('float32',C['amber']),('float64',C['blue'])]:
        d=hardware[(hardware.Precision==dtype)&hardware.Valid].pivot(index='k',columns='Device',values='Runtime (ms)').sort_index()
        ratio=d.cpu/d.gpu
        fig.add_trace(go.Scatter(x=d.index,y=ratio,mode='lines+markers+text',text=[f'{x:.2f}×' for x in ratio],textposition='top center',name=dtype,line=dict(color=color,width=3),marker=dict(size=9),
          customdata=d[['cpu','gpu']].to_numpy(),hovertemplate='k=%{x}<br>Speedup %{y:.2f}×<br>CPU %{customdata[0]:.3f} ms<br>GPU %{customdata[1]:.3f} ms<extra>%{fullData.name}</extra>'),1,1)
    for device,color in [('cpu',C['gray']),('gpu',C['teal'])]:
        d=hardware[(hardware.Precision=='float64')&(hardware.Device==device)&hardware.Valid].sort_values('k')
        fig.add_trace(go.Scatter(x=d.k,y=d['Runtime (ms)']/d.Iterations,mode='lines+markers',name=f'{device.upper()} · float64',line=dict(color=color,width=3),marker=dict(size=9),
          customdata=d[['Runtime (ms)','Runtime IQR (ms)','Iterations']].to_numpy(),hovertemplate='k=%{x}<br>Approx. %{y:.2f} ms/iteration<br>Total %{customdata[0]:.3f} ms<br>IQR %{customdata[1]:.3f} ms<br>Iterations %{customdata[2]}<extra>%{fullData.name}</extra>'),1,2)
    fig.add_hline(y=1,line_dash='dash',line_color=C['muted'],row=1,col=1)
    fig.update_xaxes(tickvals=[50,200,469],title_text='Constraints k')
    fig.update_yaxes(title_text='CPU runtime / GPU runtime',range=[0,13.5],row=1,col=1)
    fig.update_yaxes(title_text='Median runtime / iterations (ms)',row=1,col=2)
    return present(fig, 420)


def plot_normalization():
    """One-feature teaching example using actual dual and Newton implementations."""
    b = jnp.array([-2., -1., 0., 1., 2.], dtype=jnp.float64)
    B = b[:, None]
    q = jnp.array([.1, .2, .3, .3, .1], dtype=jnp.float64)
    m = jnp.array([.7], dtype=jnp.float64)
    lq = jnp.log(q)
    fitted, _ = custom_newton(B, lq, m, tolerance=1e-10, compiled=False)
    star = float(fitted[0])

    def evaluate(lam):
        l = jnp.array([lam], dtype=jnp.float64)
        rho, g, H, _ = analytical_evaluation(l, B, lq, m)
        p = posterior_probabilities(l, B, lq)
        return np.asarray(p), float(rho), float(g[0]), float(H[0,0]), float((B.T @ p)[0])

    # Vectorized evaluation of the real objective for the static curve.
    xs = np.linspace(-2., 2., 201)
    curve = np.asarray(jax.vmap(lambda l: dual_objective(l, B, lq, m))(jnp.asarray(xs[:, None])))
    b, q = np.asarray(b), np.asarray(q)
    p0, r0, _, _, _ = evaluate(0.)
    rs = evaluate(star)[1]
    assert abs(evaluate(star)[2]) < 1e-10
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Scenario probabilities", "Reduced dual objective"), horizontal_spacing=.14)
    fig.add_trace(go.Bar(x=b, y=q, name="p₁ · prior", marker_color=C['gray']),1,1)
    fig.add_trace(go.Bar(x=b, y=p0, name="p₂(λ) · calibrated", marker_color=C['teal']),1,1)
    fig.add_trace(go.Scatter(x=xs, y=curve, name="ρ(λ)", line=dict(color=C['blue'],width=3)),1,2)
    fig.add_trace(go.Scatter(x=[star], y=[rs], name="Newton optimum", mode="markers", marker=dict(color=C['teal'],size=12,symbol="diamond")),1,2)
    fig.add_trace(go.Scatter(x=[0.], y=[r0], name="Current λ", mode="markers", marker=dict(color=C['amber'],size=14)),1,2)
    def title(lam):
        p,r,g,H,mu = evaluate(lam)
        return f"Σp = {p.sum():.6f}  |  Mean = {mu:+.3f} (target 0.700)  |  g = {g:+.3f}  |  H = {H:.3f}"
    grid = sorted(set(np.r_[np.linspace(-2,2,17),star]))
    steps = []
    for lam in grid:
        p,r,_,_,_ = evaluate(lam)
        assert abs(p.sum()-1)<1e-12
        steps.append(dict(method="update", label="Opt." if lam==star else f"{lam:g}",
            args=[dict(x=[b,b,xs,[star],[lam]], y=[q,p,curve,[rs],[r]]),{"title.text":title(lam)}]))
    fig.update_layout(title=dict(text=title(0.),font=dict(size=21)), barmode="group",
        sliders=[dict(active=grid.index(0.),steps=steps,currentvalue=dict(prefix="Multiplier λ: "),x=.04,len=.92,y=-.28,pad=dict(t=8),ticklen=3)])
    fig.update_xaxes(title_text="Feature b",tickvals=b,row=1,col=1)
    fig.update_yaxes(title_text="Probability",range=[0,1],row=1,col=1)
    fig.update_xaxes(title_text="Multiplier λ",range=[-2.1,2.1],row=1,col=2)
    fig.update_yaxes(title_text="ρ(λ)",row=1,col=2)
    return present(fig, height=480, bottom=142, top=100, legend_y=-.48)


def toy_check():
    """Fresh small example from §6, with derivative checks at nonzero λ."""
    B = jnp.array([[0.,-1.,1.],[1.,-1.,1.],[0.,0.,0.],[1.,1.,1.],[1.,0.,0.]],dtype=jnp.float64)
    q = jnp.array([.1,.2,.3,.3,.1],dtype=jnp.float64)
    m = jnp.array([.5,0.,.4],dtype=jnp.float64)
    lq = jnp.log(q)
    test = jnp.array([.2,-.1,.15])
    ga = analytical_gradient(test,B,lq,m)
    Ha = analytical_hessian(test,B,lq)
    gd = automatic_gradient(test,B,lq,m)
    Hd = automatic_hessian(test,B,lq,m)
    assert np.allclose(ga,gd,rtol=1e-10,atol=1e-12)
    assert np.allclose(Ha,Hd,rtol=1e-10,atol=1e-12)
    assert np.allclose(Ha,direct_hessian(test,B,lq),rtol=1e-10,atol=1e-12)
    lam, it = custom_newton(B,lq,m,tolerance=1e-8,compiled=False)
    p = posterior_probabilities(lam,B,lq)
    assert abs(float(p.sum())-1)<1e-12
    assert np.max(np.abs(np.asarray(B.T @ p-m)))<1e-8
    return dict(iterations=it, gradient_difference=float(jnp.max(jnp.abs(ga-gd))),
                hessian_difference=float(jnp.max(jnp.abs(Ha-Hd))),
                normalization=float(abs(p.sum()-1)), moment=float(jnp.max(jnp.abs(B.T@p-m))))


def plot_validation():
    """Recorded independent primal/dual comparison, plus fresh module check."""
    result = toy_check()
    v = validation.copy()
    v['Method'] = v['Method'].replace({'CVXPY':'CVXPY primal','trust-exact':'Trust-exact'})
    table = v[['Method','KL divergence','Moment residual','Normalization error','Posterior difference']].copy()
    table.columns = ['Method','KL','Moment error','Sum error','Max |p − p primal|']
    display(HTML(table.to_html(index=False, border=0, classes='compact-table', float_format=lambda x:f'{x:.2e}')))
    display(HTML(f'<p class="small-text">Fresh module check at nonzero λ: analytical vs AD — max |Δg| = {result["gradient_difference"]:.1e}; max |ΔH| = {result["hessian_difference"]:.1e}.</p>'))
    return result


def stable_demo():
    """Use actual posterior_probabilities, with log prior zero up to a common factor."""
    # Uniform prior and λ=1 produce z differing from [1000,1001,1002] only by log(3).
    z = jnp.array([1000.,1001.,1002.],dtype=jnp.float64)
    B = -z[:,None]
    q = jnp.full(3,1/3,dtype=jnp.float64)
    lq = jnp.log(q)
    lam = jnp.array([1.],dtype=jnp.float64)
    raw, _ = log_normalizer(lam,B,lq)
    direct = jnp.exp(raw)/jnp.exp(raw).sum()
    stable = posterior_probabilities(lam,B,lq)
    assert np.allclose(np.asarray(stable),[.09003057,.24472847,.66524096])
    display(HTML('<div class="demo-row"><span>Direct exp / sum: <b>'+str(np.asarray(direct))+'</b></span><span>Log-sum-exp: <b>'+str(np.round(np.asarray(stable),5))+'</b></span></div>'))
    return np.asarray(stable)
