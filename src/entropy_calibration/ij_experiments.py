"""Historical IJ experiments. All tables and figures are returned in memory.

The original calibration problem constructor and Newton solver are reused.
No experimental output is written to disk by this module.
"""
from typing import NamedTuple
from time import perf_counter
import jax
from jax.scipy.linalg import cho_solve
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax.numpy as jnp
from scipy.optimize import root, linprog
from scipy.special import softmax
from scipy.stats import spearmanr
from .problems import construct_calibration_problem, standardize_problem, check_feasibility
from .ij import (TOL, checked_inputs, checked_weights, exact_refit, prepare_ij,
                 influence_scores)


class ReturnPanel(NamedTuple):
    returns: np.ndarray
    assets: np.ndarray
    dates: np.ndarray


class HistoricalProblem(NamedTuple):
    B: jnp.ndarray
    q: jnp.ndarray
    m: jnp.ndarray
    raw_B: np.ndarray
    raw_m: np.ndarray
    selected: np.ndarray
    metadata: dict
    output_asset: str
    z: jnp.ndarray
    dates: np.ndarray


class Baseline(NamedTuple):
    problem: HistoricalProblem
    state: tuple
    influence: np.ndarray
    residual: np.ndarray
    iterations: int


def load_returns(path):
    """Use the same Polars cleaning as the reduced-dual benchmarks."""
    import polars as pl
    data = pl.read_parquet(path)
    data = data.filter(~pl.all_horizontal(pl.exclude('Date').is_null()))
    data = data.drop([c for c in data.columns if c != 'Date' and data[c].null_count() > 0])
    data = data.sort('Date')
    X = np.asarray(data.drop('Date').to_numpy(), dtype=np.float64)
    dates = np.asarray(data['Date'].to_numpy())
    if not np.isfinite(X).all() or len(np.unique(dates)) != len(dates):
        raise ValueError('Nonfinite returns or duplicate dates after cleaning')
    return ReturnPanel(X, np.asarray(data.drop('Date').columns), dates)


def historical_problem(panel, n=2510, k=50, seed=42, maximum_adjustment=.1, output_asset=None):
    """Freeze features, targets and scaling; choose an unconstrained output."""
    prob = construct_calibration_problem(panel.returns, n, k,
                                         maximum_adjustment=maximum_adjustment, seed=seed)
    selected = np.random.default_rng(seed).permutation(panel.returns.shape[1])[:k]
    raw_B, raw_m = prob['features'], prob['targets']
    np.testing.assert_array_equal(raw_B, panel.returns[-n:, selected])
    B, m, _ = standardize_problem(raw_B, raw_m)
    B, q, m = checked_inputs(B, prob['prior'], m)
    remaining = np.setdiff1d(np.arange(len(panel.assets)), selected)
    if not len(remaining):
        raise ValueError('An unconstrained output asset is required')
    j = remaining[0] if output_asset is None else int(np.flatnonzero(panel.assets == output_asset)[0])
    if j not in remaining:
        raise ValueError('Output asset must be unconstrained')
    return HistoricalProblem(B,q,m,raw_B,raw_m,selected,prob,str(panel.assets[j]),
                             jnp.asarray(panel.returns[-n:,j]),panel.dates[-n:])


def support_check(B,q,m,a,margin_tol=1e-8):
    """Use the original LP on the retained support; check rank separately."""
    B,q,m = map(np.asarray,(B,q,m))
    a = np.asarray(checked_weights(a,len(q)))
    active = a > 0
    X, reweighted = B[active], q[active]*a[active]
    reweighted /= reweighted.sum()
    margin = check_feasibility(X,reweighted,m)
    if margin is None:
        return 'infeasible', None
    if margin <= margin_tol:
        return 'boundary or near-boundary', margin
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(X)),X])) < B.shape[1]+1:
        return 'rank deficient', margin
    return 'regular interior', margin


def checked_exact(B,q,m,a,initial=None,tol=TOL,allow_fallback=True):
    """Numerically solve the original dual and validate retained probabilities.

    Return multipliers, adjusted probabilities, iterations, method, and any Newton failure.
    SciPy fallback uses its own softmax and covariance, not the JAX dual.
    """
    a = np.asarray(checked_weights(a,len(q)))
    X, original, target = map(np.asarray,(B,q,m))
    active = a > 0
    def check(lam,p):
        pp = np.asarray(p)
        if not (np.isfinite(np.asarray(lam)).all() and np.isfinite(pp).all()
                and np.all(pp[active] > 0) and np.all(pp[~active] == 0)
                and abs(pp.sum()-1)<1e-12 and np.max(np.abs(X.T@pp-target))<=1.01*tol):
            raise RuntimeError('Exact numerical fit failed support or residual check')
    try:
        lam,p,it = exact_refit(B,jnp.log(q),m,jnp.asarray(a),initial,tol)
        check(lam,p)
        return lam,p,it,'Newton',None
    except RuntimeError as exc:
        if not allow_fallback:
            raise
        failure = str(exc)
    Xa = X[active]; lp = np.log(original[active])+np.log(a[active])
    def probs(lam):
        return softmax(lp-Xa@lam)
    def fun(lam):
        return target-Xa.T@probs(lam)
    def jac(lam):
        p = probs(lam); D = Xa-Xa.T@p
        return D.T@(p[:,None]*D)
    start = np.zeros(X.shape[1]) if initial is None else np.asarray(initial)
    result = root(fun,start,jac=jac,tol=1e-10)
    p = np.zeros(len(q)); p[active] = probs(result.x)
    try:
        check(result.x,p)
    except RuntimeError as exc:
        raise RuntimeError(f'Newton: {failure}; SciPy root: {result.message}; {exc}') from exc
    return jnp.asarray(result.x),jnp.asarray(p),np.nan,'SciPy root fallback',failure


def fit_baseline(problem):
    B,q,m = problem[:3]
    lam,p,it,_,_ = checked_exact(B,q,m,np.ones(len(q)),allow_fallback=False)
    state = prepare_ij(lam,B,p)
    H = np.asarray(state.centered.T@(p[:,None]*state.centered))
    if np.linalg.eigvalsh(H)[0]<=0 or not np.isfinite(np.asarray(state.factor)).all():
        raise RuntimeError('Baseline covariance is not positive definite')
    if np.max(np.abs(problem.raw_B.T@np.asarray(p)-problem.raw_m))>1e-8:
        raise RuntimeError('Baseline raw moment error too large')
    I,e,_ = influence_scores(state,problem.z)
    np.testing.assert_allclose(I.sum(),0,atol=1e-12)
    np.testing.assert_allclose(B.T@I,0,atol=1e-12)
    return Baseline(problem,state,np.asarray(I),np.asarray(e),it)


def baseline_summary(base):
    p = np.asarray(base.state.adjusted); problem = base.problem
    D = np.asarray(base.state.centered)
    return pd.Series({'Scenarios':len(p),'Views':problem.B.shape[1],
        'Output asset':problem.output_asset,'Iterations':base.iterations,
        'Target adjustment scale':problem.metadata['adjustment_scale'],
        'LP margin':problem.metadata['feasibility_margin'],
        'Hessian condition':np.linalg.cond(D.T@(p[:,None]*D)),
        'Maximum raw moment residual':np.max(np.abs(problem.raw_B.T@p-problem.raw_m)),
        'Calibrated expected return (bp)':1e4*(p@np.asarray(problem.z))},name='Baseline')


def weighted_design(base):
    """Auxiliary augmented weighted design for deletion feasibility checks."""
    p = np.asarray(base.state.adjusted)
    V = np.column_stack([np.ones(len(p)),np.asarray(base.state.centered)])
    W = np.linalg.solve(V.T@(p[:,None]*V),V.T)
    return V,W,p*np.sum(V*W.T,axis=1)


def leave_one_out(base, progress=True):
    """Validate every date against a numerical refit; preserve failure reasons."""
    problem,state,I,e,_ = base
    B,q,m = problem[:3]; n=len(q); p=np.asarray(state.adjusted)
    V,W,h=weighted_design(base)
    rows=[]
    for j in range(n):
        a=np.ones(n); a[j]=0; retained=a>0
        status=None
        if 1-h[j]>1e-10:
            witness=p*(1+p[j]/(1-h[j])*(V@W[:,j])); witness[j]=0
            err=np.max(np.abs(np.r_[witness.sum()-1,np.asarray(B).T@witness-np.asarray(m)]))
            if np.all(witness[retained]>0) and err<1e-8:
                status='positive witness'
        if status is None:
            status=support_check(B,q,m,a)[0]
        row={'date':pd.Timestamp(problem.dates[j]),'scenario':j,'p':p[j],
             'residual':e[j],'influence':I[j],'weighted leverage':h[j],
             'IJ deletion bp':-1e4*I[j],'support':status,'status':status}
        if status in ('positive witness','regular interior'):
            try:
                _,pe,it,method,failure=checked_exact(B,q,m,a,state.multipliers)
                if np.max(np.abs(problem.raw_B.T@np.asarray(pe)-problem.raw_m))>1e-8:
                    raise RuntimeError('Raw moment error too large')
                row.update({'exact deletion bp':1e4*(float(pe@problem.z)-float(state.adjusted@problem.z)),
                            'status':'validated','exact method':method,'Newton failure':failure,'iterations':it})
            except RuntimeError as exc:
                row.update({'status':'numerical failure','reason':str(exc)})
        rows.append(row)
        if progress and (j+1)%500==0:
            print(f'LOO checked: {j+1}/{n}',flush=True)
    return pd.DataFrame(rows)


def summarize_loo(loo,k=10):
    """Compare absolute ranks on the validated common set; disclose coverage."""
    valid=loo.loc[loo.status=='validated'].copy()
    if len(valid)<k:
        raise RuntimeError('Insufficient validated refits for top-k comparison')
    actual=valid['exact deletion bp']; pred=valid['IJ deletion bp']
    exact_ids=actual.abs().nlargest(k).index; pred_ids=pred.abs().nlargest(k).index
    err=(pred-actual).abs()
    summary=pd.Series({'Validated':len(valid),'Total':len(loo),
        'Newton fallbacks':int((valid['exact method']=='SciPy root fallback').sum()),
        'Top-k recovery':len(set(exact_ids)&set(pred_ids)), 'k':k,
        'Mean absolute error (bp)':err.mean(),'Maximum absolute error (bp)':err.max(),
        'Top-k mean error (bp)':err.loc[exact_ids].mean(),
        'Spearman absolute ranks':spearmanr(pred.abs(),actual.abs()).statistic},name='Scalar IJ')
    top=valid.loc[exact_ids,['date','IJ deletion bp','exact deletion bp']].copy()
    top['In IJ top k']=top.index.isin(pred_ids)
    return summary,top


def annotated_top_dates(loo, top, problem):
    """Report model quantities alongside selected verified news events."""
    table = top.copy()
    table['Return (%)'] = 100 * np.asarray(problem.z)[loo.loc[top.index, 'scenario'].to_numpy()]
    table['Residual (%)'] = 100 * loo.loc[top.index, 'residual']
    table['Adjusted probability (%)'] = 100 * loo.loc[top.index, 'p']
    events = {
        '2022-10-28': 'Earnings: shares rose',
        '2020-07-31': 'Earnings and stock split announcement: shares rose',
        '2018-11-02': 'Weaker holiday outlook: shares fell',
    } if problem.output_asset == 'AAPL' else {}
    table['Date annotation'] = table.date.dt.strftime('%Y-%m-%d').map(events).fillna('—')
    table['date'] = table.date.dt.strftime('%Y-%m-%d')
    return table.reset_index(drop=True)


def original_influence_comparison(base, k=10):
    """Compare influence without views and with fixed views."""
    q, y = map(np.asarray, (base.problem.q, base.problem.z))
    original = -1e4 * q * (y - q @ y)
    adjusted = -1e4 * base.influence
    top_original = set(pd.Series(abs(original)).nlargest(k).index)
    top_adjusted = set(pd.Series(abs(adjusted)).nlargest(k).index)
    fig, ax = plt.subplots(figsize=(5.8, 5), layout='constrained')
    ax.scatter(original, adjusted, s=9, alpha=.45)
    lo, hi = min(original.min(), adjusted.min()), max(original.max(), adjusted.max())
    ax.plot([lo, hi], [lo, hi], '--', label='Equal influence')
    ax.set(xlabel='Original, no views: deletion prediction (bp)',
           ylabel='Adjusted, fixed views: deletion prediction (bp)',
           title=f'{base.problem.output_asset}: influence with and without views')
    ax.legend(); plt.show()
    return pd.Series({'Top-k overlap':len(top_original & top_adjusted), 'k':k,
        'Absolute-rank Spearman':spearmanr(abs(original), abs(adjusted)).statistic,
        'Mean absolute original (bp)':abs(original).mean(),
        'Mean absolute adjusted (bp)':abs(adjusted).mean(),
        'Maximum absolute original (bp)':abs(original).max(),
        'Maximum absolute adjusted (bp)':abs(adjusted).max()}, name='Influence comparison')


def time_influence(base, repetitions=30):
    """Median warm synchronized runtime, excluding baseline preparation."""
    jax.block_until_ready(influence_scores(base.state, base.problem.z))
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        jax.block_until_ready(influence_scores(base.state, base.problem.z))
        times.append(1000 * (perf_counter() - start))
    return float(np.median(times))


def plot_toy(toy):
    """Closed-form versus first-order multipliers for the scalar fixture."""
    fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
    ax.plot(toy['a3'], toy['lambda exact'], 'o-', label='Exact closed form')
    ax.plot(toy['a3'], toy['lambda IJ'], '--', label='IJ')
    ax.set(xlabel='Third observation weight', ylabel='Multiplier', xscale='log')
    ax.legend()
    plt.show()


def plot_loo(loo,asset):
    valid=loo.loc[loo.status=='validated']; x=valid['IJ deletion bp']; y=valid['exact deletion bp']
    fig,ax=plt.subplots(figsize=(9,3.3),layout='constrained')
    ax.plot(loo.date,loo['IJ deletion bp'],lw=.7); ax.set(title=f'{asset}: influence by date',ylabel='Predicted deletion change (bp)')
    plt.show()
    fig,ax=plt.subplots(figsize=(5.5,5),layout='constrained')
    ax.scatter(x,y,s=9,alpha=.5); lo=min(x.min(),y.min()); hi=max(x.max(),y.max())
    ax.plot([lo,hi],[lo,hi],'--',label='Agreement'); ax.set(xlabel='IJ deletion change (bp)',ylabel='Exact deletion change (bp)'); ax.legend(); plt.show()


def block_experiment(base,length=20):
    """Scan signed/gross influence; exact-check selected windows only."""
    problem,state,I,_,_=base; B,q,m=problem[:3]; n=len(q)
    net=-1e4*np.convolve(I,np.ones(length),mode='valid')
    gross=1e4*np.convolve(np.abs(I),np.ones(length),mode='valid')
    dates=pd.to_datetime(problem.dates)
    scan=pd.DataFrame({'start':dates[:len(net)],'end':dates[length-1:],
                       'net deletion bp':net,'gross influence bp':gross})
    scan['cancellation']=np.divide(gross-np.abs(net),gross,out=np.zeros_like(gross),where=gross>0)
    starts={'largest positive':int(np.argmax(net)),'largest negative':int(np.argmin(net)),
            'March 2020':int(np.searchsorted(dates,pd.Timestamp('2020-03-02'))),'middle window':n//2}
    rows=[]
    for name,j in starts.items():
        if j>=len(scan):
            continue
        a=np.ones(n); a[j:j+length]=0
        status,margin=support_check(B,q,m,a)
        row={'window':name,**scan.iloc[j].to_dict(),'support':status,'LP margin':margin}
        if status=='regular interior':
            try:
                _,pe,_,method,failure=checked_exact(B,q,m,a,state.multipliers,allow_fallback=False)
                mu=float(state.adjusted@problem.z)
                row.update({'exact deletion bp':1e4*(float(pe@problem.z)-mu),
                            'exact method':method})
            except RuntimeError as exc:
                row['numerical failure']=str(exc)
        rows.append(row)
    return scan,pd.DataFrame(rows)


def plot_blocks(scan,blocks,asset):
    fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
    ax.plot(scan.start,scan['net deletion bp'],label='Signed net deletion prediction')
    ax.plot(scan.start,scan['gross influence bp'],alpha=.45,label='Gross absolute influence')
    ax.scatter(blocks.start,blocks['net deletion bp'],s=24,label='Exact-check windows')
    ax.set(ylabel='Return change (bp)',title=f'{asset}: rolling block influence'); ax.legend(); plt.show()


def stress_experiment(panel,base,scan,length=20):
    """Move five historical views along a feasible ray; delete a block and max-mass date."""
    problem=historical_problem(panel,len(base.problem.q),5)
    # Match the historical output used in the original experiment if unconstrained.
    if base.problem.output_asset not in panel.assets[problem.selected]:
        problem=historical_problem(panel,len(base.problem.q),5,output_asset=base.problem.output_asset)
    B,q,m=problem[:3]; X=np.asarray(B); n=len(q); center=X.T@np.asarray(q)
    v=np.asarray(m)-center; v/=np.linalg.norm(v)
    Aeq=np.vstack([np.r_[np.ones(n),0.],np.column_stack([X.T,-v])])
    ray=linprog(np.r_[np.zeros(n),-1.],A_eq=Aeq,b_eq=np.r_[1.,center],bounds=[(0,None)]*(n+1),method='highs')
    if not ray.success or np.max(np.abs(Aeq@ray.x-np.r_[1.,center]))>1e-8:
        raise RuntimeError('Feasible ray LP failed')
    j=int(np.argmax(np.abs(scan['net deletion bp']))); a=np.ones(n); a[j:j+length]=0
    rows=[]; tol=1e-8/float(problem.raw_B.std(axis=0).max())
    for f in [.1,.35,.6,.8,.9,.95,.98,.995]:
        target=jnp.asarray(center+f*ray.x[-1]*v)
        status,margin=support_check(B,q,target,np.ones(n))
        info={'boundary fraction':f,'baseline LP margin':margin,'baseline support':status}
        if status!='regular interior':
            rows.append(info); continue
        try:
            lam,p,_,_,_=checked_exact(B,q,target,np.ones(n),tol=tol,allow_fallback=False)
            state=prepare_ij(lam,B,p); I,_,_=influence_scores(state,problem.z)
            pp=np.asarray(p); info.update({'inverse Simpson':1/np.sum(pp**2),
                'entropy ESS':np.exp(-np.sum(pp[pp>0]*np.log(pp[pp>0])))})
            j_top=int(np.argmax(pp)); a_top=np.ones(n); a_top[j_top]=0
            d=state.centered[j_top]
            h=float(pp[j_top]*(1+d @ cho_solve((state.factor, True), d)))
            for label,aa in [('fixed block',a),('largest mass date',a_top)]:
                support,dm=support_check(B,q,target,aa)
                pred=-1e4*float(I[aa==0].sum())
                row={**info,'deletion':label,'deleted LP margin':dm,'deleted support':support,
                     'deleted baseline mass':pp[aa==0].sum(),'IJ deletion bp':pred}
                if label=='largest mass date':
                    row['weighted leverage']=h
                    if support=='regular interior' and np.isfinite(h) and 1-h>1e-10:
                        row['quadratic deletion bp']=pred/(1-h)
                if support=='regular interior':
                    try:
                        _,pe,_,_,_=checked_exact(B,q,target,aa,lam,tol,allow_fallback=False)
                        change=1e4*float((pe-p)@problem.z)
                        row.update({'exact deletion bp':change,'scalar absolute error bp':abs(pred-change)})
                    except RuntimeError as exc:
                        row['numerical failure']=str(exc)
                rows.append(row)
        except RuntimeError as exc:
            rows.append({**info,'numerical failure':str(exc)})
    return pd.DataFrame(rows)


def largest_mass_table(stress):
    """One row per target, keeping numerical failure distinct from infeasibility."""
    stress = stress.reindex(columns=stress.columns.union([
        'deletion', 'deleted support', 'baseline support', 'exact deletion bp',
        'deleted baseline mass', 'IJ deletion bp'], sort=False))
    rows = stress.loc[stress['deletion'].eq('largest mass date') | stress['deletion'].isna()].copy()
    rows['Outcome'] = rows['deleted support'].fillna(rows['baseline support'])
    failed = rows.get('numerical failure', pd.Series(index=rows.index, dtype=object)).notna()
    rows.loc[failed, 'Outcome'] = 'Numerical failure'
    rows.loc[rows['exact deletion bp'].notna(), 'Outcome'] = 'Validated'
    rows['Boundary (%)'] = 100 * rows['boundary fraction']
    rows['Deleted mass (%)'] = 100 * rows['deleted baseline mass']
    return rows.reindex(columns=['Boundary (%)', 'Deleted mass (%)', 'IJ deletion bp',
        'exact deletion bp', 'Outcome']).rename(columns={
        'IJ deletion bp':'IJ (bp)', 'exact deletion bp':'Exact (bp)'}).reset_index(drop=True)


def plot_stress(stress):
    b=stress.drop_duplicates('boundary fraction')
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    ax.plot(b['boundary fraction'],b['entropy ESS'],'o-',label='Entropy effective scenarios')
    ax.plot(b['boundary fraction'],b['inverse Simpson'],'s-',label='Inverse Simpson')
    ax.set(xlabel='Fraction of feasible ray',ylabel='Effective scenarios'); ax.legend(); plt.show()


def leverage_comparison(loo,k=10):
    """Exploratory finite-deletion correction, not the original derivative."""
    v=loo.loc[loo.status=='validated'].copy()
    if np.any(1-v['weighted leverage']<=1e-10):
        raise ValueError('Correction not defined for a nearly singular deletion')
    exact=v['exact deletion bp']; plain=v['IJ deletion bp']
    corrected=plain/(1-v['weighted leverage']); top=set(exact.abs().nlargest(k).index)
    rows=[]
    for name,pred in [('Scalar IJ',plain),('Quadratic correction',corrected)]:
        err=(pred-exact).abs()
        rows.append({'method':name,'MAE (bp)':err.mean(),'Maximum error (bp)':err.max(),
                     'Top-k recovery':len(top&set(pred.abs().nlargest(k).index))})
    return pd.DataFrame(rows)
