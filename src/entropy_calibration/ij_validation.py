"""Independent reference checks for the IJ; invoked by the Quarto notebook."""
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.optimize import root, minimize
from scipy.special import softmax, rel_entr
from .dual import posterior_probabilities as adjusted_probabilities, analytical_gradient
from .solvers import custom_newton
from .ij import (TOL, checked_inputs, checked_weights, prepare_ij, full_sensitivity,
                 ij_predict, refit, influence_scores, reweighted_log_original)
from .ij_experiments import support_check

def validate_fit(fit, p, B, m, a, tolerance=TOL):
    p = np.asarray(p)
    assert np.isfinite(p).all() and np.all(p >= 0)
    assert abs(p.sum() - 1) < 1e-12
    assert np.all(p[np.asarray(a) == 0] == 0)
    assert np.linalg.norm(np.asarray(B.T @ p - m), np.inf) <= tolerance * 1.01
    assert np.linalg.norm(np.asarray(fit.gradient), np.inf) <= tolerance * 1.01


def validate_state(state, fit, B):
    H = np.asarray(fit.hessian)
    eig = np.linalg.eigvalsh(H)
    assert np.isfinite(H).all() and eig[0] > 0
    assert np.isfinite(np.asarray(state.factor)).all()
    np.testing.assert_allclose(H, state.centered.T @ (state.adjusted[:,None] * state.centered),
                               atol=1e-11, rtol=1e-9)
    return float(eig[0]), float(eig[-1] / eig[0])

def validate_toy():
    B, q, m = checked_inputs([[0],[1],[2]], [1/3]*3, [10/7])
    log_q = jnp.log(q)
    a0 = jnp.ones(3)
    a = checked_weights([1,1,.5], 3)
    base, p0 = refit(B, log_q, m, a0)
    validate_fit(base, p0, B, m, a0)
    state = prepare_ij(base.multipliers, B, p0)
    validate_state(state, base, B)
    S = full_sensitivity(state)
    np.testing.assert_allclose(base.multipliers, [-np.log(2)], atol=5e-9)
    np.testing.assert_allclose(p0, np.array([1,2,4])/7, atol=5e-9)
    np.testing.assert_allclose(base.hessian, [[26/49]], atol=5e-9)
    np.testing.assert_allclose(-state.centered.T * state.adjusted, [[10/49,6/49,-16/49]], atol=5e-9)
    np.testing.assert_allclose(S, np.array([[-5,-3,8]])/13, atol=5e-9)
    lam_ij, p_ij = ij_predict(state, B, log_q, a)
    exact, p_exact = refit(B, log_q, m, a, initial=base.multipliers)
    validate_fit(exact, p_exact, B, m, a)
    t = (3+np.sqrt(89))/4
    closed_p = np.array([1,t,.5*t*t]); closed_p /= closed_p.sum()
    np.testing.assert_allclose(exact.multipliers, [-np.log(t)], atol=5e-9)
    np.testing.assert_allclose(p_exact, closed_p, atol=5e-9)
    np.testing.assert_allclose(lam_ij, [-np.log(2)-4/13], atol=5e-9)
    t_ij = 2*np.exp(4/13)
    ref_pi = np.array([1,t_ij,.5*t_ij**2]); ref_pi /= ref_pi.sum()
    np.testing.assert_allclose(p_ij, ref_pi, atol=5e-9)
    np.testing.assert_allclose(S @ a0, 0, atol=1e-12)
    np.testing.assert_allclose(lam_ij, base.multipliers+S@(a-a0),atol=1e-12)
    scale_lam,scale_p=ij_predict(state,B,log_q,2*a0)
    np.testing.assert_allclose(scale_lam,base.multipliers,atol=1e-12)
    np.testing.assert_allclose(scale_p,p0,atol=1e-12)
    # Confirm the diagnostic wrapper agrees with the unmodified solver.
    old_lam, old_iter = custom_newton(B, log_q, m, tolerance=TOL, compiled=True)
    np.testing.assert_allclose(old_lam, base.multipliers, atol=1e-12)
    assert old_iter == base.iterations
    table = pd.DataFrame({"Baseline": np.r_[base.multipliers,p0,B.T@p0],
                  "IJ": np.r_[lam_ij,p_ij,B.T@p_ij],
                  "Exact": np.r_[exact.multipliers,p_exact,B.T@p_exact]},
                 index=["lambda","p1","p2","p3","mean"])
    rows = []
    for s in [0.01,0.05,0.1,0.25,0.5,0.75,0.9,0.99,1.,1.01,1.1,1.5,2.]:
        a = jnp.array([1.,1.,s])
        li, pi = ij_predict(state,B,log_q,a)
        t = (3+np.sqrt(9+160*s))/(8*s)
        le = -np.log(t)
        pe = np.array([1,t,s*t*t]); pe /= pe.sum()
        rows.append((s,float(li[0]),le,float(jnp.linalg.norm(pi-pe)),float(jnp.max(jnp.abs(B.T@pi-m)))))
    toy = pd.DataFrame(rows,columns=["a3","lambda IJ","lambda exact","p L2 error","moment residual"])
    return table, toy

def fixture(n,k,seed=42, strength=.35, near_collinear=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n,k))
    if near_collinear:
        X[:,-1] = X[:,0] + 1e-3 * rng.normal(size=n)
    X = (X-X.mean(axis=0))/X.std(axis=0)
    q = softmax(rng.normal(scale=.6,size=n))
    known_lambda = rng.normal(size=k); known_lambda *= strength/np.linalg.norm(known_lambda)
    p = softmax(np.log(q)-X@known_lambda)
    m = X.T@p
    return (*checked_inputs(X,q,m), known_lambda)




def validate_multivariate():
    Bm,qm,mm,known = fixture(30,3)
    lqm = jnp.log(qm); am = jnp.ones(len(qm))
    fm,pm = refit(Bm,lqm,mm,am)
    validate_fit(fm,pm,Bm,mm,am)
    sm = prepare_ij(fm.multipliers,Bm,pm)
    eigmin, cond = validate_state(sm,fm,Bm)
    np.testing.assert_allclose(fm.multipliers,known,atol=5e-9)

    # Differentiate the original normalized gradient; do not differentiate the solver loop.
    def G(lam,a):
        return analytical_gradient(lam,Bm,reweighted_log_original(lqm,a),mm)
    H_ad,C_ad = jax.jacfwd(G,argnums=(0,1))(fm.multipliers,am)
    C_m = -sm.centered.T * sm.adjusted
    S_m = full_sensitivity(sm)
    S_ad = jnp.linalg.solve(H_ad,-C_ad)
    np.testing.assert_allclose(fm.hessian,H_ad,atol=1e-11,rtol=1e-9)
    np.testing.assert_allclose(C_m,C_ad,atol=1e-11,rtol=1e-9)
    np.testing.assert_allclose(S_m,S_ad,atol=1e-11,rtol=1e-9)
    np.testing.assert_allclose(fm.hessian@S_m + C_m,0,atol=1e-12)
    np.testing.assert_allclose(S_m@am,0,atol=1e-12)

    # Independent SciPy root reference: NumPy/SciPy softmax and no supplied Jacobian.
    X_ref = np.asarray(Bm); qn = np.asarray(qm); mn = np.asarray(mm)

    def independent_refit(a):
        a = np.asarray(a)
        active = a > 0
        def probs(lam):
            p = np.zeros(len(a)); p[active] = softmax(np.log(qn[active]*a[active])-X_ref[active]@lam)
            return p
        result = root(lambda l: mn-X_ref.T@probs(l), np.asarray(fm.multipliers), tol=1e-11)
        if np.linalg.norm(result.fun,np.inf) > 1e-10:
            raise RuntimeError(result.message)
        return result.x, probs(result.x)

    # Verify every sensitivity column by central difference of independent exact fits.
    eps = 1e-4
    S_fd = np.column_stack([(independent_refit(np.ones(len(qn))+eps*v)[0]
                            - independent_refit(np.ones(len(qn))-eps*v)[0])/(2*eps)
                           for v in np.eye(len(qn))])
    np.testing.assert_allclose(S_m,S_fd,atol=2e-8,rtol=2e-6)


    # Independent primal reference on a nonuniform reweighted original distribution (positive support).
    a_test = np.ones(len(qn)); a_test[[0,3,5]] = [.6,1.4,.8]
    qa = a_test*qn; qa /= qa.sum()
    Aeq = np.vstack([np.ones(len(qn)),X_ref.T]); beq = np.r_[1.,mn]
    primal = minimize(lambda p: np.sum(rel_entr(p,qa)), qa,
        jac=lambda p: np.log(p/qa)+1,
        bounds=[(1e-12,1.)]*len(qn),
        constraints={"type":"eq","fun":lambda p:Aeq@p-beq,"jac":lambda p:Aeq},
        method="SLSQP",options={"ftol":1e-13,"maxiter":1000})
    assert primal.success, primal.message
    f_exact,p_ex = refit(Bm,lqm,mm,jnp.asarray(a_test),initial=fm.multipliers)
    validate_fit(f_exact,p_ex,Bm,mm,a_test)
    np.testing.assert_allclose(Aeq@primal.x,beq,atol=1e-9)
    np.testing.assert_allclose(p_ex,primal.x,atol=2e-6)
    kl_dual = float(np.sum(rel_entr(np.asarray(p_ex),qa)))
    assert abs(kl_dual-primal.fun)<1e-9
    # Reduced dual minimum = negative primal KL at exact calibration.
    assert abs(kl_dual + float(f_exact.objective)) < 2e-9

    z_test = jnp.asarray(np.random.default_rng(43).normal(size=len(qm)))
    I_test, e_test, gamma_test = influence_scores(sm,z_test)
    # AD of the output, combined with independently checked multiplier sensitivities.
    def T(lam,a):
        return adjusted_probabilities(lam,Bm,reweighted_log_original(lqm,a)) @ z_test
    T_lam,T_a = jax.grad(T,argnums=(0,1))(fm.multipliers,am)
    np.testing.assert_allclose(I_test,T_a+T_lam@S_ad,atol=1e-11)
    # Differentiate independently refitted output, not the multiplier formula.
    I_fd=np.array([(independent_refit(np.ones(len(qn))+eps*v)[1]@z_test
                    -independent_refit(np.ones(len(qn))-eps*v)[1]@z_test)/(2*eps)
                   for v in np.eye(len(qn))])
    np.testing.assert_allclose(I_test,I_fd,atol=2e-8,rtol=2e-6)
    # Independent weighted least-squares fit including intercept.
    A=np.column_stack([np.ones(len(qn)),X_ref]); sqrt_p=np.sqrt(np.asarray(pm))
    beta=np.linalg.lstsq(sqrt_p[:,None]*A,sqrt_p*np.asarray(z_test),rcond=None)[0]
    np.testing.assert_allclose(I_test,pm*(z_test-A@beta),atol=1e-12)
    np.testing.assert_allclose(I_test.sum(),0,atol=1e-12)
    np.testing.assert_allclose(Bm.T@I_test,0,atol=1e-12)
    np.testing.assert_allclose(influence_scores(sm,Bm[:,0])[0],0,atol=1e-12)
    return pd.Series({"H/C/S vs AD": "passed", "Multiplier max FD error": float(np.max(np.abs(S_fd-S_m))),
                      "Scalar max FD error": float(np.max(np.abs(I_test-I_fd))),
                      "Primal max probability error": float(np.max(np.abs(p_ex-primal.x))),
                      "Primal KL error": abs(kl_dual-primal.fun), "Hessian condition": cond,
                      "Independent WLS and invariants": "passed"}, name="Validation")


def validate_support():
    B, q, m = checked_inputs([[0],[1],[2]], [1/3]*3, [10/7])
    status, _ = support_check(B,q,m,[1,1,0]); assert status=="infeasible"
    Br = np.column_stack([np.asarray(B)[:,0],2*np.asarray(B)[:,0]])
    rank_status, _ = support_check(Br,q,[10/7,20/7],[1,1,1]); assert rank_status=="rank deficient"
    Bm,qm,mm,_ = fixture(30,3)
    a = np.ones(len(qm)); a[0]=0
    feasible, _ = support_check(Bm,qm,mm,a); assert feasible=="regular interior"
    base,p = refit(Bm,jnp.log(qm),mm,jnp.ones(len(qm)))
    exact,pe = refit(Bm,jnp.log(qm),mm,a,initial=base.multipliers)
    validate_fit(exact,pe,Bm,mm,a)
    _,pi = ij_predict(prepare_ij(base.multipliers,Bm,p),Bm,jnp.log(qm),a)
    assert float(pi[0])==0 and abs(float(pi.sum())-1)<1e-12
    return pd.Series({"Toy deletion":status,"Redundant features":rank_status,"Regular deletion":feasible,"Plug-in L2 error":float(jnp.linalg.norm(pi-pe))},name="Support checks")
