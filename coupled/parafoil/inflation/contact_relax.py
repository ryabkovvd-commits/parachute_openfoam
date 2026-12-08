"""Quasistatic rod equilibrium with a frictionless contact barrier and CCD.

This opt-in solver minimizes the same tension-only rod energy under fixed
nodal forces. It does not assign physical time to optimization iterations.
"""
import time
import numpy as np
from scipy.optimize import line_search
from .constraints import MeanAxisConstraint
from .contact import SelfContact,ContactError


def inflate_contact(mesh,node_force,options,*,tolerance=1e-6,max_steps=8000,
                    attitude_deg=None,gravity=0.,record_every=200,progress=None):
    from .relax import InflationResult,_rod_tensions
    load=np.asarray(node_force,dtype=float).copy()
    if load.shape!=mesh.position.shape or not np.isfinite(load).all():raise ValueError('Invalid contact loads')
    moving=np.flatnonzero(np.isfinite(mesh.mass))
    if np.any(mesh.mass[moving]<=0):raise ValueError('Invalid contact masses')
    weight=np.zeros_like(load);weight[moving,2]=-gravity*mesh.mass[moving]
    external=load+weight
    constraint=MeanAxisConstraint(mesh,attitude_deg)if attitude_deg is not None else None
    reference=mesh.position.copy()
    if constraint is not None:
        reference=constraint.align_initial(reference);constraint.project_state(reference,np.zeros_like(reference))
    i,j=mesh.rods.T;stiffness=mesh.stiffness/mesh.rest_length
    diagonal=np.zeros(len(reference));np.add.at(diagonal,i,stiffness);np.add.at(diagonal,j,stiffness)
    scale=1/np.sqrt(np.maximum(diagonal[moving],1e-12))
    w=np.where(moving<(mesh.rings+1)*mesh.gores,scale,0.)
    def project(y):
        y=y.reshape(-1,3)
        if constraint is None:return y
        mean=(y*w[:,None]).sum(0);mean-=constraint.axis*(mean@constraint.axis)
        return y-w[:,None]*mean/(w@w)
    positive=stiffness[stiffness>0]
    if not len(positive):raise ValueError('Contact equilibrium requires positive rod stiffnesses')
    model=SelfContact(reference,mesh.quads,options,float(np.median(positive)))
    old_excess=np.maximum(np.linalg.norm(reference[j]-reference[i],axis=1)-mesh.rest_length,0.)
    norm_scale=max(float(np.linalg.norm(load[moving],axis=1).mean()),1.)
    history=[];rejected=0;calls=0;wolfe_fallbacks=0;ccd_limited=0;began=time.monotonic()
    def objective(y):
        nonlocal calls
        calls+=1;displacement=scale[:,None]*project(y)
        p=reference.copy();p[moving]+=displacement
        ce,cf,diagnostics=model.energy_force(p)
        delta=p[j]-p[i];length=np.linalg.norm(delta,axis=1)
        excess=np.maximum(length-mesh.rest_length,0.)
        energy=.5*np.sum(stiffness*(excess-old_excess)*(excess+old_excess))-np.sum(external[moving]*displacement)+ce
        pull=delta*np.divide(stiffness*excess,length,out=np.zeros_like(length),where=length>1e-12)[:,None]
        force=external+cf;np.add.at(force,i,pull);np.add.at(force,j,-pull)
        reaction=np.zeros_like(force)
        if constraint is not None:force,reaction=constraint.project_force(force)
        residual=float(np.linalg.norm(force[moving],axis=1).mean()/norm_scale)
        gradient=project(-force[moving]*scale[:,None]).ravel()
        state=dict(position=p,force=force,reaction=reaction,contact_force=cf,
            diagnostics=diagnostics,residual=residual,energy=float(energy))
        return float(energy),gradient,state
    y=np.zeros(3*len(moving));value,gradient,latest=objective(y)
    memory=[]
    status='iteration limit';message=''
    for k in range(1,min(max_steps,options.max_iterations)+1):
        if latest['residual']<tolerance:
            status='force criterion reached';break
        # L-BFGS two-loop recursion in diagonally scaled, constrained variables.
        q=gradient.copy();alphas=[]
        for s,z,rho in reversed(memory):
            alpha=rho*(s@q);alphas.append(alpha);q-=alpha*z
        gamma=(memory[-1][0]@memory[-1][1])/(memory[-1][1]@memory[-1][1])if memory else 1.
        direction=gamma*q
        for (s,z,rho),alpha in zip(memory,reversed(alphas)):
            direction+=s*(alpha-rho*(z@direction))
        direction=-direction
        slope=float(gradient@direction)
        if not np.isfinite(slope)or slope>=0:
            direction=-gradient;memory=[];slope=-float(gradient@gradient)
        displacement=np.zeros_like(reference);displacement[moving]=scale[:,None]*project(direction)
        permitted=model.safe_fraction(latest['position'],displacement)
        ccd_limited+=int(permitted<1.)
        step=1. if permitted>=1. else .9*permitted
        accepted_trial=None
        cache={}
        def evaluate_trial(point):
            key=point.tobytes()
            if key not in cache:
                try:cache[key]=objective(point)
                except ContactError:cache[key]=(np.inf,np.zeros_like(point),None)
            return cache[key]
        if step>1e-16:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='The line search algorithm did not converge')
                alpha,*_=line_search(lambda x:evaluate_trial(x)[0],lambda x:evaluate_trial(x)[1],
                    y,direction,gfk=gradient,old_fval=value,amax=step,c1=1e-4,c2=.9,maxiter=20)
            if alpha is not None:
                trial_y=y+alpha*direction
                trial_value,trial_gradient,trial_state=evaluate_trial(trial_y)
                if trial_state is not None and trial_value<=value+1e-4*alpha*slope:
                    accepted_trial=trial_y,trial_value,trial_gradient,trial_state
        if accepted_trial is None:wolfe_fallbacks+=1
        for _ in range(60):
            if accepted_trial is not None:break
            if step<1e-16:break
            trial_y=y+step*direction
            try:
                trial_value,trial_gradient,trial_state=evaluate_trial(trial_y)
                if np.isfinite(trial_value)and trial_value<=value+1e-4*step*slope:
                    accepted_trial=(trial_y,trial_value,trial_gradient,trial_state);break
            except ContactError:
                pass
            rejected+=1;step*=.5
        if accepted_trial is None:
            status='line search stalled';message='Preserved last valid state; force criterion not satisfied';break
        trial_y,trial_value,trial_gradient,trial_state=accepted_trial
        s=trial_y-y;z=trial_gradient-gradient;curvature=float(s@z)
        if curvature>1e-12*np.linalg.norm(s)*np.linalg.norm(z):
            memory.append((s,z,1./curvature));memory=memory[-30:]
        y,value,gradient,latest=trial_y,trial_value,trial_gradient,trial_state
        history.append((k,latest['residual']))
        if progress is not None and (k%record_every==0 or k==1):
            progress(dict(iteration=k,residual=latest['residual'],seconds=time.monotonic()-began,**latest['diagnostics']))
    if latest['residual']<tolerance:status='force criterion reached'
    p=latest['position'];model.energy_force(p)
    # Endpoint check is independent of the path-distance safeguard.
    from .contact import intersection_pairs
    hits=intersection_pairs(p,model.triangles)
    if len(hits):raise ContactError(f'Final contact surface has {len(hits)} triangle intersections')
    mesh.position=p.copy();tension,direction=_rod_tensions(mesh,p)
    lines=mesh.line_rods;confluence=-(tension[lines,None]*direction[lines]).sum(0)
    confluence+=external[mesh.confluence].sum(0)
    cf=latest['contact_force'];active=latest['diagnostics']['active_features']
    info=dict(enabled=True,model='frictionless logarithmic distance barrier with conservative advancement',
        gap_m=options.gap,activation_band_m=options.band,barrier_stiffness_N_per_m=model.stiffness,
        iterations=len(history),objective_calls=calls,rejected_trials=rejected,seconds=time.monotonic()-began,
        wolfe_fallbacks=wolfe_fallbacks,ccd_limited_steps=ccd_limited,
        status=status,message=message,**latest['diagnostics'],
        contact_resultant_N=cf.sum(0).tolist(),contact_moment_Nm=np.cross(p-p[mesh.confluence[0]],cf).sum(0).tolist(),
        contact_force_norm_sum_N=float(np.linalg.norm(cf,axis=1).sum()),
        final_intersecting_pairs=0,scope='Structural fabric triangles only; no cord contact, friction, physical time or CFD-STL certificate')
    return InflationResult(mesh=mesh,steps=len(history),converged=bool(latest['residual']<tolerance),
        residual=latest['residual'],tension=tension,confluence_load=confluence,pressure_resultant=load.sum(0),
        history=np.asarray(history,dtype=float).reshape(-1,2),other_applied_resultant=weight.sum(0)+latest['reaction'].sum(0),
        constraint_force=latest['reaction'],contact_force=cf,contact_diagnostics=info)
