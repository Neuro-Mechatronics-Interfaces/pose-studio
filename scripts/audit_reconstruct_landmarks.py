"""Read-only XDF landmark audit and separate candidate kinematic export.

Schema: historical mavis-track 863cc76ad5596d97302c4e6e5ac20bf5c0a62080,
handtrack/io/broadcast.py and processing/_smoothing.py. Confirm the actual
recording revision and laterality before interpreting anatomical targets.
No model fitting, clipping, imputation or replacement of prepared data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np

# Historical broadcaster order, not a general-purpose hand or electrode schema.
NAMES = ['thumb_mcp_bend', 'thumb_ip_bend'] + [
    f'{f}_{j}_bend' for f in ('index','middle','ring','pinky') for j in ('mcp','pip','dip')]
TRIPLES = [(1,2,3),(2,3,4)] + [tr for b in (5,9,13,17)
    for tr in ((0,b,b+1),(b,b+1,b+2),(b+1,b+2,b+3))]
BONES = [(0,1),(1,2),(2,3),(3,4)] + [e for b in (5,9,13,17)
    for e in ((0,b),(b,b+1),(b+1,b+2),(b+2,b+3))]
REF = '863cc76ad5596d97302c4e6e5ac20bf5c0a62080'


def timecheck(t):
    t=np.asarray(t,dtype=float)
    if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('timestamps must be finite and strictly increasing')
    return t


def point_mask(lm):
    # Historical tracker can use the all-zero origin as a missing-point sentinel.
    return np.isfinite(lm).all(axis=-1) & np.any(lm!=0,axis=-1)


def reconstruct(lm, eps=1e-8):
    lm=np.asarray(lm,dtype=float)
    if lm.ndim!=3 or lm.shape[1:]!=(21,3): raise ValueError('expected N x 21 x 3 landmarks')
    valid=point_mask(lm); q=np.full((len(lm),len(TRIPLES)),np.nan)
    for i,(a,b,c) in enumerate(TRIPLES):
        u=lm[:,a]-lm[:,b]; v=lm[:,c]-lm[:,b]
        nu=np.linalg.norm(u,axis=1); nv=np.linalg.norm(v,axis=1)
        ok=valid[:,a]&valid[:,b]&valid[:,c]&(nu>eps)&(nv>eps)&np.isfinite(nu)&np.isfinite(nv)
        dot=np.sum((u[ok]/nu[ok,None])*(v[ok]/nv[ok,None]),axis=1)
        q[ok,i]=180.-np.degrees(np.arccos(np.clip(dot,-1,1)))
    return q,valid


def align_masked(t,x,target,max_gap):
    """No extrapolation; require both immediate endpoints finite, except exact hits."""
    t=timecheck(t); target=timecheck(target); x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)!=len(t) or len(t)<2 or max_gap<=0: raise ValueError('invalid interpolation inputs')
    j=np.searchsorted(t,target); a=np.clip(j-1,0,len(t)-1); b=np.clip(j,0,len(t)-1)
    exact=t[b]==target
    inside=(target>=t[0])&(target<=t[-1]); gap=t[b]-t[a]
    bracket=inside & (exact | ((gap>0)&(gap<=max_gap)))
    w=np.divide(target-t[a],gap,out=np.zeros_like(target),where=gap>0)
    y=np.full((len(target),x.shape[1]),np.nan)
    rows=np.flatnonzero(bracket & ~exact)
    y[rows]=(1-w[rows,None])*x[a[rows]]+w[rows,None]*x[b[rows]]
    rows=np.flatnonzero(bracket & exact); y[rows]=x[b[rows]]
    y[~np.isfinite(y)]=np.nan
    return y,bracket


def summary(q):
    finite=np.isfinite(q); count=finite.sum(axis=0)
    return {'rows':len(q),'valid_counts':count.tolist(),
        'any_valid':int(finite.any(axis=1).sum()),'all_valid':int(finite.all(axis=1).sum()),
        'any_above_180':int((q>180).any(axis=1).sum()),
        'any_below_0':int((q<0).any(axis=1).sum()),
        'at_least_10_above_150':int(((q>150).sum(axis=1)>=10).sum()),
        'above_150_by_column':(q>150).sum(axis=0).tolist(),
        'percentiles_1_50_95_99': [np.percentile(q[finite[:,i],i],[1,50,95,99]).tolist() if count[i] else None for i in range(q.shape[1])]}


def bone_audit(lm,valid):
    result=[]
    for a,b in BONES:
        length=np.linalg.norm(lm[:,a]-lm[:,b],axis=1)
        ok=valid[:,a]&valid[:,b]&np.isfinite(length)&(length>1e-8)
        vals=length[ok]; med=float(np.median(vals)) if len(vals) else None
        result.append({'landmarks':[a,b],'valid_count':len(vals),
            'length_p1_p50_p99_stream_units':np.percentile(vals,[1,50,99]).tolist() if len(vals) else None,
            'fraction_outside_0.5_to_1.5_times_recording_median':float(np.mean((vals<.5*med)|(vals>1.5*med))) if len(vals) else None})
    return result


def analyze(t,lm,target,old,max_gap=.1):
    raw,pvalid=reconstruct(lm)
    # Mask entire XYZ triples before interpolation; never bridge an explicitly invalid frame.
    flat=np.where(pvalid[...,None],lm,np.nan).reshape(len(lm),63)
    xyz,bracket=align_masked(t,flat,target,max_gap)
    # Reconstruct on each native frame first; interpolate its bend angles to EMG endpoints.
    q,_=align_masked(t,raw,target,max_gap)
    xyz=xyz.reshape(-1,21,3)
    # Floating arithmetic may produce a few ulps outside the principal angle interval.
    ok=np.isfinite(q); q[ok]=np.clip(q[ok],0,180)
    old_bad=np.any((old>180)|(old<0),axis=1)
    report={'raw_landmark_frames':len(lm),'native_valid_point_counts':pvalid.sum(axis=0).tolist(),
        'target_time_bracket_valid_count':int(bracket.sum()),'raw_recomputed':summary(raw),
        'recorded_angles':summary(old),'recomputed_angles':summary(q),
        'original_out_of_range_rows':int(old_bad.sum()),
        'original_out_of_range_rows_with_all_recomputed_angles':int((old_bad & ok.all(axis=1)).sum()),
        'bone_length_diagnostics':bone_audit(lm,pvalid)}
    return xyz,q,ok,report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',default=os.environ.get('DATA_ROOT')); ap.add_argument('--results-root',default=os.environ.get('RESULTS_ROOT'))
    ap.add_argument('--subject',default='sub-001'); ap.add_argument('--session',default='ses-008'); ap.add_argument('--hand-slot',type=int,choices=(0,1),required=True)
    ap.add_argument('--max-gap',type=float,default=.1); args=ap.parse_args()
    if not args.data_root or not args.results_root: ap.error('provide DATA_ROOT and RESULTS_ROOT or explicit arguments')
    if not np.isfinite(args.max_gap) or args.max_gap<=0: ap.error('max-gap must be finite and positive')
    root=Path(args.data_root).resolve(strict=True); out=Path(args.results_root).resolve()
    if out==root or root in out.parents: ap.error('results must be outside raw Data root')
    stem=f'{args.subject}_{args.session}_run-001'; folder=root/args.subject/args.session
    hits=list(folder.glob(f'{args.subject}_{args.session}_task-emg2hand_run-001_*.xdf'))
    if len(hits)!=1: ap.error(f'expected one matching XDF, found {len(hits)}')
    prepared=out/'processed'/f'{stem}_prepared.npz'; meta=prepared.with_suffix('.json')
    output=out/'processed'/f'{stem}_landmark_candidates_slot{args.hand_slot}.npz'; audit=output.with_suffix('.json')
    if output.exists() or audit.exists(): ap.error('candidate output already exists; preserve it or move it before rerunning')
    m=json.loads(meta.read_text(encoding='utf-8')); recorded_path=Path(m['source']).resolve()
    if recorded_path!=hits[0].resolve(): ap.error('prepared source path does not match selected XDF')
    with np.load(prepared,allow_pickle=False) as d:
        target=timecheck(d['time']); all_old=d['angles']; trial=d['trial_id']; gesture=d['gesture']; orientation=d['orientation']
        if all_old.shape!=(len(target),28): ap.error('historical 28-angle schema mismatch')
        old=all_old[:,args.hand_slot*14:(args.hand_slot+1)*14]
    if not np.isfinite(old).any(): ap.error('selected hand slot has no recorded angles')
    from pose_studio.io import load_xdf_streams,align
    print('Loading landmark and original angle streams (no EMG samples)...',flush=True)
    streams=load_xdf_streams(hits[0],['StereoHandTracker_Landmarks','StereoHandTracker_Angles'])
    t,lm,info=streams['StereoHandTracker_Landmarks']; qt,qa,_=streams['StereoHandTracker_Angles']
    if lm.shape!=(len(t),126) or qa.shape!=(len(qt),28): ap.error('historical stream dimensions mismatch')
    # Cross-check timestamps and source identity against original preparation.
    aligned,gate=align(qt,qa,target,.1); a=aligned[:,args.hand_slot*14:(args.hand_slot+1)*14]
    same_mask=np.array_equal(np.isfinite(old),np.isfinite(a))
    if not gate.all() or not same_mask or not np.allclose(old,a,atol=1e-5,rtol=1e-6,equal_nan=True):
        ap.error('original angle alignment differs from prepared file; investigate clock correction before export')
    lm=np.asarray(lm[:,args.hand_slot*63:(args.hand_slot+1)*63],dtype=float).reshape(-1,21,3)
    print('Auditing native landmarks and reconstructing bend angles...',flush=True)
    xyz,q,valid,report=analyze(t,lm,target,old,args.max_gap)
    if not valid.any(): ap.error('no geometrically valid reconstructed targets')
    report.update(schema_revision=REF,hand_slot=args.hand_slot,laterality='unverified',angle_names=NAMES,
        source=str(hits[0]),prepared=str(prepared),prepared_time_sha256=hashlib.sha256(target.astype('<f8').tobytes()).hexdigest(),
        landmark_time_range=[float(t[0]),float(t[-1])],landmark_nominal_rate=float(info['nominal_srate'][0]),
        landmark_median_interval_s=float(np.median(np.diff(t))),max_gap_s=args.max_gap,original_angle_alignment_verified=True,
        policy='Candidate unsigned bend estimates only. Zero-origin points, nonfinite points, degenerate vectors and timestamp gaps masked. 150-degree flags and median bone length ratios are descriptive, not training filters. No anatomical accuracy or laterality claim.')
    report['by_condition']=[]
    for o in np.unique(orientation):
        for g in np.unique(gesture[orientation==o]):
            sel=(orientation==o)&(gesture==g)
            report['by_condition'].append({'orientation':str(o),'gesture':str(g),'windows':int(sel.sum()),'all_recomputed_valid':int(valid[sel].all(axis=1).sum()),'old_any_above_180':int((old[sel]>180).any(axis=1).sum()),'new_any_above_150':int((q[sel]>150).any(axis=1).sum())})
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,time=target,trial_id=trial,gesture=gesture,orientation=orientation,landmarks=xyz,landmark_valid=np.isfinite(xyz).all(axis=-1),bend_angles_deg=q,bend_valid=valid,bend_above_150=q>150,angle_names=np.array(NAMES))
    audit.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('raw_landmark_frames','target_time_bracket_valid_count','original_out_of_range_rows','original_out_of_range_rows_with_all_recomputed_angles')},indent=2))
    print('Recomputed valid counts:',valid.sum(axis=0).tolist())
    print('All 14 valid:',int(valid.all(axis=1).sum()),'of',len(target))
    print('Recomputed rows with 10+ bends >150:',report['recomputed_angles']['at_least_10_above_150'])
    print('Audit:',audit,'\nCandidates:',output)

if __name__=='__main__': main()
