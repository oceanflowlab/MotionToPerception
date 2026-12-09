"""Train-only reward calibration statistics and structural feature probes.

NumPy only. No fabricated evaluator values: model-dependent observations require
real caller-supplied callbacks; representation identity is reported separately.
"""
import hashlib
import re
import numpy as np

FEATURE_SLICES={"renderer_visible":[0,67],"rotation_6d":[67,193],
                "local_velocity":[193,259],"foot_contacts":[259,263],"fid_encoder_input":[0,259]}
VARIANTS=("original","temporal_shuffle","static","jitter","doubled_roottravel")


def as_numpy(value):
    if hasattr(value,"detach"):
        value=value.detach().cpu().numpy()
    return np.asarray(value)


def sha_array(value):
    array=np.ascontiguousarray(as_numpy(value))
    return hashlib.sha256(array.tobytes()).hexdigest()


def same_context_variants(joints,seed,jitter_std=.02):
    joints=np.asarray(joints)
    if joints.ndim!=3 or joints.shape[1:]!=(22,3) or len(joints)<2 or not np.isfinite(joints).all():
        raise ValueError("Expected finite motion [frames>=2,22,3]")
    if not np.issubdtype(joints.dtype,np.floating):raise ValueError("Motion must have floating dtype")
    if not np.isfinite(jitter_std) or jitter_std<0:
        raise ValueError("Invalid jitter standard deviation")
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(joints))
    if np.array_equal(order,np.arange(len(joints))):order=np.roll(order,1)
    noise=rng.normal(0,jitter_std,joints.shape);noise[:,0]=0
    doubled=joints.copy()
    displacement=joints[:,0]-joints[0,0]
    doubled[...,[0,2]]+=displacement[:,None,[0,2]]
    variants={"original":joints.copy(),"temporal_shuffle":joints[order].copy(),
        "static":np.repeat(joints[len(joints)//2:len(joints)//2+1],len(joints),axis=0),
        "jitter":(joints+noise).astype(joints.dtype),"doubled_roottravel":doubled}
    return variants,{"seed":int(seed),"shuffle_order":order.tolist(),"static_frame":len(joints)//2,
        "jitter_std_m":float(jitter_std),"jitter_root_trajectory_preserved":True,
        "doubled_roottravel":"double horizontal root displacement; preserve relative pose/root height",
        "expectation_caution":"Static and faster travel are controls, not universally unnatural motions."}


def video_sampling_indices(frames,fps=20.,video_fps=2.):
    if frames<1 or not 0<video_fps<=fps:raise ValueError("Invalid frames/fps")
    return np.unique(np.clip(np.rint(np.arange(0,frames,fps/video_fps)).astype(int),0,frames-1))


def native_padded_frames(frames):
    if frames<1:raise ValueError("Empty prior observation")
    return ((int(frames)-1+3)//4)*4+1


def scene_statistics(rgb):
    rgb=np.asarray(rgb)
    if rgb.ndim!=4 or rgb.shape[-1]!=3:raise ValueError("Expected RGB [T,H,W,3]")
    pixels=np.rint(rgb*255).astype(np.int16) if np.issubdtype(rgb.dtype,np.floating) else rgb.astype(np.int16)
    background=np.all(np.abs(pixels-[238,239,241])<=2,-1)
    floor=np.all(np.abs(pixels-[207,207,207])<=2,-1)
    fractions=(~(background|floor)).mean(axis=(1,2))
    return {"body_pixel_fraction_mean":float(fractions.mean()),"body_pixel_fraction_by_frame":fractions.tolist(),
        "background_pixel_fraction":float(background.mean()),"floor_pixel_fraction":float(floor.mean()),
        "interpretation":"RGB area fractions, not measured latent-loss attribution"}


def blank_scene_like(rgb,ground_y):
    rgb=np.asarray(rgb);out=np.empty_like(rgb)
    colors=np.asarray([[238,239,241],[207,207,207]],dtype=rgb.dtype)
    if np.issubdtype(rgb.dtype,np.floating):colors=colors/255
    out[:]=colors[0];out[:,int(np.clip(rgb.shape[1]*ground_y,0,rgb.shape[1])):]=colors[1]
    return out


def relative_compatibility(conditioned,unconditioned,epsilon=1e-8):
    c,u=np.float32(conditioned),np.float32(unconditioned)
    if not np.isfinite([c,u]).all() or min(c,u)<0:raise ValueError("Invalid denoising losses")
    return float(np.float32((u-c)/max(u,np.float32(epsilon))))


def metric_summary(values):
    values=np.asarray(values,float)
    if not len(values) or not np.isfinite(values).all():raise ValueError("Expected finite observed values")
    mean=float(values.mean());std=float(values.std(ddof=1)) if len(values)>1 else None
    return {"count":len(values),"mean":mean,"sample_std":std,"median":float(np.median(values)),
        "iqr":float(np.quantile(values,.75)-np.quantile(values,.25)),"positive_fraction":float((values>0).mean()),
        "margin_snr":None if std is None or std==0 else abs(mean)/std}


def pearson(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return None if len(a)<2 or a.std()==0 or b.std()==0 else float(np.corrcoef(a,b)[0,1])


def summarize_prior_records(records):
    """Paired margins and repetition stability; never interpret as trained FID."""
    by_context={}
    for row in records:by_context.setdefault(row["context_id"],[]).append(row)
    results={"scope":"train_only_same_context_prior_diagnostic","contexts":{},"aggregate_pairs":{},
        "auxiliary":{"status":"not_evaluated","reason":"Prior-only calibration, not a four-reward score"}}
    aggregate={}
    for context,rows in by_context.items():
        lookup={(row["variant"],row["caption_role"],row["probe_seed"]):row for row in rows}
        if len(lookup)!=len(rows):raise ValueError("Duplicate same-context condition/probe record")
        seeds=sorted({row["probe_seed"] for row in rows});variants=sorted({row["variant"] for row in rows})
        pairs={}
        for variant in variants:
            if variant=="original":continue
            for key in ("naturalness","text_compatibility","prior_score"):
                margins=[lookup[("original","matched",seed)][key]-lookup[(variant,"matched",seed)][key]
                    for seed in seeds if ("original","matched",seed) in lookup and (variant,"matched",seed) in lookup]
                if margins:
                    pairs[variant+":"+key]=metric_summary(margins)
                    aggregate.setdefault(variant+":"+key,[]).append(float(np.mean(margins)))
        text_margins=[];uncond_repeat=[]
        for seed in seeds:
            matched=lookup.get(("original","matched",seed));wrong=lookup.get(("original","wrong",seed))
            if matched is not None and wrong is not None:
                text_margins.append(matched["text_compatibility"]-wrong["text_compatibility"])
                uncond_repeat.append(abs(matched["unconditioned_loss"]-wrong["unconditioned_loss"]))
        if text_margins:
            pairs["matched_minus_wrong_text"]=metric_summary(text_margins)
            aggregate.setdefault("matched_minus_wrong_text",[]).append(float(np.mean(text_margins)))
        orders={str(seed):sorted([row["variant"] for row in rows if row["probe_seed"]==seed and row["caption_role"]=="matched"],
            key=lambda variant:-lookup[(variant,"matched",seed)]["prior_score"]) for seed in seeds}
        agreements=[]
        common=[v for v in variants if all((v,"matched",seed) in lookup for seed in seeds)]
        for i in range(len(seeds)):
            for j in range(i):
                signs=[]
                for a in range(len(common)):
                    for b in range(a):
                        left,right=common[a],common[b]
                        first=np.sign(lookup[(left,"matched",seeds[i])]["prior_score"]-lookup[(right,"matched",seeds[i])]["prior_score"])
                        second=np.sign(lookup[(left,"matched",seeds[j])]["prior_score"]-lookup[(right,"matched",seeds[j])]["prior_score"])
                        signs.append(first==second)
                if signs:agreements.append(float(np.mean(signs)))
        condition_summaries={variant:{key:metric_summary([row[key] for row in rows
            if row["variant"]==variant and row["caption_role"]=="matched"])
            for key in ("naturalness","text_compatibility","prior_score")}
            for variant in variants if any(row["variant"]==variant and row["caption_role"]=="matched" for row in rows)}
        metric_orders={key:{str(seed):sorted(common,key=lambda variant:-lookup[(variant,"matched",seed)][key])
            for seed in seeds} for key in ("naturalness","text_compatibility")}
        results["contexts"][context]={"paired_margins":pairs,"rankings_by_probe_seed":orders,
            "condition_repeat_statistics":condition_summaries,"component_rankings_by_probe_seed":metric_orders,
            "mean_pair_order_agreement_across_repeats":float(np.mean(agreements)) if agreements else None,
            "same_video_unconditional_loss_max_repeat_difference":max(uncond_repeat) if uncond_repeat else None}
    results["aggregate_pairs"]={key:metric_summary(values) for key,values in aggregate.items()}
    originals=[row for row in records if row["variant"]=="original" and row["caption_role"]=="matched"]
    # Aggregate repeats before descriptive cross-context correlations. Repeats
    # share length/body fraction and are not independent motion observations.
    context_means=[]
    for context in sorted(by_context):
        selected=[row for row in originals if row["context_id"]==context]
        if selected:context_means.append({key:float(np.mean([row[key] for row in selected]))
            for key in ("frames","prior_frames","body_pixel_fraction","naturalness","text_compatibility","prior_score")})
    results["descriptive_associations_not_causal"]={
        name:{key:pearson([row[name] for row in context_means],[row[key] for row in context_means])
              for key in ("naturalness","text_compatibility","prior_score")}
        for name in ("frames","prior_frames","body_pixel_fraction")}
    return results


def feature_blindness_probe(features,seed=17,perturbation_std=.1,recover_joints=None,render_joints=None,observers=None):
    features=np.asarray(features)
    if features.ndim!=2 or features.shape[1]!=263 or not np.isfinite(features).all():
        raise ValueError("Expected finite unnormalized HumanML features [T,263]")
    if not np.issubdtype(features.dtype,np.floating):raise ValueError("Features must have floating dtype")
    if not np.isfinite(perturbation_std) or perturbation_std<=0:raise ValueError("Perturbation must be positive")
    altered=features.copy();altered[:,67:259]+=np.random.default_rng(seed).normal(0,perturbation_std,(len(features),192)).astype(features.dtype)
    report={"feature_slices":FEATURE_SLICES,"seed":int(seed),"perturbation_std":float(perturbation_std),
        "renderer_input_first67_bitwise_identical":bool(np.array_equal(features[:,:67],altered[:,:67])),
        "fid_encoder_input_first259_changed":not bool(np.array_equal(features[:,:259],altered[:,:259])),
        "foot_contact_channels_unchanged":bool(np.array_equal(features[:,259:],altered[:,259:])),
        "original_sha256":sha_array(features),"counterfactual_sha256":sha_array(altered),
        "limitations":"Feature-space counterfactual; not proof that the frozen VAE/policy has an independently reachable latent nullspace.",
        "joints":{"status":"not_measured"},"rgb":{"status":"not_measured"},"model_observations":{}}
    if recover_joints is not None:
        original,mutated=as_numpy(recover_joints(features.copy())),as_numpy(recover_joints(altered.copy()))
        report["joints"]={"status":"measured","bitwise_identical":bool(np.array_equal(original,mutated)),
            "maximum_absolute_difference":float(np.max(np.abs(original-mutated)))}
        if render_joints is not None:
            before,after=as_numpy(render_joints(original)),as_numpy(render_joints(mutated))
            report["rgb"]={"status":"measured","bitwise_identical":bool(np.array_equal(before,after)),
                "maximum_absolute_difference":float(np.max(np.abs(before-after)))}
    for name,observer in (observers or {}).items():
        before,after=as_numpy(observer(features.copy())),as_numpy(observer(altered.copy()))
        if before.shape!=after.shape or not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("Invalid actual observer outputs: "+name)
        difference=before.astype(float)-after.astype(float)
        report["model_observations"][name]={"status":"measured_callback_output","shape":list(before.shape),
            "l2_difference":float(np.linalg.norm(difference)),"maximum_absolute_difference":float(np.abs(difference).max())}
    return report


def choose_wrong_caption(caption,candidates):
    """A declared lexical candidate, never a claimed human-adjudicated negative."""
    words=lambda text:set(re.findall(r"[a-z]+",text.lower()))-{"a","the","person","man","is","and","to","of","with","in"}
    source=words(caption)
    possible=[(len(source&words(other))/max(1,len(source|words(other))),abs(len(other.split())-len(caption.split())),other)
              for other in candidates if other!=caption]
    if not possible:raise ValueError("Need distinct training captions for wrong-text controls")
    return min(possible)[2]


def score_prior_trial_grid(client,video,prompt,probe_seed,timesteps,noise_samples=1,
                           naturalness_weight=1.,text_weight=.5,relative_epsilon=1e-8):
    """Observe a grid through the existing client, retaining every native loss.

    Splitting the explicit grid allows per-k diagnostics without changing the
    scorer. Seeds follow its original k-major ``seed + trial_index`` rule.
    Same-shape comparisons must use this identical grid/seed. This synchronous
    helper temporarily changes only client request options and restores them.
    """
    import copy
    if not timesteps or len(set(timesteps))!=len(timesteps):
        raise ValueError("Need a nonempty unique explicit timestep grid")
    if any(isinstance(k,bool) or not isinstance(k,(int,np.integer)) or k<0 for k in timesteps):
        raise ValueError("Timesteps must be nonnegative integers")
    if noise_samples<1 or not isinstance(noise_samples,int):raise ValueError("Invalid noise sample count")
    if len(video.shape)!=5 or video.shape[0]!=1:raise ValueError("Expected one prior video [1,C,T,H,W]")
    previous_grid,previous_count=client.timesteps,client.num_noise_samples
    trials=[]
    try:
        client.num_noise_samples=1
        for k in timesteps:
            client.timesteps=[int(k)]
            for _ in range(noise_samples):
                noise_seed=int(probe_seed)+len(trials)
                conditioned,unconditioned=client.score_with_prompts(video,[prompt],reference_prompts="",
                    noise_seed=noise_seed,timestep_seed=int(probe_seed))
                c,u=as_numpy(conditioned).reshape(-1),as_numpy(unconditioned).reshape(-1)
                if c.shape!=(1,) or u.shape!=(1,) or not np.isfinite(np.r_[c,u]).all() or min(c[0],u[0])<0:
                    raise ValueError("Scorer returned invalid actual losses")
                c,u=np.float32(c[0]),np.float32(u[0])
                trials.append({"timestep":int(k),"noise_seed":noise_seed,"timestep_seed":int(probe_seed),
                    "conditioned_loss":float(c),"unconditioned_loss":float(u),
                    "naturalness":float(-u),"text_compatibility":relative_compatibility(c,u,relative_epsilon),
                    "native_metadata":copy.deepcopy(getattr(client,"last_score_metadata",{}))})
    finally:
        client.timesteps,client.num_noise_samples=previous_grid,previous_count
    return {"probe_seed":int(probe_seed),**aggregate_prior_trials(trials,naturalness_weight,text_weight,relative_epsilon),
        "trials":trials,"aggregation":"float32 mean losses, then Eq.5 ratio; not mean of per-k ratios",
        "auxiliary":{"temporal":None,"contact":None,"status":"not_evaluated"},"four_reward_total":None}


def aggregate_prior_trials(trials,naturalness_weight=1.,text_weight=.5,relative_epsilon=1e-8):
    if not trials:raise ValueError("Need observed prior trials")
    conditioned_sum=np.float32(0);unconditioned_sum=np.float32(0)
    for row in trials:
        conditioned_sum+=np.float32(row['conditioned_loss'])
        unconditioned_sum+=np.float32(row['unconditioned_loss'])
    c,u=conditioned_sum/np.float32(len(trials)),unconditioned_sum/np.float32(len(trials))
    text=relative_compatibility(c,u,relative_epsilon)
    return {"conditioned_loss":float(c),"unconditioned_loss":float(u),
        "naturalness":float(-u),"text_compatibility":text,
        "prior_score":float(np.float32(naturalness_weight)*(-u)+np.float32(text_weight)*np.float32(text))}
