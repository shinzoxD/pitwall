"""Build a self-contained interactive report from saved development evidence.

No model is loaded, fitted or scored. Inputs are validation predictions and
declared simulator development summaries. Plotly JavaScript is embedded offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def build_report(root: str | Path, destination: str | Path) -> dict:
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new report destination to preserve the earlier evidence")
    inputs = {}
    def read(relative):
        path = root / relative
        inputs[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text(encoding="utf-8")) if path.suffix==".json" else pd.read_parquet(path)
    family = "artifacts/boosting/quality-v2-family-v1"
    native = read(f"{family}/runs/depth6-mae-s17/validation_predictions.parquet")
    native_meta = read(f"{family}/runs/depth6-mae-s17/metrics.json")
    blend = read("artifacts/ensemble/quality-v2-tree73-neural256-mae17/predictions.parquet")
    blend = blend.loc[blend.split.eq("validation")]
    point = native.merge(blend[["row_id","target_lap_time","prediction"]],on="row_id",how="outer",
        suffixes=("","_blend"),validate="one_to_one",indicator=True)
    if not point._merge.eq("both").all() or not np.array_equal(point.target_lap_time,point.target_lap_time_blend):
        raise ValueError("Point report inputs have different validation targets")
    data_relative="artifacts/datasets/quality-v2/laps.parquet"
    data=root/data_relative
    inputs[data_relative]=hashlib.sha256(data.read_bytes()).hexdigest()
    if inputs[data_relative]!=native_meta["dataset_sha256"]:
        raise ValueError("Report corpus differs from selected model")
    catalog=pd.read_parquet(data,columns=["session_key","session_date","circuit_short_name"])
    labels=catalog.groupby("session_key").first()
    labels["label"]=pd.to_datetime(labels.session_date,utc=True).dt.strftime("%d %b %Y")+" · "+labels.circuit_short_name
    point["race"]=point.session_key.map(labels.label)
    series=[("Native CatBoost", "prediction", "#ff6655"),("Tree + neural", "prediction_blend", "#65bfff"),
            ("Last clean lap", "prior_clean_last", "#c5ccd7")]
    figures={}
    def finish(fig,title,ylabel,xlabel=""):
        fig.update_layout(template="plotly_dark",title={"text":title,"x":.02,"y":.99,"xanchor":"left","yanchor":"top","font":{"size":17}},paper_bgcolor="#161d27",plot_bgcolor="#161d27",
            font={"family":"Segoe UI, Arial, sans-serif","size":13,"color":"#e0e7ef"},
            margin={"l":60,"r":25,"t":120,"b":90},legend={"orientation":"h","y":1.05,"yanchor":"bottom"},height=500,
            yaxis_title=ylabel,xaxis_title=xlabel,hovermode="x unified")
        return json.loads(fig.to_json())
    race_fig=go.Figure()
    for name,column,color in series:
        values=point.assign(error=(point[column]-point.target_lap_time).abs()).groupby("race",sort=False).error.mean()
        race_fig.add_bar(name=name,x=values.index.to_list(),y=values.to_list(),marker_color=color)
    race_fig.update_layout(barmode="group")
    figures["race"]=finish(race_fig,"Race-level validation error","MAE (seconds)")
    distribution=go.Figure();buttons=[]
    groups=[("All validation races",point)]+[(name,part) for name,part in point.groupby("race",sort=False)]
    for group_index,(group_name,part) in enumerate(groups):
        for name,column,color in series:
            errors=np.sort(np.abs(part[column]-part.target_lap_time).to_numpy(float))
            distribution.add_scatter(name=name,x=np.maximum(errors,.0001),y=np.arange(1,len(errors)+1)/len(errors),
                mode="lines",line={"color":color,"width":2},visible=group_index==0,
                hovertemplate="%{x:.4f} s or less: %{y:.1%}<extra>"+name+"</extra>")
        mask=[False]*(len(groups)*len(series))
        mask[group_index*3:group_index*3+3]=[True]*3
        buttons.append({"label":group_name,"method":"update","args":[{"visible":mask}]})
    distribution.update_layout(updatemenus=[{"buttons":buttons,"x":0,"y":1.47,"xanchor":"left","yanchor":"top"}])
    distribution.update_xaxes(type="log")
    figures["distribution"]=finish(distribution,"Typical errors and the tail","Fraction of targets","Absolute error (log seconds; display floor 0.0001 s)")
    figures["distribution"]["layout"].update(height=560,margin={"l":60,"r":25,"t":180,"b":90})
    native_feed=read(f"{family}/development/feed_report.json")
    blend_feed=read("artifacts/robustness/quality-v2-ensemble-feed-delay/report.json")
    if native_feed["common_supported_targets"]!=blend_feed["common_supported_targets"]:
        raise ValueError("Feed report cohorts differ")
    feed=go.Figure()
    for name,report,key,color in [("Native CatBoost",native_feed,"model","#ff6655"),
            ("Tree + neural",blend_feed,"model","#65bfff"),("Last clean lap",native_feed,"last_clean","#c5ccd7")]:
        feed.add_scatter(name=name,x=[r["additional_lap_delay_s"] for r in report["delays"]],
            y=[r["common_targets"][key]["mae_s"] for r in report["delays"]],mode="lines+markers",line={"color":color})
    figures["feed"]=finish(feed,"Delayed lap publications","MAE (seconds)","Additional lap-result publication delay (seconds)")
    matched=read("artifacts/direct_horizon/quality-v2-matched-ensemble-recursive/report.json")
    baseline=read("artifacts/direct_horizon/quality-v2-matched-ensemble-recursive/parity_and_coverage_audit.json")
    recursive=read("artifacts/rollout/quality-v2-native-s17-development/report.json")
    horizons=[1,3,5,10];multi=go.Figure()
    for name,values,color in [
        ("Direct tree",[matched["horizons"][str(h)]["direct_cumulative_mae_s"] for h in horizons],"#ffd177"),
        ("Recursive native",[recursive["horizons"][str(h)]["cumulative_error_s_mae"] for h in horizons],"#ff6655"),
        ("Recursive blend",[matched["horizons"][str(h)]["recursive_cumulative_mae_s"] for h in horizons],"#65bfff"),
        ("Last clean lap",[baseline["coverage"][str(h)]["true_last_clean_cumulative_mae_s"] for h in horizons],"#c5ccd7")]:
        multi.add_scatter(name=name,x=horizons,y=values,mode="lines+markers",line={"color":color})
    for h in horizons:
        if recursive["horizons"][str(h)]["windows"]!=matched["horizons"][str(h)]["windows"]:
            raise ValueError("Recursive and direct matched-window counts differ")
    figures["horizons"]=finish(multi,"Matched continuation windows","Cumulative-time MAE (seconds)","Numbered-lap horizon")
    family_summary=read("artifacts/strategy/ppo-controlled-v2/development/family_summary.json")
    strategy=go.Figure();regimes=list(dict.fromkeys(row["regime"] for row in family_summary))
    for family_name,color,label in [("causal_search","#82d8b0","Causal planner"),("PPO","#ff6655","PPO (3 seeds)"),
            ("distilled","#ffd177","Student (2 seeds)"),("DQN","#65bfff","DQN (3 seeds)"),("fixed_42pct","#798596","Fixed stop")]:
        rows=[next(row for row in family_summary if row["family"]==family_name and row["regime"]==regime) for regime in regimes]
        means=np.asarray([row["mean_regret_s"] for row in rows]);low=np.asarray([row["training_seed_range_mean_regret_s"][0] for row in rows]);high=np.asarray([row["training_seed_range_mean_regret_s"][1] for row in rows])
        strategy.add_bar(name=label,x=[r.replace("_"," ") for r in regimes],y=means,marker_color=color,
            error_y={"type":"data","symmetric":False,"array":high-means,"arrayminus":means-low})
    strategy.update_layout(barmode="group")
    figures["strategy"]=finish(strategy,"Controlled strategy robustness","Time above clairvoyant reference (seconds)")
    latency=read(f"{family}/development/public_api_latency.json")
    latency_fig=go.Figure()
    for name,color,label in [("native","#ff6655","Native CatBoost"),("ensemble","#65bfff","Tree + neural")]:
        rows=[row for row in latency["cases"] if row["model"]==name]
        latency_fig.add_bar(name=label,x=[f"Case {i+1}" for i in range(len(rows))],y=[row["p50_ms"] for row in rows],marker_color=color)
    latency_fig.update_layout(barmode="group")
    figures["latency"]=finish(latency_fig,"Complete prediction latency","Median milliseconds per request")
    generated=datetime.now(timezone.utc).isoformat()
    payload=json.dumps(figures,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    body="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Pitwall Bench · Development evidence</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0d131c;color:#e9eef5;font:15px/1.6 'Segoe UI',Arial,sans-serif}main{max-width:1280px;margin:auto;padding:44px 28px 60px}.eyebrow{font-size:12px;letter-spacing:3px;color:#ff897d;font-weight:700}h1{font-size:clamp(30px,5vw,53px);line-height:1.15;margin:14px 0}h2{font-size:24px}p{max-width:950px;color:#b6c2d1}a{color:#89caff}small{color:#a4b1c1}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}.card,.panel{background:#161d27;border:1px solid #293342;border-radius:12px;padding:20px}.value{font-size:30px;font-weight:700;letter-spacing:-1px}.label{color:#aebaca;font-size:12px}.card:last-child .value{font-size:24px;color:#ffd177}.boundary{padding:17px 20px;border-left:3px solid #ff6655;background:#19202c;margin:26px 0;color:#c7d0dd}.flow{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:24px 0}.node{padding:10px 17px;border:1px solid #384454;border-radius:8px;background:#111923}.arrow{color:#ff897d}nav{display:flex;gap:8px;flex-wrap:wrap;margin:30px 0 22px}button{border:1px solid #344255;color:#dce6f3;background:#17202c;padding:10px 19px;border-radius:7px;font:inherit;cursor:pointer}button.active{background:#b83e33;border-color:#ff7768;color:white}.tab[hidden]{display:none}.panel{margin:18px 0;padding:12px}.note{padding:0 14px 12px;font-size:13px;color:#aebaca}code,pre{font-family:Consolas,monospace}pre{background:#101721;border:1px solid #303d50;border-radius:8px;padding:18px;overflow:auto;color:#d3e6fa}ul{padding-left:24px}li{margin:12px 0;color:#becbdb}footer{border-top:1px solid #273445;margin-top:38px;padding-top:20px;font-size:12px;color:#8f9eb1}.hash{overflow-wrap:anywhere}@media(max-width:750px){main{padding:26px 12px}.cards{grid-template-columns:repeat(2,1fr)}.panel{padding:3px}.flow{font-size:12px}.value{font-size:25px}}</style>
<script>__PLOTLY__</script></head><body><main><div class="eyebrow">PITWALL BENCH / RESEARCH IN THE OPEN</div><h1>Know what the model knew.</h1><p>Public-data Formula 1 pace forecasting and controlled strategy experiments, with causal information boundaries, strong references, and the failures kept visible.</p>
<div class="cards"><div class="card"><div class="value">77,373</div><div class="label">recorded laps · corrected quality-v2</div></div><div class="card"><div class="value">70</div><div class="label">races across 2023–2025</div></div><div class="card"><div class="value">0.393 s</div><div class="label">selected native model validation MAE</div></div><div class="card"><div class="value">Reserved</div><div class="label">final race and simulator test results</div></div></div>
<div class="flow"><span class="node">Completed + received laps</span><span class="arrow">→</span><span class="node">Fixed lap-start cutoff</span><span class="arrow">→</span><span class="node">Conditional pace forecast</span><span class="arrow">→</span><span class="node">Generated future history</span></div>
<div class="boundary">Development evidence. Validation selected models and epochs. These forecasts condition on clean, dry, green laps; continuation windows also require an unchanged stint. They do not identify the outcome of a different real pit strategy. The strategy charts use declared simulator assumptions.</div>
<nav aria-label="Report sections"><button class="active" data-tab="pace">Pace</button><button data-tab="feed">Feed delays</button><button data-tab="strategy">Strategy</button><button data-tab="evidence">Evidence &amp; reproduce</button></nav>
<section class="tab" id="pace"><h2>A useful reference can win.</h2><p>The fixed initial seed-17 native candidate scored 0.39293 s MAE on 7,040 targets from ten validation races, versus 0.39581 for the blend and 0.42960 for the last clean lap. Replication seeds are reported separately. Small aggregate differences are uncertain across races; persistence can have better typical error.</p><div class="panel"><div id="race"></div></div><div class="panel"><div id="distribution"></div><div class="note">Choose a race above the chart. All targets contribute to the cumulative fraction; errors below 0.0001 seconds share that display floor.</div></div><div class="panel"><div id="horizons"></div><div class="note">Exact matched samples have 118 / 110 / 99 / 59 windows at horizons 1 / 3 / 5 / 10. Overlap creates dependence. Direct-vs-recursive confidence intervals cross zero. At ten laps, last-clean persistence slightly beats the direct tree on cumulative error in this small sample. No multistep interval or causal pit-plan claim.</div></div></section>
<section class="tab" id="feed" hidden><h2>Late information changes the problem.</h2><p>Only completed-lap publication is delayed here. Weather, gaps and tyre-state channels stay as recorded. This is a partial-channel stress experiment on a corrected archive, not a recording of full live-feed delay.</p><div class="panel"><div id="feed-chart"></div><div class="note">At 120 s of extra delay, 96.66% of the original 7,040 targets still have three received clean laps. Curves use only the 6,805 targets supported at every condition. Native-vs-blend whole-race confidence intervals cross zero; race-balanced differences can favor the blend.</div></div><div class="boundary">A training-only delay-augmentation screen made things worse: mean four-delay MAE 0.44959 s, versus 0.43733 for the same-seed ordinary tree and 0.42437 for the blend. Its failed result, weights and models remain available.</div><div class="panel"><div id="latency"></div><div class="note">Five fixed validation cases, 20 warmed requests each. Includes causal history/features and one-step point prediction; excludes disk/model loading. Concurrent CPU work affects timings. Numeric/Torch pools were limited to two; the native library keeps its prediction thread default. Generic tree-thread metadata applies only to the ensemble.</div></div></section>
<section class="tab" id="strategy" hidden><h2>Learning progress is not planner superiority.</h2><p>All policies share 128 fresh development scenarios per regime in the controlled one/two-stop family. PPO improves on DQN here; the causal planner wins every tested regime. Public-data-derived effective priors are a separate physics family.</p><div class="panel"><div id="strategy-chart"></div><div class="note">Bars average fixed trained actors; whiskers show the range of actor means across training seeds, not a confidence interval. Paired scenario uncertainty and per-actor results are in the source reports. Delayed-feed and wear-shift behavior expose policy weaknesses. Final seeds at 9,000,000+ remain reserved.</div></div><div class="boundary">PPO validation varied from 1.19 to 3.48 s regret across three seeds; causal search scored 0.40 s on the same nominal validation cases. On the fresh development cases, family means were 2.38 s for PPO and 0.58 s for the planner. PPO did not establish a CPU decision-speed advantage.</div><p>Reacting three-car traffic is a separate experiment with explicit race-time and rank costs. Warm-start training and its final development comparison were still in progress when this report was generated; this snapshot does not invent those outcomes.</p></section>
<section class="tab" id="evidence" hidden><h2>Reproduce the boundary, not just the score.</h2><ul><li><strong>Data:</strong> cached source queries, raw checksums, full-catalog chronological folds and explicit control-state corrections.</li><li><strong>Models:</strong> frozen source/configuration/data identities, native or portable exports, baseline fallback and fresh-process CPU reload checks.</li><li><strong>Training:</strong> real optimization, retained initial warm candidates, legal-action masks, tested checkpoint recovery and explicit runtime caps.</li><li><strong>Evaluation:</strong> matched targets and information sets, support exclusions, strong references, race-cluster or paired-scenario uncertainty, and final-selection locks.</li><li><strong>Negative findings:</strong> direct neural overfitting, unsuccessful feed augmentation, degraded later point calibration, constant calibrated hazard and traffic-search overhead.</li></ul><pre>python examples/predict_new_race.py --model-dir artifacts/boosting/quality-v2-family-v1/runs/depth6-mae-s17

python -m pitwall_bench.predictors --data artifacts/datasets/quality-v2/laps.parquet --model-dir artifacts/boosting/quality-v2-family-v1/runs/depth6-mae-s17 --output artifacts/rollout/new-check --max-windows 128

python -m pytest -q</pre><p>Read <code>docs/USAGE.md</code>, <code>docs/RESULTS.md</code>, the independent review documents and <code>artifacts/MODEL_INDEX.md</code>. This HTML is self-contained and performs no model fitting or final scoring. Its companion manifest binds every input file used to build it.</p></section>
<footer><div>Generated __GENERATED__ · all metrics are saved development evidence.</div><div class="hash">Dataset SHA-256: __DATA_HASH__</div><div>Model seed17 SHA-256: __MODEL_HASH__</div><div>Source-only package and trained artifacts have separate manifests. Nothing in this report establishes real-race counterfactual performance.</div></footer></main>
<script>const figures=__FIGURES__;const loaded=new Set();const ids={pace:[['race','race'],['distribution','distribution'],['horizons','horizons']],feed:[['feed-chart','feed'],['latency','latency']],strategy:[['strategy-chart','strategy']],evidence:[]};function show(name){document.querySelectorAll('.tab').forEach(el=>el.hidden=el.id!==name);document.querySelectorAll('nav button').forEach(el=>el.classList.toggle('active',el.dataset.tab===name));for(const[id,key]of ids[name]){if(!loaded.has(id)){Plotly.newPlot(id,figures[key].data,figures[key].layout,{responsive:true,displaylogo:false});loaded.add(id)}else{Plotly.Plots.resize(id)}}}document.querySelectorAll('nav button').forEach(el=>el.addEventListener('click',()=>show(el.dataset.tab)));show('pace');</script></body></html>"""
    body=body.replace("__PLOTLY__",get_plotlyjs()).replace("__FIGURES__",payload).replace("__GENERATED__",generated)
    body=body.replace("__DATA_HASH__",native_meta["dataset_sha256"]).replace("__MODEL_HASH__",native_meta["model_sha256"])
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(body,encoding="utf-8")
    for relative,expected in inputs.items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError("Report input changed during construction")
    manifest={"generated_utc":generated,"role":"validation and simulator development evidence only; no fitting/scoring",
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"inputs":inputs,
        "html_sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),"html_bytes":destination.stat().st_size,
        "point_targets":len(point),"figures":list(figures),"dataset_sha256":native_meta["dataset_sha256"]}
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path,default=Path("artifacts/reports/development.html"))
    args=parser.parse_args()
    print(json.dumps(build_report(args.root,args.output),indent=2))


if __name__=="__main__":
    main()
