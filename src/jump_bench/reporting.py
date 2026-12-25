"""Build the static HTML report (GitHub Pages ready) from analysis results."""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from jump_bench import figures
from jump_bench.config import Config, DataPaths

PREVIEW_SIDE = 360
PREVIEW_SITE = 5
PREVIEW_KINDS = ("composite", "overlay_Nuclei", "overlay_Cells")
SEGMENTATION_LABELS = {
    "A_dense": "dense image, automatic segmentation (A)",
    "D_published": "published CellProfiler segmentation",
}


def segmentation_label(pipeline: str) -> str:
    """Which segmentation produced a profile."""
    if pipeline.startswith("B_"):
        return "A's masks applied to the APR-reconstructed image (B)"
    if pipeline.startswith("C_"):
        return "automatic segmentation of the APR-reconstructed image (C)"
    return SEGMENTATION_LABELS.get(pipeline, pipeline)


def copy_previews(
    paths: DataPaths, wells: list[str], out_dir: Path, plate: str
) -> dict[str, dict[str, str]]:
    """Copy one downscaled JPEG set per well and return relative file names.

    Each well uses one representative field (site 5, else the first stored).
    """
    found: dict[str, dict[str, str]] = {}
    target = out_dir / "previews"
    target.mkdir(parents=True, exist_ok=True)
    for well in wells:
        folder = paths.warehouse / "jpeg" / well
        if not folder.exists():
            continue
        wanted = folder / f"{plate}__{well}__s{PREVIEW_SITE:02d}__composite.jpg"
        stems = (
            [wanted.name.removesuffix("__composite.jpg")]
            if wanted.exists()
            else sorted(
                {
                    p.name.split("__composite")[0]
                    for p in folder.glob("*__composite.jpg")
                }
            )[:1]
        )
        if not stems:
            continue
        stem = stems[0]
        found[well] = {"image_id": stem}
        for kind in PREVIEW_KINDS:
            source = folder / f"{stem}__{kind}.jpg"
            if not source.exists():
                continue
            name = f"{well}_{kind}.jpg"
            with Image.open(source) as image:
                image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
                image.save(target / name, format="JPEG", quality=70)
            found[well][kind] = f"previews/{name}"
    return found


def _clean(value: Any) -> Any:  # noqa: ANN401
    """JSON-safe scalar."""
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else round(float(value), 5)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value) if not isinstance(value, (bool, str)) else value


def umap_payload(
    embedding: pd.DataFrame,
    wells: pd.DataFrame,
    previews: dict[str, dict[str, str]],
    plate: str,
) -> dict[str, Any]:
    """Data for the interactive plot: points plus one record per well."""
    info = wells.set_index("Metadata_Well")
    numeric = [
        c
        for c in info.columns
        if pd.api.types.is_numeric_dtype(info[c]) and c not in {"replicates"}
    ]
    well_records: dict[str, dict[str, Any]] = {}
    for well, row in info.iterrows():
        record = {c: _clean(row[c]) for c in info.columns}
        record["previews"] = previews.get(str(well))
        well_records[str(well)] = record
    points = []
    for row in embedding.to_dict("records"):
        points.append(
            [
                row["Metadata_Well"],
                row["pipeline"],
                round(float(row["umap1"]), 4),
                round(float(row["umap2"]), 4),
                _clean(row.get("feature_displacement_from_A")),
            ]
        )
    pipelines = sorted(embedding["pipeline"].unique())
    return {
        "plate": plate,
        "points": points,
        "wells": well_records,
        "pipelines": {p: segmentation_label(p) for p in pipelines},
        "numeric_attributes": numeric,
        "parameters": {
            k: _clean(embedding[k].iloc[0])
            for k in ("umap_seed", "umap_n_neighbors", "umap_min_dist")
            if k in embedding
        },
    }


def html_table(frame: pd.DataFrame | None, digits: int = 3, max_rows: int = 400) -> str:
    """A compact HTML table."""
    if frame is None or frame.empty:
        return "<p><em>No rows.</em></p>"
    shown = frame.head(max_rows)
    text = shown.to_html(
        index=False,
        classes="data",
        border=0,
        float_format=lambda v: f"{v:.{digits}g}",
        na_rep="",
        escape=True,
    )
    note = (
        f"<p><em>Showing {max_rows} of {len(frame)} rows.</em></p>"
        if len(frame) > max_rows
        else ""
    )
    return f'<div class="scroll">{text}</div>{note}'


def read_csv(path: Path) -> pd.DataFrame | None:
    """Read a CSV if it exists."""
    return pd.read_csv(path) if path.exists() else None


def _failed_checks(row: pd.Series) -> str:
    """Names of the failed ``pass_*`` checks of one decision row."""
    failed = [
        c.removeprefix("pass_").replace("_", " ")
        for c in row.index
        if c.startswith("pass_") and c not in {"pass_fidelity"} and not bool(row[c])
    ]
    return ", ".join(failed) or "none"


def _no_winner_text(decision: pd.DataFrame, fidelity_only: pd.DataFrame) -> str:
    """Outcome when no condition passed both fidelity and storage."""
    parts = []
    if len(fidelity_only):
        best = fidelity_only.sort_values("storage_ratio_vs_lossless_dense").iloc[-1]
        parts.append(
            f"The largest size ratio among conditions that kept the profiles is "
            f"{best['storage_ratio_vs_lossless_dense']:.2f}&times; ({html.escape(str(best['condition']))})."
        )
    else:
        parts.append("No condition passed the fidelity thresholds.")
    saving = decision[decision["pass_storage"]]
    for _, row in saving.iterrows():
        parts.append(
            f"{html.escape(str(row['condition']))} reaches the storage threshold "
            f"({row['storage_ratio_vs_lossless_dense']:.2f}&times;) but fails: "
            f"{html.escape(_failed_checks(row))}."
        )
    near = decision[~decision["pass_storage"] & ~decision["pass_fidelity"]]
    if len(near) and not len(saving):
        parts.append("No condition passed fidelity and storage together.")
    return (
        "<p><strong>No condition met both thresholds.</strong> "
        + " ".join(parts)
        + "</p><p><strong>Decision:</strong> on this plate APR does not clear both bars at "
        "any tested tolerance, so native APR feature work is not supported by this result alone. "
        "Larger images, 3D data and repeated reuse of the same representation are untested.</p>"
    )


def _degenerate_note(frame: pd.DataFrame | None) -> str:
    """Say which features were left out for having no usable control scale."""
    if frame is None or frame.empty:
        return ""
    names = ", ".join(html.escape(str(f)) for f in frame["feature"].head(12))
    more = f" and {len(frame) - 12} more" if len(frame) > 12 else ""  # noqa: PLR2004
    return (
        "<h3>Features left out of every profile</h3>"
        '<p class="muted">The negative controls have no spread in these features (median absolute '
        "deviation of zero, or under one millionth of the median). Dividing by that spread turns "
        "tiny differences into values around 1e15, which dominate every correlation and distance. "
        f"{len(frame)} features: {names}{more}.</p>"
    )


def comparison_sections(tables: dict[str, pd.DataFrame]) -> list[tuple[str, str, str]]:
    """Report section that compares this run with an earlier one (when available)."""
    info = tables.get("run_comparison_info")
    if info is None or info.empty:
        return []
    label = html.escape(str(info["label"].iloc[0]))
    fields = int(info["fields_compared"].iloc[0])
    stages = tables.get("run_comparison_stage_times", pd.DataFrame())
    shown = (
        stages.head(12)[
            [
                "stage",
                "calls_prev",
                "calls_cur",
                "wall_per_call_prev",
                "wall_per_call_cur",
                "wall_speedup",
                "cpu_speedup",
            ]
        ]
        if not stages.empty
        else stages
    )
    body = (
        f"<p>This run is compared with <strong>{label}</strong>: the same plate, images, segmentation "
        "settings and thresholds. Feature files of "
        f"{fields} fields chosen at random were compared value by value.</p>"
        "<h3>Features</h3>"
        + html_table(tables.get("run_comparison_features"))
        + "<h3>Features that changed</h3>"
        + html_table(tables.get("run_comparison_feature_differences"), max_rows=60)
        + "<h3>Time per call by stage</h3>"
        '<p class="muted">Wall time depends on how busy the machine was; CPU time is steadier. '
        "Both runs used 14 workers on the same host.</p>"
        + html_table(shown)
        + (
            "<h3>MorphEm embeddings</h3>"
            + html_table(tables.get("run_comparison_morphem"))
            if "run_comparison_morphem" in tables
            else ""
        )
        + "<h3>Profile metrics</h3>"
        + html_table(tables.get("run_comparison_metrics"))
        + "<h3>APR verdicts</h3>"
        + html_table(tables.get("run_comparison_decisions"))
    )
    return [(f"Comparison with the {label} run", body, "comparison")]


def plate_sections(tables: dict[str, pd.DataFrame]) -> list[tuple[str, str, str]]:
    """Report section that sets this plate beside another plate (when available)."""
    info = tables.get("plate_comparison_info")
    if info is None or info.empty:
        return []
    first = html.escape(str(info["plate_plate1"].iloc[0]))
    second = html.escape(str(info["plate_plate2"].iloc[0]))
    decisions = tables.get("plate_comparison_decisions")
    if decisions is not None and "same_verdict" in decisions.columns:
        same = int(decisions["same_verdict"].sum())
        verdict = (
            f"<p>The two plates give the same APR verdict for {same} of "
            f"{len(decisions)} conditions.</p>"
        )
    else:
        verdict = ""
    body = (
        f"<p>Plate <strong>{second}</strong> (this report) is set beside plate "
        f"<strong>{first}</strong>. Both ran with the same settings, tuned "
        "segmentation procedure and preset thresholds, and the plates share the "
        "layout (JUMP-Target-2). Columns ending <code>_plate1</code> belong to "
        f"{first} and <code>_plate2</code> to {second}.</p>"
        + verdict
        + "<h3>APR verdicts</h3>"
        + html_table(decisions)
        + (
            "<h3>APR tolerances, main and exploratory</h3>"
            + html_table(tables.get("plate_comparison_tradeoff"))
            if "plate_comparison_tradeoff" in tables
            else ""
        )
        + "<h3>Profile metrics</h3>"
        + html_table(tables.get("plate_comparison_metrics"))
        + "<h3>Cell counts against the published counts</h3>"
        + html_table(tables.get("plate_comparison_counts"))
        + "<h3>Agreement with the published profiles, by feature family</h3>"
        + html_table(tables.get("plate_comparison_published"))
        + (
            "<h3>MorphEm embeddings</h3>"
            + html_table(tables.get("plate_comparison_morphem"))
            if "plate_comparison_morphem" in tables
            else ""
        )
    )
    return [(f"Second plate: {first} and {second}", body, "plates")]


def decision_text(decision: pd.DataFrame | None, config: Config) -> str:
    """Plain statement of the outcome, built from the preset thresholds only."""
    if decision is None or decision.empty:
        return "<p>No APR decision table was produced.</p>"
    limits = config["decision"]
    both = decision[decision["pass_fidelity"] & decision["pass_storage"]]
    fidelity_only = decision[decision["pass_fidelity"] & ~decision["pass_storage"]]
    lines = [
        "<p>Thresholds were fixed in <code>configs/cpg0016_plate.yaml</code> before profile-level results were inspected: "
        f"median feature Pearson &ge; {limits['min_median_feature_pearson']}, at least {limits['min_fraction_features_pearson_0_9']:.0%} of features with Pearson &gt; 0.9, "
        f"percent replicating may drop by at most {limits['max_drop_percent_replicating']} points, median replicate correlation by at most {limits['max_drop_median_replicate_correlation']}, "
        f"replicate mAP by at most {limits['max_drop_replicate_map']}, and a size ratio of at least {limits['min_storage_ratio_vs_lossless_dense']}&times; against lossless dense compression.</p>",
    ]
    if len(both):
        names = ", ".join(sorted(both["condition"]))
        lines.append(
            f"<p><strong>Conditions meeting both the fidelity and the storage thresholds:</strong> {html.escape(names)}.</p>"
        )
        lines.append(
            "<p><strong>Decision:</strong> APR preserved the profiles and saved enough space under these settings, so prototyping native APR intensity and gradient measurements is justified.</p>"
        )
    else:
        lines.append(_no_winner_text(decision, fidelity_only))
    return "\n".join(lines)


STYLE = """
body{font-family:system-ui,sans-serif;max-width:1200px;margin:1.5rem auto;padding:0 1rem;color:#222;line-height:1.45}
h1,h2,h3{line-height:1.2} h2{margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}
table.data{border-collapse:collapse;font-size:.8rem} table.data th,table.data td{border:1px solid #ddd;padding:2px 6px;text-align:right}
table.data th{background:#f4f4f4;position:sticky;top:0} .scroll{max-height:420px;overflow:auto;border:1px solid #eee;margin:.5rem 0}
img.fig{max-width:100%;height:auto;margin:.4rem 0} code{background:#f4f4f4;padding:0 3px}
[id^=umap-wrap]{display:flex;gap:1rem;flex-wrap:wrap} [id^=umap-side]{flex:1;min-width:300px} canvas{border:1px solid #ccc;background:#fff;cursor:crosshair}
.controls{display:flex;gap:1rem;flex-wrap:wrap;align-items:center;margin:.5rem 0;font-size:.85rem} .legend span{display:inline-block;margin-right:.8rem;font-size:.8rem}
.legend i{display:inline-block;width:10px;height:10px;margin-right:3px;border-radius:50%}
[id^=panel] img{width:48%;border:1px solid #ccc} [id^=panel] table{font-size:.78rem} .muted{color:#666;font-size:.85rem}
"""

SCRIPT = r"""
const D = JSON.parse(document.getElementById('umap-data').textContent);
const cv = document.getElementById('cv'), cx = cv.getContext('2d');
const palette = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf','#aec7e8','#ffbb78'];
const pad = 30; let pts = D.points.map(p => ({well:p[0], pipe:p[1], x:p[2], y:p[3], disp:p[4]}));
const xs = pts.map(p=>p.x), ys = pts.map(p=>p.y);
const x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
const sx = x => pad + (x-x0)/(x1-x0||1)*(cv.width-2*pad), sy = y => cv.height-pad-(y-y0)/(y1-y0||1)*(cv.height-2*pad);
const pipeNames = Object.keys(D.pipelines);
const colorSel = document.getElementById('colorby'), pipeBox = document.getElementById('pipes'), lineBox = document.getElementById('lines');
const options = ['pipeline','segmentation algorithm','perturbation','control type','plate', ...D.numeric_attributes];
options.forEach(o => { const e=document.createElement('option'); e.value=o; e.textContent=o; colorSel.appendChild(e); });
pipeNames.forEach((p,i) => { const l=document.createElement('label'); l.innerHTML=`<input type=checkbox value="${p}" checked> ${p} `; pipeBox.appendChild(l); });
let selected=null, hover=null;
function wellAttr(p, key){
  const w = D.wells[p.well] || {};
  if(key==='pipeline') return p.pipe;
  if(key==='segmentation algorithm') return D.pipelines[p.pipe];
  if(key==='perturbation') return w.pert_iname || w.Metadata_pert_iname || w.Metadata_JCP2022 || 'unknown';
  if(key==='control type') return w.Metadata_control_type || 'treatment';
  if(key==='plate') return D.plate;
  return w[key];
}
function colors(){
  const key = colorSel.value; const vals = pts.map(p=>wellAttr(p,key));
  const numeric = D.numeric_attributes.includes(key);
  if(numeric){ const v=vals.filter(x=>x!=null); const lo=Math.min(...v), hi=Math.max(...v);
    return {fn:(x)=> x==null?'#ccc':`hsl(${240-240*((x-lo)/((hi-lo)||1))},75%,45%)`, vals, legend:`<span>${lo.toPrecision(3)} (blue) to ${hi.toPrecision(3)} (red)</span>`}; }
  const cats=[...new Set(vals)].sort(); const top=cats.slice(0,12);
  const map={}; top.forEach((c,i)=>map[c]=palette[i]);
  return {fn:x=>map[x]||'#ccc', vals, legend: top.map(c=>`<span><i style="background:${map[c]}"></i>${String(c).slice(0,50)}</span>`).join('') + (cats.length>12?`<span>+${cats.length-12} more (gray)</span>`:'')};
}
function active(){ const on=[...pipeBox.querySelectorAll('input:checked')].map(i=>i.value); return pts.filter(p=>on.includes(p.pipe)); }
function draw(){
  cx.clearRect(0,0,cv.width,cv.height); const c=colors(); document.getElementById('legend').innerHTML=c.legend;
  const act=new Set(active());
  if(lineBox.checked){ const base={}; pts.filter(p=>p.pipe==='A_dense').forEach(p=>base[p.well]=p);
    cx.strokeStyle='rgba(0,0,0,.25)'; cx.lineWidth=1;
    pts.forEach(p=>{ if(act.has(p) && p.pipe!=='A_dense' && base[p.well]){ cx.beginPath(); cx.moveTo(sx(base[p.well].x),sy(base[p.well].y)); cx.lineTo(sx(p.x),sy(p.y)); cx.stroke(); }}); }
  pts.forEach((p,i)=>{ if(!act.has(p)) return; cx.beginPath(); const r=(p===hover||(selected&&p.well===selected))?7:4;
    cx.fillStyle=c.fn(c.vals[i]); cx.globalAlpha=.85; if(p.pipe==='D_published'){ cx.rect(sx(p.x)-r,sy(p.y)-r,2*r,2*r);} else cx.arc(sx(p.x),sy(p.y),r,0,6.3); cx.fill();
    cx.globalAlpha=1; if(selected&&p.well===selected){cx.strokeStyle='#000';cx.lineWidth=2;cx.stroke();} });
}
function nearest(ev){ const r=cv.getBoundingClientRect(), mx=(ev.clientX-r.left)*cv.width/r.width, my=(ev.clientY-r.top)*cv.height/r.height;
  let best=null,bd=100; active().forEach(p=>{const d=(sx(p.x)-mx)**2+(sy(p.y)-my)**2; if(d<bd){bd=d;best=p;}}); return best; }
cv.addEventListener('mousemove',ev=>{hover=nearest(ev); draw(); document.getElementById('tip').textContent=hover?`${hover.well} | ${hover.pipe}`:'';});
cv.addEventListener('click',ev=>{const p=nearest(ev); if(p){selected=p.well; show(p.well); draw();}});
function show(well){
  const w=D.wells[well]||{}, pv=w.previews||{}; let h=`<h3>Well ${well}</h3>`;
  ['composite','overlay_Nuclei','overlay_Cells'].forEach(k=>{ if(pv[k]) h+=`<a href="${pv[k]}" target="_blank"><img src="${pv[k]}" alt="${k}" title="${k}"></a>`; });
  if(pv.image_id) h+=`<p class="muted">Field ${pv.image_id}. Left to right: composite, nuclei outlines, cell outlines.</p>`; else h+='<p class="muted">No preview stored for this well.</p>';
  const rows=Object.entries(w).filter(([k,v])=>k!=='previews'&&v!==null).map(([k,v])=>`<tr><td>${k}</td><td>${typeof v==='number'?+v.toPrecision(4):v}</td></tr>`).join('');
  const here=pts.filter(p=>p.well===well).map(p=>`<tr><td>${p.pipe}</td><td>${p.x.toFixed(2)}, ${p.y.toFixed(2)}</td><td>${p.disp==null?'':p.disp.toPrecision(3)}</td></tr>`).join('');
  document.getElementById('panel').innerHTML=h+`<table><tr><th>pipeline</th><th>UMAP</th><th>feature displacement from A</th></tr>${here}</table><table>${rows}</table>`;
}
[colorSel,pipeBox,lineBox].forEach(e=>e.addEventListener('change',draw)); draw();
"""


def umap_block(payload: dict[str, Any], note: str, suffix: str = "") -> str:
    """HTML and script of one interactive UMAP; ``suffix`` keeps several on one page."""
    ids = re.compile(r"getElementById\('([\w-]+)'\)")
    script = ids.sub(lambda m: f"getElementById('{m.group(1)}{suffix}')", SCRIPT)
    safe = json.dumps(payload).replace("</", "<\\/")
    return (
        f'<p class="muted">{note}</p>'
        f'<div class="controls"><label>Color by <select id="colorby{suffix}"></select></label>'
        f'<span id="pipes{suffix}"></span>'
        f'<label><input type="checkbox" id="lines{suffix}"> connect matched wells to A</label>'
        f'<span id="tip{suffix}" class="muted"></span></div>'
        f'<div class="legend" id="legend{suffix}"></div>'
        f'<div id="umap-wrap{suffix}"><canvas id="cv{suffix}" width="760" height="560"></canvas>'
        f'<div id="umap-side{suffix}"><div id="panel{suffix}"><p class="muted">Click a point to inspect the well.</p></div></div></div>'
        f'<script id="umap-data{suffix}" type="application/json">{safe}</script>'
        f"<script>(()=>{{{script}}})();</script>"
    )


def _figure(figs: dict[str, Path], key: str, caption: str) -> str:
    """An image tag with a caption when the figure exists."""
    if key not in figs:
        return ""
    return f'<figure><img class="fig" src="figures/{figs[key].name}" alt="{html.escape(caption)}"><figcaption class="muted">{html.escape(caption)}</figcaption></figure>'


def morphem_decision_text(decision: pd.DataFrame | None, config: Config) -> str:
    """Plain statement of the MorphEm outcome, from the preset thresholds only."""
    if decision is None or decision.empty:
        return "<p>No MorphEm decision table was produced.</p>"
    limits = config["morphem"]["decision"]
    fine = decision[decision["pass_fidelity"]]
    both = fine[fine["pass_storage"]]
    lines = [
        "<p>Thresholds were fixed in <code>configs/cpg0016_plate.yaml</code> before any MorphEm result existed: "
        f"median cosine of matched cells &ge; {limits['min_median_cell_cosine']} (condition B), "
        f"median Pearson correlation of well profiles &ge; {limits['min_median_well_profile_correlation']}, "
        f"percent replicating may drop by at most {limits['max_drop_percent_replicating']} points, "
        f"median replicate correlation by at most {limits['max_drop_median_replicate_correlation']}, "
        f"replicate mAP by at most {limits['max_drop_replicate_map']}, and a size ratio of at least "
        f"{limits['min_storage_ratio_vs_lossless_dense']}&times; against lossless dense compression. "
        "Every APR condition is compared with the baseline on the same fields.</p>"
    ]
    if len(both):
        lines.append(
            "<p><strong>Conditions meeting both the fidelity and the storage thresholds:</strong> "
            f"{html.escape(', '.join(sorted(both['condition'])))}.</p>"
        )
    elif len(fine):
        lines.append(
            "<p><strong>Conditions that kept the embeddings but missed the storage threshold:</strong> "
            f"{html.escape(', '.join(sorted(fine['condition'])))}.</p>"
        )
    else:
        lines.append(
            "<p><strong>No condition passed the MorphEm fidelity thresholds.</strong></p>"
        )
    lines.append(
        '<p class="muted">This is a separate pass. It does not change the decision on native APR feature '
        "development above, which rests on the CellProfiler-style features.</p>"
    )
    return "\n".join(lines)


def morphem_sections(
    config: Config,
    tables: dict[str, pd.DataFrame],
    figs: dict[str, Path],
    wells: pd.DataFrame,
    previews: dict[str, dict[str, str]],
    plate: str,
) -> list[tuple[str, str, str]]:
    """Report sections for the MorphEm pass (empty when it has not been analyzed)."""
    decision = tables.get("morphem_decision")
    if decision is None or decision.empty:
        return []
    settings = config["morphem"]
    method = (
        f"<p>Model <code>{html.escape(str(settings['model_id']))}</code> at revision "
        f"<code>{html.escape(str(settings['revision']))}</code> (ViT-Small, DINO, trained on CHAMMI-75). "
        "Each channel is embedded on its own (384 numbers), so a five-channel crop gives 1,920. "
        f"Crops are {settings['crop_size']} pixels wide, centered on each nucleus of the baseline "
        "segmentation, illumination-corrected, scaled to 8 bits per crop and resized to 224 pixels; "
        "pixels at the camera maximum are replaced with seeded noise, as the model card says. "
        "Condition B embeds the APR-reconstructed image at the baseline's nuclei, so cells match one to one. "
        "Condition C embeds it at the nuclei found again on the reconstructed image; cells are matched to the "
        "baseline by nearest center. A well profile is the median over cells whose crop lies mostly inside the "
        f"image (at most {settings['profile']['max_pad_fraction']:.0%} padding). Profiles are normalized to the "
        "baseline's negative controls (MAD robustize), like the CellProfiler-style profiles, and use all 1,920 features.</p>"
    )
    body = morphem_decision_text(decision, config) + html_table(decision) + method
    body += (
        _figure(figs, "morphem_cells", "Cosine between matched cell embeddings")
        + _figure(
            figs, "morphem_replicates", "Replicate metrics of MorphEm well profiles"
        )
        + "<h3>Matched cells</h3>"
        + html_table(tables.get("morphem_cell_agreement"))
        + "<h3>Replicate and retrieval metrics</h3>"
        + html_table(tables.get("morphem_metrics"))
        + "<h3>Agreement with CellProfiler-style features</h3>"
        + html_table(tables.get("morphem_vs_cellprofiler"))
        + "<h3>Coverage</h3>"
        + html_table(tables.get("morphem_coverage"))
        + "<h3>Compute</h3>"
        + html_table(tables.get("morphem_stage_summary"))
        + html_table(tables.get("morphem_runs"))
    )
    sections = [("MorphEm embeddings (separate pass)", body, "morphem")]
    embedding = tables.get("morphem_umap_embedding", pd.DataFrame())
    if not embedding.empty:
        info = wells
        if info.empty:
            columns = [c for c in embedding.columns if c.startswith("Metadata_")]
            info = embedding[columns].drop_duplicates("Metadata_Well")
        payload = umap_payload(embedding, info, previews, plate)
        umap = umap_block(
            payload,
            "UMAP is fitted on the baseline (A) MorphEm well profiles and applied to the same-field baseline "
            "(A_dense_subset) and to B and C. Judge fidelity with the metrics above, not the picture.",
            suffix="-morphem",
        )
        sections.append(
            (
                "MorphEm interactive UMAP",
                _figure(figs, "morphem_umap", "Static UMAP (same data)") + umap,
                "morphem-umap",
            )
        )
    return sections


def build_report(
    config: Config,
    paths: DataPaths,
    results_dir: Path,
    benchmarks_dir: Path,
    out_dir: Path,
    run_ids: list[str] | None = None,
) -> Path:
    """Write ``index.html`` plus figures, previews and CSV downloads.

    Args:
        config: Experiment configuration.
        paths: Data layout (previews are read from the warehouse).
        results_dir: Folder written by ``analysis.run_analysis``.
        benchmarks_dir: Folder written by ``jump-bench benchmark``.
        out_dir: Output folder (served as a static site).
        run_ids: Run ids to cite in the report.

    Returns:
        Path of the generated ``index.html``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = figures.build_figures(results_dir, benchmarks_dir, out_dir / "figures")
    data_dir = out_dir / "data"
    data_dir.mkdir(exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    for csv in sorted(results_dir.glob("*.csv")) + sorted(benchmarks_dir.glob("*.csv")):
        tables[csv.stem] = pd.read_csv(csv)
        if csv.stat().st_size < 5_000_000:  # noqa: PLR2004
            shutil.copy(csv, data_dir / csv.name)
    plate = config["dataset"]["plate"]
    wells = tables.get("well_summary", pd.DataFrame())
    embedding = tables.get("umap_embedding", pd.DataFrame())
    previews = copy_previews(
        paths, sorted(wells["Metadata_Well"]) if not wells.empty else [], out_dir, plate
    )
    payload = (
        umap_payload(embedding, wells, previews, plate)
        if not embedding.empty and not wells.empty
        else None
    )
    decision = tables.get("apr_decision", pd.DataFrame())
    sections: list[str] = []

    def add(title: str, body: str, anchor: str) -> None:
        sections.append(f'<h2 id="{anchor}">{html.escape(title)}</h2>\n{body}')

    status = tables.get("field_status")
    add(
        "Decision on native APR feature development",
        decision_text(decision, config) + html_table(decision),
        "decision",
    )
    add(
        "Dataset and method",
        f"<p>Plate <code>{html.escape(plate)}</code> from <code>cpg0016-jump</code> (JUMP-Target compound plate, 384 wells, 9 fields per well, 5 channels). "
        f"Runs: {html.escape(', '.join(run_ids or []))}. UMAP parameters: {json.dumps(payload['parameters']) if payload else 'n/a'}. "
        "Conditions: <b>A</b> dense image with automatic segmentation (baseline); <b>B</b> APR-reconstructed image measured with A's masks; "
        "<b>C</b> APR-reconstructed image segmented again; <b>D</b> published CellProfiler profile. "
        "APR conditions with full features cover a preset subset of wells and sites; APR size and fidelity cover every field. "
        "Reconstructed APR images and every APR comparison use the CPA-APR codec in CP-Anywhere (absolute error bound = tolerance).</p>",
        "method",
    )
    storage = tables.get("storage")
    add(
        "APR storage and fidelity",
        _figure(figs, "storage", "Bytes per channel image by representation")
        + _figure(figs, "storage_by_channel", "Lossless dense size divided by APR size")
        + _figure(figs, "fidelity", "Reconstruction error against tolerance")
        + _figure(figs, "particles", "Represented area by particle size")
        + "<h3>Storage</h3>"
        + html_table(storage)
        + "<h3>Fidelity</h3>"
        + html_table(tables.get("apr_fidelity_summary"))
        + "<h3>Channel images that APR empties</h3>"
        + '<p class="muted">The tolerance is an absolute intensity step, so dim or empty channels '
        "(failed stains) fall below it and keep only a few particles. Collapsed means fewer particles "
        "than 1% of the pixels.</p>"
        + html_table(tables.get("apr_collapsed_images"))
        + "<h3>Storage by how crowded the field is</h3>"
        + '<p class="muted">Fields are grouped by the number of nuclei in the baseline segmentation. '
        "The ratio is lossless dense bytes over APR bytes, summed over the five channels. "
        "Exploratory: the decision uses the plate-wide ratio.</p>"
        + html_table(tables.get("storage_by_density")),
        "apr",
    )
    add(
        "Image quality",
        _figure(figs, "quality_shift", "Quality metric change after APR")
        + html_table(tables.get("quality_flags"))
        + "<h3>Quality metric shift</h3>"
        + html_table(tables.get("quality_shift")),
        "quality",
    )
    add(
        "Segmentation",
        html_table(tables.get("segmentation_summary"))
        + "<h3>Agreement with dense segmentation</h3>"
        + html_table(tables.get("segmentation_agreement")),
        "segmentation",
    )
    add(
        "Feature agreement and published CellProfiler comparison",
        _figure(figs, "counts", "Cell counts per well")
        + "<h3>Cell counts against the published counts</h3>"
        + html_table(tables.get("count_agreement"))
        + _figure(figs, "agreement_family", "Median Pearson by feature family")
        + _figure(figs, "agreement_channel", "Median Pearson by channel")
        + html_table(tables.get("agreement_summary"))
        + "<h3>Profile-level similarity agreement</h3>"
        + html_table(tables.get("similarity_agreement")),
        "agreement",
    )
    add(
        "Replicate consistency and perturbation retrieval",
        _figure(figs, "replicates", "Median replicate correlation")
        + _figure(figs, "tradeoff", "Compression against biological fidelity")
        + html_table(tables.get("profile_metrics"))
        + "<h3>How large are the APR drops, given the noise?</h3>"
        + '<p class="muted">Drop = baseline minus APR condition on the same wells (positive means worse). '
        "The interval comes from resampling the replicated perturbations 2,000 times, scoring both "
        "profiles on each draw. mean AP here averages perturbation-level AP. A drop whose interval "
        "includes 0 cannot be told apart from noise with this plate.</p>"
        + html_table(tables.get("apr_paired_drops"))
        + _degenerate_note(tables.get("degenerate_features")),
        "biology",
    )
    umap_html = "<p>No embedding.</p>"
    if payload:
        umap_html = umap_block(
            payload,
            "UMAP is fitted on baseline (A) profiles over the feature set shared with the published profiles. "
            "B, C and the published profiles are transformed with the same fitted model. Squares are published profiles. "
            "Judge fidelity with the metrics above, not the picture.",
        )
    add(
        "Interactive UMAP",
        _figure(figs, "umap", "Static UMAP (same data)") + umap_html,
        "umap",
    )
    morphem_parts = morphem_sections(config, tables, figs, wells, previews, plate)
    for title, body, anchor in morphem_parts:
        add(title, body, anchor)
    comparison_parts = comparison_sections(tables)
    plate_parts = plate_sections(tables)
    for title, body, anchor in [*comparison_parts, *plate_parts]:
        add(title, body, anchor)
    perf = (
        _figure(figs, "stages", "Compute time by stage")
        + _figure(figs, "scaling", "Worker scaling")
        + _figure(figs, "storage_access", "Read throughput by storage pattern")
        + _figure(figs, "image_size", "Cost versus image size")
    )
    perf_tables = "".join(
        f"<h3>{html.escape(name)}</h3>{html_table(tables.get(name))}"
        for name in (
            "stage_summary",
            "scaling",
            "representations",
            "storage",
            "image_size",
            "overhead",
        )
        if name in tables and name != "storage"
    )
    add("Performance", perf + perf_tables, "performance")
    add("Feature coverage", html_table(tables.get("feature_coverage")), "coverage")
    failures = tables.get("failures")
    status_text = (
        f"<p>Field status: {html.escape(json.dumps(status.to_dict()) if isinstance(status, pd.DataFrame) else json.dumps(status))}</p>"
        if status is not None
        else ""
    )
    add("Failures", status_text + html_table(failures), "failures")
    downloads = "".join(
        f'<li><a href="data/{p.name}">{p.name}</a></li>'
        for p in sorted(data_dir.glob("*.csv"))
    )
    add(
        "Downloads and warehouse",
        f"<p>The DuckDB warehouse and Parquet tables live outside Git; see <code>docs/src/experiment-plan.md</code>.</p><ul>{downloads}</ul>",
        "downloads",
    )
    nav = " | ".join(
        f'<a href="#{a}">{t}</a>'
        for t, a in [
            ("Decision", "decision"),
            ("Method", "method"),
            ("APR", "apr"),
            ("Quality", "quality"),
            ("Segmentation", "segmentation"),
            ("Agreement", "agreement"),
            ("Biology", "biology"),
            ("UMAP", "umap"),
            *([("MorphEm", "morphem")] if morphem_parts else []),
            *([("Run comparison", "comparison")] if comparison_parts else []),
            *([("Second plate", "plates")] if plate_parts else []),
            ("Performance", "performance"),
            ("Coverage", "coverage"),
            ("Failures", "failures"),
            ("Downloads", "downloads"),
        ]
    )
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>JUMP CP-Anywhere and APR benchmark</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head><body><h1>JUMP plate: CP-Anywhere profiling and APR evaluation</h1><p>{nav}</p>{"".join(sections)}</body></html>'
    target = out_dir / "index.html"
    target.write_text(page, encoding="utf-8")
    (out_dir / ".nojekyll").touch()
    return target
