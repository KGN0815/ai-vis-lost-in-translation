"""Build the interactive research note from the self-contained explorer."""

from html import escape
from pathlib import Path
import json
import math
import re

root = Path(__file__).resolve().parents[1]
source = root / "output" / "SigLIP_Prism.html"
original = source.read_text()
payload_start = '<script id="prism-data" type="application/json">'
raw_payload = original.split(payload_start, 1)[1].split('</script>', 1)[0]
data = json.loads(raw_payload)
landscape = data["landscape"]
layers = data["layers"]
register = data["circuits"]["register_analysis"]
faith = data["microscope"]["auc_summary"]["blur"]
ablation = landscape["centroid_shift_ablation"]
vision = layers["vision_layers"]
text_layers = layers["text_layers"]
knockout = register["knockout_curve"]


def number(value, digits=2):
    return f"{value:.{digits}f}".replace("-", "−")


def signed(value, digits=2):
    return ("+" if value > 0 else "") + number(value, digits)


def svg(name, description, width, height, marks):
    return (f'<svg class="figure-chart" id="{name}" role="img" aria-labelledby="{name}-title {name}-desc" viewBox="0 0 {width} {height}">'
            f'<title id="{name}-title">{escape(description[0])}</title>'
            f'<desc id="{name}-desc">{escape(description[1])}</desc>{"".join(marks)}</svg>')


def text(x, y, label, cls="", anchor="start"):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" class="{cls}">{escape(str(label))}</text>'


def line(x1, y1, x2, y2, cls="gridline"):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{cls}"/>'


def rect(x, y, width, height, cls="", style=""):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" class="{cls}" style="{style}"/>'


def mark(x, y, cls="primary-mark", label="", radius=3.6, alpha=None):
    title = f'<title>{escape(label)}</title>' if label else ""
    attrs = f' data-centering-alpha="{alpha:g}"' if alpha is not None else ""
    if cls == "second-mark":
        return f'<rect x="{x-radius*.79:.2f}" y="{y-radius*.79:.2f}" width="{radius*1.58:.2f}" height="{radius*1.58:.2f}" class="{cls}"{attrs}>{title}</rect>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" class="{cls}"{attrs}>{title}</circle>'


def scale(low, high, start, end):
    return lambda v: start + (v-low)/(high-low)*(end-start)


def scatter():
    width, height = 375, 339
    left, top, size = 69, 13, 277
    right, bottom = left+size, top+size
    domain = (-.012, .038)
    sx = scale(*domain, left, right)
    sy = scale(*domain, bottom, top)
    marks = []
    for value in [-.01, 0, .01, .02, .03]:
        cls = "zero" if value == 0 else "gridline"
        marks.extend([line(left, sy(value), right, sy(value), cls), line(sx(value), top, sx(value), bottom, cls),
                      text(left-7, sy(value)+4, number(value), anchor="end"),
                      text(sx(value), bottom+17, number(value), anchor="middle")])
    marks.extend([line(left, top, left, bottom, "axis"), line(left, bottom, right, bottom, "axis"),
                  line(left, bottom, right, top, "guide"),
                  text((left+right)/2, bottom+40, "Centroid offset dot product", "axis-title", "middle"),
                  f'<g transform="translate(15 {(top+bottom)/2}) rotate(-90)">'
                  f'{text(0,0,"Observed matching-locale Δ cosine","axis-title","middle")}</g>'])
    label_offsets = {"te": (8, 2), "ja": (8, -4), "fr": (8, 3), "hi": (-8, 3)}
    for row in sorted(landscape["languages"], key=lambda item: item["code"] in label_offsets):
        code = row["code"]
        x, y = row["text_vis_offset_dot"], row["match_cos_delta"]
        title = f'{row["name"]} · Offset {signed(x, 5)} · Observed Δ {signed(y, 5)}'
        if code in label_offsets:
            dx, dy = label_offsets[code]
            marks.append(mark(sx(x), sy(y), "primary-mark", title, 4.3))
            marks.append(text(sx(x)+dx, sy(y)+dy, code.upper(), "direct", "end" if dx < 0 else "start"))
        else:
            marks.append(mark(sx(x), sy(y), "point", title, 3.8))
    return svg("alignment-plot", ("Centroid alignment across 36 languages",
                                 "Each point compares a language’s estimated centroid contribution with its observed matching-locale cosine advantage. Pearson r equals 0.879. The dashed diagonal is equality."),
               width, height, marks)


def trajectory(name, description, series, xdomain, ydomain, xticks, yticks, xlabel,
               xformat=str, yformat=str, guide=None, annotations=(), width=394, height=236, centering=False):
    left, right, top, bottom = 49, width-19, 17, height-53
    sx, sy = scale(*xdomain, left, right), scale(*ydomain, bottom, top)
    marks = []
    for v in yticks:
        marks.extend([line(left, sy(v), right, sy(v), "zero" if v == 0 else "gridline"),
                      text(left-8, sy(v)+4, yformat(v), anchor="end")])
    for v in xticks:
        marks.extend([line(sx(v), bottom, sx(v), bottom+4, "axis"),
                      text(sx(v), bottom+18, xformat(v), anchor="middle")])
    if guide is not None:
        marks.append(line(sx(guide), top, sx(guide), bottom, "guide"))
    if centering:
        marks.append(line(sx(0), top, sx(0), bottom, "centering-cursor"))
    marks.extend([line(left, top, left, bottom, "axis"), line(left, bottom, right, bottom, "axis"),
                  text((left+right)/2, bottom+40, xlabel, "axis-title", "middle")])
    for index, (label, points) in enumerate(series):
        kind = "primary" if index == 0 else "second"
        coords = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)
        marks.append(f'<polyline points="{coords}" class="{kind}-line"/>')
        for x, y in points:
            marks.append(mark(sx(x), sy(y), f"{kind}-mark", f"{label} · {xformat(x)}: {yformat(y)}", 3.2,
                              alpha=x if centering else None))
    for x, y, label, dx, dy, anchor in annotations:
        marks.append(text(sx(x)+dx, sy(y)+dy, label, "direct", anchor))
    return svg(name, description, width, height, marks)


def patch_heatmap():
    attention = register["mean_map_attn_16x16"]
    targets = {tuple(rc) for rc in register["top16_register_coords"]}
    left, top, stride = 34, 9, 14
    right, bottom = left + 16*stride, top + 16*stride
    low, high = .1, 10
    marks = []
    for row, values in enumerate(attention):
        for col, value in enumerate(values):
            percent = value*100
            mix = max(0, min(100, 100*math.log10(percent/low)/math.log10(high/low)))
            x, y = left+col*stride, top+row*stride
            cls = "heat-target" if (row, col) in targets else ""
            tooltip = f"Row {row+1}, column {col+1}: {percent:.3f}% mean attention"
            marks.append(f'<rect x="{x}" y="{y}" width="{stride-1.6}" height="{stride-1.6}" class="{cls}" '
                         f'fill="color-mix(in srgb,var(--heat-high) {mix:.1f}%,var(--heat-low))">'
                         f'<title>{tooltip}</title></rect>')
    for i in [0, 7, 15]:
        marks.extend([text(left-7, top+(i+.5)*stride+3.5, i+1, anchor="end"),
                      text(left+(i+.5)*stride, bottom+15, i+1, anchor="middle")])
    marks.extend([text((left+right)/2, bottom+34, "Patch column", "axis-title", "middle"),
                  f'<g transform="translate(9 {(top+bottom)/2}) rotate(-90)">{text(0,0,"Patch row","axis-title","middle")}</g>'])
    for i in range(48):
        marks.append(rect(left+i*2.7, 282, 2.8, 8, style=f"fill:color-mix(in srgb,var(--heat-high) {i/47*100:.1f}%,var(--heat-low))"))
    marks.extend([text(left, 304, "0.1%", anchor="start"), text(left+64.8, 304, "1%", anchor="middle"),
                  text(left+129.6, 304, "10%", anchor="end"), text(left+145, 289, "Log scale")])
    return svg("map-heat", ("Mean pooling attention by patch position",
                            "A 16 by 16 patch heatmap shows the mean share of attention on a log scale. Sixteen outlined slots capture 40.7 percent of attention."),
               280, 314, marks)


def paired_plot(name, description, rows, domain, ticks, xlabel, labels, height=196, left=116):
    width, right, top, bottom = 400, 374, 11, height-50
    sx = scale(*domain, left, right)
    marks = [line(sx(v), top, sx(v), bottom, "gridline") for v in ticks]
    step = (bottom-top)/len(rows)
    for i, (label, a, b) in enumerate(rows):
        y = top + (i+.5)*step
        marks.append(text(left-9, y+4, label, anchor="end"))
        marks.append(line(sx(a), y, sx(b), y, "mask-line"))
        marks.append(mark(sx(a), y, "primary-mark", f"{label} · {labels[0]}: {number(a,5)}", 4.8))
        marks.append(mark(sx(b), y, "second-mark", f"{label} · {labels[1]}: {number(b,5)}", 4.7))
    marks.append(line(left, bottom, right, bottom, "axis"))
    for v in ticks:
        marks.append(text(sx(v), bottom+18, number(v), anchor="middle"))
    marks.append(text((left+right)/2, bottom+41, xlabel, "axis-title", "middle"))
    return svg(name, description, width, height, marks)


def legend(first, second, first_cls="", second_cls="second-key"):
    return f'<div class="figure-legend"><span><i class="{first_cls}"></i>{first}</span><span><i class="{second_cls}"></i>{second}</span></div>'


def panel(letter, title, contents):
    return f'<div class="figure-panel"><h4 class="panel-title"><span>{letter}</span>{title}</h4>{contents}</div>'


def figure(index, title, contents, caption):
    return (f'<figure class="paper-figure"><div class="figure-heading"><span class="fig-number">Fig. {index:02d}</span>'
            f'<h3>{title}</h3></div>{contents}<figcaption><div class="figure-caption-body">{caption}</div></figcaption></figure>')


def panels(*args, layout=""):
    return f'<div class="figure-panels {layout}">{"".join(args)}</div>'


def section(index, slug, label, title, lead, contents):
    return (f'<section class="paper-section" id="{slug}" aria-labelledby="{slug}-title"><div class="paper-section-head">'
            f'<div><div class="section-index">{index:02d} / {label}</div><h2 id="{slug}-title">{title}</h2></div>'
            f'<p>{lead}</p></div>{contents}</section>')


def explore(slug, title, contents):
    return (f'<details class="explore" id="{slug}-explore"><summary>{title}</summary>'
            f'<div class="explore-body" id="{slug}">{contents}</div></details>')


def extract(slug):
    body = re.search(fr'<section id="{slug}" class="act">\s*<div class="container">\s*'
                     r'<div class="act-header">.*?</p>\s*</div>(.*?)\s*</div>\s*</section>', original, re.S)[1]
    return body.strip()


def points(rows, key, get, factor=1):
    return [(row[key], row[get]*factor) for row in rows]


macro_curve = points(ablation, "alpha", "mean_r1", 100)
ja_curve = points(ablation, "alpha", "ja_r1", 100)
gap_curve = points(ablation, "alpha", "mean_match_delta")
alpha_ticks = [row["alpha"] for row in ablation]
xalpha = "Fraction of language offset removed (α)"
base = ablation[0]
centering_control = f'''
<div class="centering-control">
  <div class="centering-range">
    <div class="centering-label">
      <label for="centering-offset">Language offset removed</label>
      <span id="centering-percent" aria-hidden="true">0%</span>
    </div>
    <input id="centering-offset" type="range" min="{alpha_ticks[0]:g}" max="{alpha_ticks[-1]:g}"
           step="{alpha_ticks[1]-alpha_ticks[0]:g}" value="{alpha_ticks[0]:g}"
           aria-controls="centering-gap centering-r1">
  </div>
  <dl class="centering-values" aria-label="Results at the selected offset">
    <div><dt>Locale Δ cosine</dt><dd id="centering-locale">{base["mean_match_delta"]:.5f}</dd></div>
    <div><dt>Mean Recall@1</dt><dd id="centering-mean">{base["mean_r1"]:.2%}</dd></div>
    <div><dt>Japanese Recall@1</dt><dd id="centering-ja">{base["ja_r1"]:.2%}</dd></div>
  </dl>
</div>
'''
geometry_fig = figure(2, "Held-out language-offset removal", panels(
    panel("a", "Matching-locale advantage (Δ cosine)", trajectory("centering-gap",
          ("Matching-locale advantage under offset removal", "Mean difference falls from 0.01224 to 0.00155."),
          [("Locale advantage", gap_curve)], (0, 1), (0, .014), alpha_ticks, [0, .004, .008, .012], xalpha,
          lambda v: f"{v:g}", lambda v: number(v, 3),
          annotations=[(0, gap_curve[0][1], "0.01224", 8, -5, "start"),
                       (1, gap_curve[-1][1], "0.00155", -6, 16, "end")], centering=True)),
    panel("b", "Image retrieval (Recall@1, %)", trajectory("centering-r1",
          ("Held-out image retrieval under offset removal", "Mean Recall at one rises from 39.85 to 42.83 percent. Japanese Recall at one peaks at 43.39 percent at alpha 0.75."),
          [("36-language mean", macro_curve), ("Japanese", ja_curve)], (0, 1), (36, 45), alpha_ticks, [36, 38, 40, 42, 44],
          xalpha, lambda v: f"{v:g}", lambda v: number(v, 1),
          annotations=[(.75, ja_curve[3][1], "43.39", -5, -12, "middle"),
                       (1, macro_curve[-1][1], "42.83", -7, 16, "end")], centering=True) +
          legend("36-language mean", "Japanese"))) + centering_control,
    "Offsets were fitted on 1,800 images. Queries for the 1,800 held-out images were ranked against the full 3,600-image gallery.")

layer_ticks = [0, 3, 6, 9, 12]
layer_fig = figure(3, "From token embeddings to final representations", panels(
    panel("a", "Text language-ID probe (%)", trajectory("text-probe",
          ("Text language identification accuracy by layer", "Accuracy rises from chance at layer zero to 96.3 percent at layer one."),
          [("Language ID", points(text_layers, "layer", "lang_probe_acc_pos_last", 100))],
          (0, 12), (0, 106), layer_ticks, [0, 25, 50, 75, 100], "Text layer",
          yformat=lambda v: str(v), annotations=[(1, 96.3, "96.3 at L1", 5, 17, "start")], width=324)),
    panel("b", "Vision retrieval (360-way Recall@1, %)", trajectory("vision-recall",
          ("Vision retrieval by layer", "Recall at one reaches 51.9 percent at layer nine."),
          [("Recall@1", points(vision, "layer", "r1_360", 100))],
          (0, 12), (0, 68), layer_ticks, [0, 20, 40, 60], "Vision layer", guide=9,
          annotations=[(9, vision[9]["r1_360"]*100, "51.9", -6, -8, "end")], width=324)),
    panel("c", "Vision locale advantage (Δ cosine)", trajectory("vision-locale",
          ("Vision matching-locale advantage by layer", "The matching-locale gap is minus 0.00064 at layer nine and rises to 0.01098 at layer twelve."),
          [("Locale advantage", points(vision, "layer", "match_delta"))],
          (0, 12), (-.004, .0135), layer_ticks, [-.004, 0, .004, .008, .012], "Vision layer",
          yformat=lambda v: number(v, 3), guide=9,
          annotations=[(9, vision[9]["match_delta"], "−0.0006", -5, -12, "end")], width=324)),
    layout="triple"), "Intermediate vision representations were scored with the model’s output pooling on the 360-image layer-analysis sample. The dashed line marks vision layer 9.")

register_fig = figure(4, "Attention concentration and a masking intervention", panels(
    panel("a", "Mean MAP attention per patch", patch_heatmap() +
          '<div class="figure-legend"><span><i class="target-key"></i>16 highest-attention slots</span></div>'),
    panel("b", "Image retrieval (360-way Recall@1, %)", trajectory("register-masking",
          ("Recall after masking attention sinks", "At 32 patches, sink masking yields 63.09 percent Recall at one, versus 61.99 percent for control masking."),
          [("Attention sinks", points(knockout, "k_masked", "reg_r1", 100)),
           ("Random non-sink patches", points(knockout, "k_masked", "rand_r1", 100))],
          (0, 32), (61.8, 63.3), [0, 8, 16, 24, 32], [62, 62.4, 62.8, 63.2], "Masked patches",
          yformat=lambda v: number(v, 2), annotations=[(32, 63.086, "63.09", -3, -9, "end"),
                                                      (32, 61.991, "61.99", -3, -10, "end")],
          width=394, height=242) + legend("Attention sinks", "Random non-sink patches")), layout="patch-layout"),
    "Masking 32 of 256 slots removed 46.5% of pooling attention. Recall@1 rose from 62.20% to 63.09%, versus 61.99% averaged over five random non-sink masks.")

case = data["counterfactuals"]["cases"][0]
photo = next(item for item in data["cases"] if item["image_id"] == case["image_id"])
attribution = photo["attribution"]
photo_label = escape(attribution.get("author") or "XM3600 photograph")
photo_url = escape(attribution["url"], quote=True)
photo_license_url = escape(attribution["license"], quote=True)
photo_license_label = "CC BY 2.0"
case_chart = paired_plot("caption-probe",
    ("Fairlady Z image–caption scores by prompt condition", "English scores 0.14040 for the original caption, 0.13301 for the generic prompt, and 0.21462 for the named model. Japanese scores 0.18771, 0.12742 and 0.18239, respectively."),
    [(title, case["conditions"][key]["en"]["cosine"], case["conditions"][key]["local"]["cosine"])
     for title, key in [("Original captions", "original"), ("Generic car", "generic"), ("Named model", "specific")]],
    (.11, .23), [.12, .15, .18, .21], "Image–caption cosine similarity", ("English", "Japanese"))
case_fig = figure(5, "Fairlady Z caption counterfactual", panels(
    f'<div class="case-photo"><img id="paper-fairlady-photo" alt="Rear view of the white Nissan Fairlady Z photographed indoors" '
    f'width="320" height="320"><small><a href="{photo_url}">{photo_label}</a> · <a href="{photo_license_url}">{photo_license_label}</a></small></div>',
    '<div class="figure-panel">' + case_chart + legend("English", "Japanese", "dot-key", "square-key") + '</div>', layout="case-layout"),
    "Naming the model lifted English from 0.1404 to 0.2146, above the matched Japanese prompt at 0.1824. The generic and named captions are AI-assisted probes.")

faith_rows = [(label, faith[key]["mean_del_auc_over_random"], faith[key]["mean_ins_auc_over_random"])
              for label, key in [("Grid LIME", "grid_lime"), ("Chefer-MAP", "chefer_map"),
                                 ("Latent patch IG", "latent_ig"), ("Pixel IG", "pixel_ig")]]
faith_fig = figure(6, "Explanation methods under blur perturbations", (
    '<div class="faith-plot">' + paired_plot("faith-comparison",
        ("Deletion and insertion gains over random patch order", "Grid LIME has the highest mean gain on both metrics in the blur-fill benchmark of 360 image–caption pairs."),
        faith_rows, (0, .032), [0, .01, .02, .03], "Mean area gain over random", ("Deletion AOC", "Insertion AUC"), height=194) +
      legend("Deletion AOC", "Insertion AUC", "dot-key", "square-key") + '</div>'),
    "Higher values indicate greater sensitivity to patch order under this protocol. The sample comprises 36 random images × 10 languages. Grid LIME’s held-out local fit had R² below 0.50 on 141 of 360 targets.")

hero_figure = figure(1, "Centroid alignment across 36 languages", scatter(),
    "<strong>One point per language.</strong> Equality line dashed. Pearson <i>r</i> = 0.879.")
masthead = '''
<a href="#article" class="skip-link">Skip to the article</a>
<header class="paper-header" id="top">
  <div class="paper-width">
    <a class="paper-brand" href="#top"><strong>PRISM</strong><span>RESEARCH NOTE</span></a>
    <nav class="paper-nav" aria-label="Article sections">
      <a href="#geometry">Geometry</a><a href="#representations">Layers</a><a href="#interventions">Circuits</a>
      <a href="#examples">Cases</a><a href="#benchmark">Faithfulness</a><a href="#methods">Methods</a>
    </nav>
    <button id="theme-toggle" class="theme-control" type="button" aria-pressed="false">Dark mode</button>
  </div>
</header>
'''
intro = f'''
<header class="paper-intro">
  <div class="paper-intro-grid">
    <div>
      <div class="paper-kicker">Lost in Translation · Phase II</div>
      <h1 class="paper-title">Locale bias<br>in <em>SigLIP 2</em></h1>
      <p class="paper-byline"><strong>Jakob Schwarzmaier · William Johann Strouhal</strong><br>AI and Visualization · JKU Linz</p>
      <p class="paper-abstract">Why do captions score higher on images from their matching locale? Aligned text and image centroids account for most of the average gap. Removing the language offset on held-out data shrinks the gap while improving retrieval.</p>
    </div>
    {hero_figure}
  </div>
  <dl class="paper-stats">
    <div class="paper-stat"><dt>80.4%</dt><dd>of the mean locale gap accounted for by centroid alignment</dd></div>
    <div class="paper-stat"><dt>−87%</dt><dd>locale gap after full offset removal</dd></div>
    <div class="paper-stat"><dt>+2.98<sup>pp</sup></dt><dd>mean Recall@1 after full offset removal</dd></div>
  </dl>
</header>
'''
aperture = re.search(r'(<div class="aperture-wrap">.*?</div>\s*</div>)\s*</div>\s*<div class="kpi-strip"', original, re.S)[1]
aperture = aperture.replace("SPECTRAL LANGUAGE APERTURE (36 ORIGINAL CAPTIONS)", "Choose an image to compare 36 captions")
aperture = aperture.replace('id="hero-case-select"', 'id="hero-case-select" aria-label="Image for language overview"')
aperture = aperture.replace('id="hero-aperture"', 'id="hero-aperture" role="img" aria-label="Radial plot of image–caption score by language"')
landscape_tools, count = re.subn(
    r'<div class="row-gap"[^>]*>\s*<span[^>]*id="ablation-slider-lbl".*?</div>',
    '''<p class="paper-note" id="ablation-centering-link"><a href="#centering-offset">Adjust offset in Figure 2 ↑</a></p>
    <div class="row-gap" id="ablation-subspace-control" hidden>
      <label id="ablation-slider-lbl" for="ablation-slider">Removed language components</label>
      <input id="ablation-slider" type="range" min="0">
      <button id="ablation-opt-btn" class="btn btn-sm" type="button">Remove all 35</button>
    </div>''', extract("landscape"), count=1, flags=re.S,
)
assert count == 1
sections = [
    section(1, "geometry", "Geometry", "Centering reduces the locale gap",
            "Mean Recall@1 rose from 39.85% to 42.83% after centering. A separate 35-dimensional projection reduced the locale gap by 91%, with Recall@1 at 40.91%.",
            geometry_fig +
            explore("landscape", "Explore alignment, ablations and the 36 × 36 atlas", landscape_tools)),
    section(2, "representations", "Layers", "Language emerges before the locale gap",
            "The text probe reaches 96.3% language-ID accuracy at layer 1. In vision, retrieval is already at 51.9% by layer 9, where the locale gap is near zero.",
            layer_fig + explore("layers", "Explore layer trajectories and pooling heads", extract("layers"))),
    section(3, "interventions", "Circuits", "High-attention slots can be masked",
            "Sixteen patch positions occupy 6.25% of the grid and receive 40.7% of the mean pooling attention. Masking the highest-ranked slots slightly improves retrieval in this run.",
            register_fig + '<p class="paper-note">In the separate block ablation, mean-ablating text attention at layer 10 reduced the locale gap by 47% and raised Recall@1 by 0.73 points.</p>' +
            explore("circuits", "Explore all 48 block ablations and patch masking", extract("circuits"))),
    section(4, "examples", "Case study", "Caption detail can reverse the score gap",
            "XM3600 captions differ in specificity. On the Fairlady Z, the original Japanese caption names the car and the English caption describes it generically.",
            case_fig + explore("microscope", "Inspect 48 images and their image–text attributions", extract("microscope")) +
            explore("counterfactuals", "Compare eight caption counterfactuals", extract("counterfactuals")) +
            explore("caption-overview", "Browse all 36 caption scores by image", aperture)),
    section(5, "benchmark", "Faithfulness", "Attribution quality depends on the test",
            "Grid LIME leads the blur-fill deletion and insertion benchmark. Local surrogate fits vary considerably across targets.",
            faith_fig + explore("faithfulness", "Explore perturbation curves, agreement and verification", extract("faithfulness"))),
]
methods = '''
<section class="paper-methods" id="methods" aria-labelledby="methods-title">
  <div class="section-index">06 / Methods</div><h2 id="methods-title">Study scope</h2>
  <div class="paper-method-grid">
    <p><strong>Model.</strong> SigLIP 2 Base, 16-pixel patches at 256 px. Retrieval ranks images by image–text cosine similarity.</p>
    <p><strong>Dataset.</strong> Crossmodal-3600 (XM3600), with 3,600 images, 36 languages and 261,375 captions.</p>
    <p><strong>Locale gap.</strong> Within each language, compare paired image–caption cosine scores for matching-locale images and all other images. Average the mean differences across languages.</p>
    <p><strong>Limitations.</strong> Captions were authored independently. Locale is a sampling label, and patch perturbations may shift inputs outside the training distribution. Figures show point estimates.</p>
  </div>
</section>
'''

# Keep the application's embedded payload, DOM targets, and existing interactions.
markup = original.split(payload_start, 1)[0]
new_article = f'{masthead}<main id="article"><article class="paper-width paper-article">{intro}{"".join(sections)}{methods}</article></main>'
markup, count = re.subn(r'<header class="topbar">.*?</main>', lambda _: new_article, markup, flags=re.S)
assert count == 1
markup = markup.replace('data-theme="dark"', 'data-theme="light"', 1)
markup = re.sub(r'<title>.*?</title>', '<title>Locale bias in SigLIP 2 · PRISM</title>', markup, count=1)
markup = markup.replace('</style>', (root / "scripts" / "research_note.css").read_text() + '</style>', 1)
markup = markup.replace('<footer>', '<footer class="paper-footer">', 1)
markup = markup.replace('PRISM — Lost in Translation · Phase II (AI-Aided Track)', 'PRISM · Lost in Translation · AI-aided Phase II')
markup = markup.replace('View Photo Credits (48 Cohort Images)', 'Photo credits (48 images)')
markup = markup.replace('id="credits-toggle" class=', 'id="credits-toggle" aria-controls="credits-panel" aria-expanded="false" class=')
script = original.split(raw_payload, 1)[1]
script = re.sub(r'  function renderHeroKpis\(\) \{.*?^  }\n\n', '', script, count=1, flags=re.S|re.M)
script = script.replace('  renderHeroKpis();', f"  document.getElementById('paper-fairlady-photo').src = images['{photo['image_id']}'];")
script = script.replace("let currentTheme = 'dark';", "let currentTheme = document.documentElement.dataset.theme;")
script = script.replace("p.style.display = p.style.display === 'none' ? 'block' : 'none';",
                        "const show = p.style.display === 'none';\n"
                        "    p.style.display = show ? 'block' : 'none';\n"
                        "    document.getElementById('credits-toggle').setAttribute('aria-expanded', String(show));")
script = script.replace("themeBtn.textContent = currentTheme === 'dark' ? '☀ Projector Light' : '☾ Obsidian Dark';",
                        "themeBtn.setAttribute('aria-pressed', String(currentTheme === 'dark'));")
script = script.replace("document.getElementById('microscope').scrollIntoView({ behavior: 'smooth' });",
                        "document.getElementById('microscope-explore').open = true;\n"
                        "    document.getElementById('microscope-explore').scrollIntoView();")
script, count = re.subn(r'  // Causal Intervention Slider & Chart.*?(?=  function renderAblation\()', lambda _: '''
  // Figure 2 centering and the supplemental subspace ablation
  const centeringSlider = document.getElementById('centering-offset');
  const centeringCharts = ['centering-gap', 'centering-r1'].map(id => {
    const chart = document.getElementById(id);
    return {
      cursor: chart.querySelector('.centering-cursor'),
      dots: [...chart.querySelectorAll('[data-centering-alpha]')],
    };
  });
  const centeringReadout = ['percent', 'locale', 'mean', 'ja']
    .map(name => document.getElementById('centering-' + name));
  const abSlider = document.getElementById('ablation-slider');
  const subspaceControls = document.getElementById('ablation-subspace-control');
  const centeringLink = document.getElementById('ablation-centering-link');
  abSlider.max = landscape.subspace_ablation.length - 1;
  abSlider.value = abSlider.max;

  function updateCentering() {
    const alpha = centeringSlider.valueAsNumber;
    const step = landscape.centroid_shift_ablation.findIndex(d => d.alpha === alpha);
    const row = landscape.centroid_shift_ablation[step];
    for (const {cursor, dots} of centeringCharts) {
      for (const dot of dots) {
        const selected = Number(dot.dataset.centeringAlpha) === alpha;
        dot.classList.toggle('is-selected', selected);
        if (selected && dot.hasAttribute('cx')) {
          const x = dot.getAttribute('cx');
          cursor.setAttribute('x1', x);
          cursor.setAttribute('x2', x);
        }
      }
    }
    const values = [
      (row.alpha * 100).toFixed(0) + '%',
      row.mean_match_delta.toFixed(5),
      (row.mean_r1 * 100).toFixed(2) + '%',
      (row.ja_r1 * 100).toFixed(2) + '%',
    ];
    centeringReadout.forEach((element, index) => { element.textContent = values[index]; });
    const [percent, locale, mean, ja] = values;
    centeringSlider.setAttribute('aria-valuetext',
      `${percent} removed. Locale cosine gap ${locale}. Mean recall at one ${mean}, Japanese ${ja}.`);
    return step;
  }

  centeringSlider.addEventListener('input', () => {
    const step = updateCentering();
    if (state.ablationMode === 'centroid') {
      state.ablationStep = step;
      renderAblation();
    }
  });
  const ablationTabs = document.querySelectorAll('#ablation-mode .seg-btn');
  for (const button of ablationTabs) {
    button.addEventListener('click', () => {
      for (const tab of ablationTabs) tab.classList.toggle('active', tab === button);
      state.ablationMode = button.dataset.mode;
      const centering = state.ablationMode === 'centroid';
      subspaceControls.hidden = centering;
      centeringLink.hidden = !centering;
      state.ablationStep = centering ? updateCentering() : abSlider.valueAsNumber;
      renderAblation();
    });
  }
  abSlider.addEventListener('input', () => {
    state.ablationStep = abSlider.valueAsNumber;
    renderAblation();
  });
  document.getElementById('ablation-opt-btn').addEventListener('click', () => {
    abSlider.value = abSlider.max;
    state.ablationStep = abSlider.valueAsNumber;
    renderAblation();
  });
  updateCentering();

''', script, count=1, flags=re.S)
assert count == 1
script = script.replace("const sx = i => pl + (i / (arr.length - 1)) * (W - pl - pr);",
                        "const positions = arr.map(d => isCent ? d.alpha : d.k_removed / 35);\n"
                        "    const sx = i => pl + positions[i] * (W - pl - pr);")
script = script.replace("renderAllCanvases();\n})();", """renderAllCanvases();

  function revealLinkedPanel() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    const disclosure = target.closest('details.explore');
    if (disclosure && !disclosure.open) {
      disclosure.open = true;
      target.scrollIntoView();
    }
  }
  window.addEventListener('hashchange', revealLinkedPanel);
  revealLinkedPanel();
})();""")
replacements = {
    "The 36-Language Mechanistic Diagnostic Scatter": "Cross-language scatter",
    "36-Language Mechanistic Diagnostic Scatter": "Cross-language scatter",
    "Held-Out Causal Intervention (1,800 Fit / 1,800 Test)": "Held-out offset interventions",
    "36 × 36 Cross-Modal Matrix Atlas": "Cross-modal matrices",
    "Layer-Morphing 36-Language Constellation": "Language coordinates by layer",
    "Synchronized Layer-by-Layer Emergence Curves": "Layer measurements",
    "Inside SigLIP 2's 12-Head MAP Vision Pooling Probe — Emergent ViT Register Patches": "Attention by pooling head",
    "Dual-Encoder Causal Circuit Blueprint (48 Blocks)": "Mean ablation across 48 blocks",
    "Causal Specialization Quadrant": "Block effects on retrieval and locale score",
    "17.7× Outlier ViT Register Inspector": "Patch norm and attention maps",
    "Causal MAP-Head Register Knock-Out Simulator": "Masked-patch retrieval",
    "Verification Ledger &amp; Explicit Scientific Limitations": "Verification and limitations",
    "Progressive Deletion &amp; Insertion Faithfulness Curves (0% → 37.5% Area)": "Deletion and insertion curves",
    "geometric proof that cross-modal centroid alignment accounts for 80.4% of the locale boost (verified by held-out causal removal)": "an estimated 80.4% contribution from centroid alignment with separate held-out removal tests",
    "unmasks as disposable softmax attention sinks rather than semantic buffers": "tests by masking those positions at pooling time",
    "Blur Fill (OOD-Safer)": "Blur fill",
    "Gray Fill (Baseline)": "Gray fill",
}
for old, new in replacements.items():
    markup = markup.replace(old, new)
for old, new in {
    "raw corpus-wide lexical rarity does NOT explain cross-language variation in the locale advantage.": "The corpus-wide lexical rarity measure shows little association with the locale advantage.",
    "with <strong>ZERO locale advantage (Δ = −0.0006)</strong>": "with a locale advantage near zero (Δ = −0.0006)",
    "Knock Out Top-k Register Sinks (↑ +0.89 pt!)": "Attention-sink masking",
    "Random Normal Patches (↓ −0.21 pt)": "Random non-sink patch masking",
}.items():
    script = script.replace(old, new)
out = root / "output" / "SigLIP_Prism_Research_Note.html"
out.write_text(markup + payload_start + raw_payload + script)
print(f"{out.name}: {out.stat().st_size:,} bytes")
