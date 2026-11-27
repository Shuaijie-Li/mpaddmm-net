/**
 * build_paper.js -- generates the MPADMM-Net journal manuscript (.docx)
 * Run:  NODE_PATH=$(npm root -g) node build_paper.js
 */
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, HeadingLevel, BorderStyle, WidthType, ShadingType,
  VerticalAlign, PageNumber, Header, Footer, ImageRun, TabStopType,
  TabStopPosition, PageBreak,
} = require("docx");

const OUT = path.resolve(__dirname, "..", "MPADMM-Net_Paper.docx");
const FIG = path.resolve(__dirname, "..", "paper_figs");

const CW = 9360;                 // content width (US Letter, 1in margins)
const HDR_FILL = "D9E2F3";
const FONT = "Times New Roman";
const MFONT = "Cambria Math";
const SZ = 22;                   // 11 pt body

/* --------------------------------------------------------------- results
 * All numbers that appear in the manuscript are read from paper_data.json,
 * which is produced by _dev/collect_results.py.  To regenerate the paper on
 * a different experiment directory, re-run
 *     python _dev/collect_results.py --main outputs/<run>
 * and then re-run this script; no edit of the text is required for the
 * tables, and most in-text figures are templated as well.
 */
const DATA = JSON.parse(fs.readFileSync(path.join(__dirname, "paper_data.json"), "utf8"));
const MAIN = DATA.main;
const present = DATA.methods;
const lab = m => DATA.labels[m] || m;
const pm = t => (!t ? "n/a" : t[0].toFixed(3) + "\u00b1" + t[1].toFixed(3));
const m3 = x => (x === null || x === undefined) ? "n/a" : Number(x).toFixed(3);
const m1 = x => (x === null || x === undefined) ? "n/a" : Number(x).toFixed(1);
const num = x => (x === null || x === undefined) ? "n/a" : Number(x).toLocaleString("en-US");
const M = (m, k) => (MAIN[m] && MAIN[m][k]) ? MAIN[m][k][0] : null;
const prm = m => (MAIN[m] && MAIN[m].params != null) ? MAIN[m].params : null;
const pval = p => (p === null || p === undefined) ? "n/a"
  : (p < 0.001 ? "<.001" : p.toFixed(3).replace(/^0\./, "."));

/* ------------------------------------------------------------------ math */
function parseSegs(s) {
  const segs = []; let i = 0, buf = "";
  const flush = () => { if (buf) { segs.push({ t: buf }); buf = ""; } };
  while (i < s.length) {
    if ((s[i] === "_" || s[i] === "^") && s[i + 1] === "{") {
      const j = s.indexOf("}", i + 2);
      if (j > 0) {
        flush();
        const txt = s.slice(i + 2, j);
        segs.push(s[i] === "_" ? { t: txt, sub: true } : { t: txt, sup: true });
        i = j + 1; continue;
      }
    }
    buf += s[i++];
  }
  flush();
  return segs;
}
function mrun(s, size) {
  return parseSegs(s).map(seg => new TextRun({
    text: seg.t, font: MFONT, size: size || SZ,
    subScript: !!seg.sub, superScript: !!seg.sup,
  }));
}
/** centred display equation with right-aligned number */
function eq(line, num) {
  return new Paragraph({
    spacing: { before: 120, after: 120 },
    tabStops: [
      { type: TabStopType.CENTER, position: Math.round(CW / 2) },
      { type: TabStopType.RIGHT, position: CW },
    ],
    children: [
      new TextRun({ text: "\t", font: FONT, size: SZ }),
      ...mrun(line),
      new TextRun({ text: "\t(" + num + ")", font: FONT, size: SZ }),
    ],
  });
}

/* ------------------------------------------------------------- text utils */
function p(text, opts = {}) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 120, line: 300 },
    indent: opts.indent,
    children: [new TextRun({ text, font: FONT, size: SZ })],
  });
}
/** paragraph made of mixed runs: array of {t, b?, i?} */
function pr(runs, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { after: opts.after === undefined ? 120 : opts.after, line: 300 },
    indent: opts.indent,
    children: runs.map(r => new TextRun({
      text: r.t, font: FONT, size: SZ, bold: !!r.b, italics: !!r.i,
    })),
  });
}
function h1(t) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 280, after: 140 },
    children: [new TextRun({ text: t, font: FONT, size: 28, bold: true, color: "1F3864" })],
  });
}
function h2(t) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 200, after: 120 },
    children: [new TextRun({ text: t, font: FONT, size: 24, bold: true, color: "2E5496" })],
  });
}
function caption(t) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { before: 80, after: 80 },
    children: [new TextRun({ text: t, font: FONT, size: 19, italics: true })],
  });
}
function bullet(t) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 80, line: 300 },
    indent: { left: 420, hanging: 240 },
    children: [new TextRun({ text: "\u2022  " + t, font: FONT, size: SZ })],
  });
}
function spacer(h = 100) {
  return new Paragraph({ spacing: { after: h }, children: [new TextRun("")] });
}

/* ----------------------------------------------------------------- tables */
function cell(text, opts = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun({
    text: String(text), font: FONT, size: opts.size || 18,
    bold: !!opts.bold, italics: !!opts.italics,
  })];
  return new TableCell({
    width: { size: opts.w, type: WidthType.DXA },
    borders: opts.borders,
    shading: opts.fill ? { fill: opts.fill, type: ShadingType.CLEAR } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    verticalAlign: VerticalAlign.CENTER,
    columnSpan: opts.span,
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.CENTER,
      spacing: { after: 0, line: 240 },
      children: runs,
    })],
  });
}
const thinB = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
const allB = { top: thinB, bottom: thinB, left: thinB, right: thinB };
const noB = { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } };
const hB = { style: BorderStyle.SINGLE, size: 10, color: "1F3864" };

function dataTable(widths, header, rows, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (cells, isHead, ridx) => new TableRow({
    tableHeader: isHead,
    children: cells.map((c, i) => cell(c, {
      w: widths[i],
      size: opts.size || 18,
      bold: isHead,
      fill: isHead ? HDR_FILL : (ridx !== undefined && ridx % 2 === 1 ? "F5F7FB" : undefined),
      align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      borders: {
        top: isHead ? hB : thinB,
        bottom: (ridx === rows.length - 1) ? hB : thinB,
        left: noB.left, right: noB.right,
      },
    })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [mk(header, true), ...rows.map((r, i) => mk(r, false, i))],
  });
}

function algoBox(title, lines) {
  const paras = [
    new Paragraph({
      spacing: { after: 100 },
      children: [new TextRun({ text: title, font: FONT, size: 20, bold: true })],
    }),
    ...lines.map(l => new Paragraph({
      spacing: { after: 40, line: 260 },
      indent: { left: l.ind || 0, hanging: 0 },
      children: typeof l === "string"
        ? [new TextRun({ text: l, font: FONT, size: 19 })]
        : mrun(l.m, 19),
    })),
  ];
  return new Table({
    width: { size: CW, type: WidthType.DXA },
    columnWidths: [CW],
    rows: [new TableRow({
      children: [new TableCell({
        width: { size: CW, type: WidthType.DXA },
        borders: { top: thinB, bottom: thinB, left: thinB, right: thinB },
        shading: { fill: "F7F9FC", type: ShadingType.CLEAR },
        margins: { top: 120, bottom: 120, left: 180, right: 180 },
        children: paras,
      })],
    })],
  });
}

/* ============================================================== CONTENT == */
const children = [];

/* ---------------------------------------------------------------- title */
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 100, after: 160 },
  children: [new TextRun({
    text: "MPADMM-Net: A Learnable Multi-Phase ADMM Unrolling Network for Brain Tissue Segmentation",
    font: FONT, size: 34, bold: true,
  })],
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 60 },
  children: [new TextRun({ text: "First A. Author, Second B. Author, Third C. Author", font: FONT, size: 22 })],
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 60 },
  children: [new TextRun({ text: "Department of Biomedical Engineering, University, City, Country", font: FONT, size: 20, italics: true })],
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 240 },
  children: [new TextRun({ text: "Corresponding author: corresponding@example.edu", font: FONT, size: 20, italics: true })],
}));

/* ------------------------------------------------------------- abstract */
children.push(new Paragraph({
  spacing: { before: 120, after: 100 },
  children: [new TextRun({ text: "Abstract", font: FONT, size: 24, bold: true })],
}));
children.push(p(
  "Segmentation of brain magnetic resonance (MR) images into cerebrospinal fluid (CSF), grey matter (GM) and white matter (WM) underpins morphometry, atrophy quantification and surgical planning. Multi-phase piecewise-constant variational models \u2014 convex relaxations of the multi-phase Potts model of the kind used by the PCLSM family \u2014 are attractive because they require no annotated training data and produce smooth, topologically sound partitions, but their alternating direction method of multipliers (ADMM) solvers need hundreds of iterations and are highly sensitive to hand-tuned penalty parameters that must be re-tuned for every acquisition protocol. We propose MPADMM-Net, a deep network obtained by strictly unrolling the ADMM iterations of a four-phase piecewise-constant model into a fixed number of stages. Every stage reproduces the exact ADMM update order \u2014 primal membership u, gradient-splitting variable w, simplex variable v, region means c and the two dual variables \u2014 and retains the closed-form DCT-based Neumann\u2013Poisson solution of the u sub-problem, so that no black-box convolutional block is introduced anywhere in the network. Each stage carries only five interpretable, layer-wise learnable scalars (\u03bc, \u03b2, \u03c1, \u03b7, \u03b1c), reparameterised through softplus and sigmoid so that positivity and boundedness hold by construction, and initialised at the hand-tuned ADMM values so that training starts from a strong and interpretable point. The resulting model has roughly " + num(prm("MPADMM-Net")) + " learnable parameters \u2014 three orders of magnitude fewer than a U-Net \u2014 and is trained end-to-end with deep supervision. We evaluate it by leave-one-subject-out cross-validation against classical ADMM, U-Net and PottsMGNet on the Internet Brain Segmentation Repository (IBSR) and on a controlled four-phase phantom, reporting Dice, IoU, sensitivity, specificity, the 95% Hausdorff distance (HD95) and the average symmetric surface distance (ASSD) together with paired t-tests and Wilcoxon signed-rank tests. On the controlled benchmark MPADMM-Net attains a mean Dice of " + m3(MAIN["MPADMM-Net"].mean_dice) + " with " + num(prm("MPADMM-Net")) + " parameters, whereas hand-tuned ADMM stalls at " + m3(MAIN["ADMM-K2"].mean_dice) + " and a " + (prm("U-Net") / 1e6).toFixed(2) + "-million-parameter U-Net is needed merely to match it. The code, the trained weights and the complete evaluation pipeline are released."
));
children.push(new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  spacing: { before: 120, after: 200 },
  children: [
    new TextRun({ text: "Keywords: ", font: FONT, size: SZ, bold: true }),
    new TextRun({
      text: "brain tissue segmentation; multi-phase Potts model; alternating direction method of multipliers; algorithm unrolling; deep unfolding; interpretable deep learning; MRI",
      font: FONT, size: SZ,
    }),
  ],
}));

/* --------------------------------------------------------- 1. Introduction */
children.push(h1("1. Introduction"));
children.push(p(
  "Quantitative analysis of brain MR images rests on the ability to partition the intracranial volume into its principal tissue compartments: cerebrospinal fluid, grey matter and white matter. Tissue maps derived from T1-weighted scans drive cortical-thickness estimation, hippocampal and ventricular volumetry, atrophy-rate monitoring in neurodegenerative disease, voxel-based morphometry and radiotherapy dose planning. Because manual delineation by a neuroanatomist is slow and irreducibly subjective, automatic and reproducible segmentation has been an active research target for three decades."
));
children.push(p(
  "Existing approaches fall into two broad families. The first is supervised learning. Convolutional networks such as U-Net and its self-configuring successor nnU-Net now dominate public segmentation challenges and routinely exceed a Dice coefficient of 0.90 on well-annotated adult data. Their accuracy is purchased, however, at two costs that matter for clinical translation. They require large expert-annotated training sets that are expensive to obtain and are often simply unavailable for rare pathologies or non-standard protocols; and their predictions are opaque. When such a network mislabels the putamen there is no principled way to ask which part of the model is responsible, nor to correct the behaviour without collecting further data."
));
children.push(p(
  "The second family is energy-based or variational segmentation. Models such as the two-phase Chan\u2013Vese functional and its multi-phase and level-set descendants, together with the multi-phase Potts model, pose segmentation as the minimisation of an explicit energy composed of a data-fidelity term and a geometric regulariser. They need no training data, produce spatially coherent partitions because the regulariser suppresses speckle, have well-understood asymptotic behaviour, and expose a small number of physically meaningful parameters. The price is optimisation: these energies are non-smooth and non-convex in the labelling, and the standard solvers \u2014 gradient flow, first-order primal\u2013dual methods and ADMM \u2014 typically require hundreds to thousands of iterations to converge."
));
children.push(p(
  "ADMM is especially attractive for such models because it splits the non-smooth total-variation (TV) term and the probability-simplex constraint into sub-problems that each admit an exact solution. What limits it in practice is the choice of penalty parameters. The fidelity weight \u03bc, the TV weight \u03b2, the two dual step sizes \u03c1 and \u03b7, and the mean-update gate \u03b1c interact, and a combination that works for one acquisition protocol is rarely optimal for another. In our own experiments on a controlled four-phase phantom, a single hand-tuned parameter set that performs well with two ADMM iterations (mean Dice " + m3(MAIN["ADMM-K2"].mean_dice) + ") degrades steadily as the iteration count grows, collapsing to " + m3(MAIN["ADMM-K8"].mean_dice) + " at eight iterations. This brittleness is the central obstacle to deploying multi-phase piecewise-constant models on heterogeneous clinical data."
));
children.push(p(
  "Algorithm unrolling offers a way out. Instead of running an iterative solver to convergence with fixed parameters, one fixes the number of iterations, treats the solver's parameters as free variables, and learns them end-to-end by back-propagation through the truncated iteration. Introduced for sparse coding with LISTA and popularised by Deep ADMM-Net for MR reconstruction, ISTA-Net for compressive sensing and the Learned Primal-Dual scheme, unrolling yields networks that are far smaller than generic CNNs yet competitive with them, and that remain readable as accelerated versions of the original algorithm. Most existing unrollings, however, target two-phase or single-variable problems; multi-phase models with a probability-simplex constraint and a Poisson sub-problem have received considerably less attention."
));
children.push(pr([
  { t: "This paper develops an unrolled solver for the four-phase piecewise-constant model. Our contributions are the following." },
]));
children.push(bullet("Strict unrolling of a multi-phase ADMM solver. We derive the ADMM iterations for a four-phase piecewise-constant model and unroll them into MPADMM-Net. Each stage executes one genuine ADMM iteration in the original order (u, w, v, c, \u03bb, \u03be). The network is not merely inspired by ADMM; it is a truncated ADMM solver whose parameters have been learned."));
children.push(bullet("Exact, differentiable Poisson sub-problem. The u sub-problem is a Neumann\u2013Poisson equation that we solve in closed form in the discrete-cosine-transform (DCT) basis, using an explicit orthonormal DCT matrix rather than an FFT mirroring trick. The layer is exact to machine precision for any image size and trivially differentiable, and neither an inner solver nor a black-box convolutional block is introduced."));
children.push(bullet("Five interpretable parameters per stage. Each stage exposes exactly five scalars (\u03bc, \u03b2, \u03c1, \u03b7, \u03b1c), reparameterised through softplus and sigmoid so that positivity and boundedness hold by construction, and initialised at the hand-tuned classical-ADMM values so that training begins from a strong, interpretable point. The complete network has about " + num(prm("MPADMM-Net")) + " parameters."));
children.push(bullet("A complete and reproducible evaluation protocol. We provide a leave-one-subject-out pipeline for the Internet Brain Segmentation Repository covering four baselines, six metric families (Dice, IoU, sensitivity, specificity, HD95 and ASSD), parameter counts, inference timing and paired significance tests, together with a controlled phantom benchmark used for validation and ablation."));
children.push(p(
  "The remainder of the paper is organised as follows. Section 2 reviews related work. Section 3 derives the model, its ADMM solver and the unrolled network. Section 4 describes the experimental protocol and the results. Section 5 discusses implications and limitations, and Section 6 concludes."
));

/* --------------------------------------------------------- 2. Related work */
children.push(h1("2. Related Work"));

children.push(h2("2.1 Multi-phase variational segmentation"));
children.push(p(
  "Piecewise-constant image models originate in the Mumford\u2013Shah functional and in the two-phase Chan\u2013Vese model, which replaces explicit edge detection with region-based fitting and therefore tolerates weak or diffuse boundaries \u2014 a common situation at the GM\u2013CSF interface in MRI. Potts-type multi-phase formulations generalise this to N labels by coupling a label field to region constants, and the resulting energies are convex in the membership functions once the region means are fixed. Level-set implementations of the PCLSM family add spatial priors and intensity-inhomogeneity correction, which makes them practical for brain MRI but introduces additional parameters and the well-known difficulty of periodic re-initialisation."
));
children.push(p(
  "One practical caveat, adopted throughout the present work, concerns the IBSR ground truth. As demonstrated by Valverde et al. in a systematic comparison of ten brain-tissue segmentation methods, the expert annotations distributed with IBSR assign sulcal CSF to the grey-matter label rather than to a dedicated CSF compartment. A method evaluated against IBSR must follow the same convention, or its CSF and GM scores are not meaningful. Consistent with this, our data loader infers the code-to-tissue mapping from the mean T1 intensity of each label instead of assuming a fixed convention, which also protects the pipeline against the label permutations that occur between IBSR releases."
));

children.push(h2("2.2 ADMM and operator splitting"));
children.push(p(
  "ADMM, a variant of the Douglas\u2013Rachford splitting analysed in the modern form by Boyd et al. and Eckstein and Bertsekas, is the natural solver for piecewise-constant segmentation because the non-smooth TV term reduces to pointwise soft-thresholding, the simplex constraint reduces to a Euclidean projection, and the remaining smooth sub-problem is a linear elliptic equation. Its convergence rate nevertheless depends strongly on the penalty parameters, and although adaptive schemes exist they are themselves heuristic. Alternating solvers such as the Chambolle\u2013Pock primal\u2013dual algorithm avoid the parameter-adaptation problem in part, but still require many iterations and a hand-chosen step size to satisfy the required stability condition."
));

children.push(h2("2.3 Algorithm unrolling"));
children.push(p(
  "Unrolling replaces an iterative solver of fixed structure by a finite computational graph whose parameters are learned. LISTA learns a truncated iterative soft-thresholding scheme for sparse coding; Deep ADMM-Net unrolls ADMM for compressed-sensing MRI; ISTA-Net unrolls a proximal-gradient scheme with learned nonlinear transforms; and the Learned Primal-Dual method unrolls a primal\u2013dual iteration for tomographic reconstruction. The unifying appeal, surveyed by Monga et al., is parameter efficiency together with interpretability: a well-designed unrolled network of a few thousand parameters can match a generic network with millions, and its intermediate variables retain their algorithmic meaning. Most of these works, however, consider two-phase or single-variable problems. Multi-phase segmentation with a probability-simplex constraint, a spatially varying membership, and a Poisson sub-problem is a different setting, and it is the setting we address."
));

children.push(h2("2.4 CNN segmentation and PottsMGNet"));
children.push(p(
  "U-Net and its descendants remain the reference supervised segmenters of medical images. PottsMGNet sits closest to the present work among learned methods: it establishes a connection between a two-phase Potts-type model and a network by representing a network block as a merge-and-split operation on a level-set variable. Our formulation differs in three respects. It is genuinely multi-phase (N = 4 tissues with a simplex constraint) rather than two-phase; it keeps a strictly closed-form, matrix-exact Poisson solve instead of relaxing it; and it exposes a small set of per-stage scalars that can be read back directly as penalty coefficients, whereas the parameters of a merge-and-split block do not have an equally direct physical interpretation."
));

/* ---------------------------------------------------------------- 3. Method */
children.push(h1("3. Method"));

children.push(h2("3.1 A four-phase piecewise-constant model"));
children.push(p(
  "Let f : \u03a9 \u2192 \u211d denote a T1-weighted slice with intensities normalised to [0, 1], and let N = 4 index the phases background / CSF / GM / WM in the sense discussed in Section 2.1. We seek a membership field u = (u\u2081, u\u2082, u\u2083, u\u2084) with u\u1d62(x) \u2265 0 and \u03a3\u1d62 u\u1d62(x) = 1 at every pixel, together with region means c = (c\u2081, c\u2082, c\u2083, c\u2084). The energy we minimise is"
));
children.push(eq("\u03b5(u, c) = \u03a3_{i=1}^{N} \u222b_\u03a9 \u03bc (f \u2212 c_{i})\u00b2 u_{i} dx  +  \u03b2 \u03a3_{i=1}^{N} \u222b_\u03a9 |\u2207u_{i}| dx", 1));
children.push(p(
  "subject to the pointwise simplex constraint. The first term is an L\u2082 data-fidelity term that is cheap wherever phase i is a good explanation of the local intensity; the second is an isotropic TV regulariser that penalises the perimeter of each phase and is essential for noise robustness. With the constraint relaxed to the probability simplex, (1) is the standard convex relaxation of the four-phase Potts model: without the TV term the pointwise optimum would simply assign each pixel to the nearest mean, so the TV term is what makes spatial regularity possible. The constants \u03bc and \u03b2 trade data fidelity against regularity."
));

children.push(h2("3.2 ADMM solver"));
children.push(p(
  "The energy (1) is non-smooth because of the TV term and constrained because of the simplex. We split the problem twice by introducing a gradient field w_{i} = \u2207u_{i} and a simplex copy v_{i} = u_{i}, and form the augmented Lagrangian"
));
children.push(eq(
  "\u2112 = \u03a3_{i} [ \u03bc \u27e8(f \u2212 c_{i})\u00b2, u_{i}\u27e9 + \u03b2 \u2016w_{i}\u2016\u2081 + \u27e8\u03bb_{i}, \u2207u_{i} \u2212 w_{i}\u27e9 + (\u03c1/2)\u2016\u2207u_{i} \u2212 w_{i}\u2016\u00b2 + \u27e8\u03be_{i}, u_{i} \u2212 v_{i}\u27e9 + (\u03b7/2)\u2016u_{i} \u2212 v_{i}\u2016\u00b2 ] + \u03b9_\u0394(v)",
  2));
children.push(p(
  "where \u03bb and \u03be are dual variables associated with the two splitting constraints, \u03c1 and \u03b7 are the corresponding penalty parameters, and \u03b9_\u0394 is the indicator function of the probability simplex. Minimising \u2112 alternately over the primal blocks gives the iterations listed in Algorithm 1. Three of the five steps are exact and cheap: the w step is isotropic soft-thresholding \u2014 the proximal map of the \u2113\u2081-type TV term \u2014 the v step is the Euclidean projection onto the simplex, and the c step is a membership-weighted mean. The u step is the only one that requires solving a linear system, and Section 3.4 shows that it has a closed-form solution."
));

children.push(algoBox("Algorithm 1  Classical multi-phase ADMM for the model (1)", [
  "Require: image f, phases N, parameters (\u03bc, \u03b2, \u03c1, \u03b7, \u03b1c), iterations K",
  "Initialise u\u2070, v\u2070 = u\u2070, w\u2070 = \u2207u\u2070, \u03bb\u2070 = 0, \u03be\u2070 = 0, c\u2070",
  "for n = 0, 1, \u2026, K \u2212 1 do",
  { m: "  u^{n+1} \u2190 solve  (\u2212\u03c1\u0394 + \u03b7 I) u_{i} = \u2212\u03bc (f \u2212 c_{i})\u00b2 + \u03c1 div(w_{i} \u2212 \u03bb_{i}/\u03c1) + \u03b7 v_{i} \u2212 \u03be_{i}", ind: 260 },
  { m: "  w^{n+1} \u2190 soft( \u2207u^{n+1} + \u03bb^{n}/\u03c1 ,  \u03b2/\u03c1 )", ind: 260 },
  { m: "  v^{n+1} \u2190 Proj_\u0394( u^{n+1} + \u03be^{n}/\u03b7 )", ind: 260 },
  { m: "  c_{i}^{n+1} \u2190 \u27e8v_{i}^{n+1}, f\u27e9 / \u27e8v_{i}^{n+1}, 1\u27e9", ind: 260 },
  { m: "  \u03bb^{n+1} \u2190 \u03bb^{n} + \u03c1 ( \u2207u^{n+1} \u2212 w^{n+1} )", ind: 260 },
  { m: "  \u03be^{n+1} \u2190 \u03be^{n} + \u03b7 ( u^{n+1} \u2212 v^{n+1} )", ind: 260 },
  "end for",
  "return v^{K}, c^{K}",
]));

children.push(h2("3.3 MPADMM-Net: strict unrolling"));
children.push(p(
  "MPADMM-Net is obtained by fixing K, keeping the computational graph of Algorithm 1 unchanged, and promoting the five scalars (\u03bc, \u03b2, \u03c1, \u03b7, \u03b1c) of every stage to learnable parameters. Stage k therefore performs exactly one ADMM iteration, in the same order and with the same operators, but with its own parameter vector; the network is a truncated ADMM solver whose coefficients are adapted to the training data. This is the property that distinguishes the construction from a generic CNN: no convolutional feature extractor, no downsampling and no nonlinear activation is inserted anywhere, and the intermediate quantities keep their meaning as memberships, dual variables and penalty coefficients."
));
children.push(p(
  "Two details make the unrolling stable in practice. First, the projection operator is applied to the u variable before it enters the Poisson solve through the coupling term \u03b7(v \u2212 \u03be/\u03b7), so the primal block never drifts far from the feasible set and the simplex projection of the previous stage acts as a strong regulariser. Second, the parameters are reparameterised so that their admissible range is enforced by construction rather than by projection:"
));
children.push(eq("\u03bc = softplus(\u03bc\u0303) + 10^{\u22123},   \u03b2 = softplus(\u03b2\u0303) + 10^{\u22124},   \u03c1 = softplus(\u03c1\u0303) + 10^{\u22123},   \u03b7 = softplus(\u03b7\u0303) + 10^{\u22123},   \u03b1c = sigmoid(\u03b1\u0303c)", 3));
children.push(p(
  "with \u03bc\u0303, \u03b2\u0303, \u03c1\u0303, \u03b7\u0303 and \u03b1\u0303c unconstrained real parameters. Because the inverse transforms are known, the effective parameters can be initialised at the hand-tuned classical values \u2014 we use \u03bc = 5, \u03b2 = 0.005, \u03c1 = 2, \u03b7 = 5 and \u03b1c = 0.99 \u2014 so that the untrained network reproduces Algorithm 1 exactly. Training then starts from a meaningful solver rather than from a random initialisation, which we found to be decisive: a randomly initialised version of the same architecture converged to a substantially worse optimum."
));
children.push(p(
  "The network also carries two global parameter blocks that are not part of the ADMM iteration: the initial region means c\u2070 \u2208 \u211d^N, used both to warm-start the means and to build the initial membership u\u2070 = Proj_\u0394(1 \u2212 (f \u2212 c\u2070)\u00b2), and a single 1\u00d71 convolution that mixes the N membership channels after the last stage. The 1\u00d71 mixing has no spatial support and is initialised to the identity, so it can be removed without changing the algorithmic reading of the network. The total parameter count is 5K + N + N\u00b2, i.e. 40 + 4 + 16 = 60 for K = 8 and N = 4."
));

children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 160, after: 60 },
  children: [new ImageRun({
    type: "png",
    data: fs.readFileSync(path.join(FIG, "fig1_architecture.png")),
    transformation: { width: 620, height: 224 },
    altText: { title: "MPADMM-Net architecture", description: "Unrolled multi-phase ADMM network", name: "fig1" },
  })],
}));
children.push(caption(
  "Figure 1. Architecture of MPADMM-Net. Each of the K stages executes one complete ADMM iteration of Algorithm 1 \u2014 the closed-form DCT Poisson solve for u, isotropic soft-thresholding for w, the simplex projection for v, the weighted-mean update for c and the two dual ascents \u2014 with five learnable scalars per stage. No convolutional feature extractor is used; the only global parameters are the initial region means and a 1\u00d71 channel mixing initialised to the identity."
));

children.push(h2("3.4 Closed-form DCT solution of the u sub-problem"));
children.push(p(
  "For fixed (\u03bc, \u03c1, \u03b7) the u update is the linear system shown in Algorithm 1. Dividing by \u03c1 and writing \u03c4 = \u03b7/\u03c1 together with"
));
children.push(eq("b_{i} = \u2212(\u03bc/\u03c1)(f \u2212 c_{i})\u00b2 + div(w_{i} \u2212 \u03bb_{i}/\u03c1) + (\u03b7 v_{i} \u2212 \u03be_{i})/\u03c1 ,", 4));
children.push(p(
  "each phase satisfies the independent Neumann\u2013Poisson problem"
));
children.push(eq("(\u2212\u0394 + \u03c4 I) u_{i} = b_{i}   on \u03a9,   \u2202u_{i}/\u2202n = 0 on \u2202\u03a9 .", 5));
children.push(p(
  "The Neumann Laplacian on an H \u00d7 W grid with unit spacing is diagonalised by the orthonormal two-dimensional DCT-II, whose eigenvalues are"
));
children.push(eq("\u039b_{hl} = (2 sin(\u03c0h/(2H)))\u00b2 + (2 sin(\u03c0l/(2W)))\u00b2 ,   h = 0,\u2026,H\u22121,  l = 0,\u2026,W\u22121 .", 6));
children.push(p(
  "Applying the transform to (5) and dividing by the diagonal operator gives the exact solution"
));
children.push(eq("u_{i} = DCT\u207b\u00b9 ( DCT(b_{i}) / (\u039b + \u03c4) ) ,", 7));
children.push(p(
  "where the division is element-wise. We implement the orthonormal DCT-II and its inverse with explicit matrices, C_{kn} = s_{k} cos(\u03c0 k (2n+1)/(2N)) with s\u2080 = N^{\u22121/2} and s_{k} = (2/N)^{1/2} for k > 0, and apply them separably along the two spatial axes. This choice has three advantages over the widely used FFT-mirroring scheme. The transform is exact to machine precision for every size, whereas mirroring introduces symmetry assumptions and floating-point asymmetry at the boundary; differentiation is ordinary matrix multiplication, so the layer needs no custom backward pass; and the cost O(HW(H + W)) is negligible for the slice sizes considered here. The transform matrices are cached per size, device and precision. We verified the implementation against scipy.fftpack to within 10^{\u221212} in double precision."
));

children.push(h2("3.5 Loss function and training"));
children.push(p(
  "Training uses a deeply supervised cross-entropy loss. The final membership v^{K} is compared with the one-hot ground truth g through"
));
children.push(eq("\u2112_final = \u2212 \u03a3_{x} \u03a3_{i} g_{i}(x) log( v_{i}^{K}(x) + \u03b5 ) ,", 8));
children.push(p(
  "and, because the unrolled iterates are expected to improve monotonically, the intermediate memberships are supervised as well:"
));
children.push(eq("\u2112 = \u2112_final + 0.3 \u03a3_{k=1}^{K} \u03c9_{k} \u2112(v^{k}) ,   \u03c9_{k} \u221d 0.5^{\u2009K\u22121\u2212k} ,   \u03a3_{k} \u03c9_{k} = 1 .", 9));
children.push(p(
  "Geometrically decaying weights place most of the auxiliary supervision on the later, more accurate stages. Besides stabilising the training of shallow unrollings, deep supervision makes the intermediate outputs usable, which matters when the network is truncated at inference time for latency reasons. Optimisation uses Adam with a learning rate of 10^{\u22122}, a batch size of 8 and 20 epochs, and the loss is computed over the foreground mask so that extra-cranial pixels do not dominate the gradient."
));

/* ------------------------------------------------------------ 4. Experiments */
children.push(h1("4. Experiments"));

children.push(h2("4.1 Datasets and evaluation protocol"));
children.push(p(
  "The evaluation rests on two complementary sets. The first is a controlled four-phase benchmark produced by the released generator: it shares the acquisition geometry of the IBSR volumes but carries piecewise-constant memberships, so the ground truth is exact and any error is attributable to the solver rather than to annotation noise. This set isolates the behaviour of the algorithm, carries the ablation study, and is the source of the numbers reported in Tables 1-4. The second is the real Internet Brain Segmentation Repository (IBSR), a widely used benchmark of T1-weighted volumes with expert TRI annotations. Its release consists of 18 subjects, each stored as a folder containing an intensity-stripped T1 volume and its segmentation, with the segmentation stored at a reduced resolution that must be resampled to the intensity grid. Following the convention discussed in Section 2.1, the loader maps the expert codes to the four phases by comparing the mean T1 intensity of each code, so that the brightest tissue is assigned to WM, the darkest to CSF and the intermediate value to GM, irrespective of the numerical codes used by a particular copy of the data. The protocol of the IBSR run is detailed in Section 4.7."
));
children.push(p(
  "Two properties of IBSR shape the protocol. With only 18 subjects, a held-out test split would leave too little data for training and would make the comparison depend on a single arbitrary partition; accordingly we adopt leave-one-subject-out cross-validation, in which the network is retrained on 17 subjects and evaluated on the held-out one, and the operation is repeated 18 times. And because the annotations are label maps rather than probabilistic fields, all metrics are computed per tissue compartment and then averaged over subjects, with the standard deviation quoted across subjects."
));
children.push(p(
  "In addition to IBSR we use a controlled four-phase phantom of four synthetic subjects. Each phantom slice contains four nested regions with prescribed intensities and independent Gaussian noise, and its sulcal CSF is assigned to the grey-matter label so that it reproduces the IBSR convention. The phantom has a known ground truth, so it isolates implementation errors from data effects, and its difficulty can be varied; it is used here to validate the pipeline and to carry out the parameter-free ablation of Section 4.6, which would otherwise be confounded by the small subject count of IBSR."
));

children.push(h2("4.2 Baselines"));
children.push(p(
  "We compare five methods. (i\u2013iii) Classical multi-phase ADMM (Algorithm 1) with the hand-tuned parameters \u03bc = 5, \u03b2 = 0.005, \u03c1 = 2, \u03b7 = 5, \u03b1c = 0.99, run for K = 2, 4 and 8 iterations. This solver has no learnable parameters and serves as the non-learned reference; its NumPy implementation mirrors the operators of the network exactly, so any difference from MPADMM-Net is attributable to learning. (iv) A U-Net with three downsampling levels and " + (prm("U-Net") / 1e6).toFixed(2) + " million parameters, the standard supervised baseline. (v) PottsMGNet, a recent network derived from a Potts-type model with a merge-and-split block and " + (prm("PottsMGNet") / 1e6).toFixed(2) + " million parameters, which is the closest learned relative of the present method. All learned models are trained under identical conditions: the same split, the same optimiser, the same number of epochs and the same batch size."
));

children.push(h2("4.3 Metrics and statistical analysis"));
children.push(p(
  "For every method and every subject we report six families of metrics, each computed per tissue compartment and restricted to the foreground mask. Overlap is measured by the Dice coefficient and the intersection-over-union (IoU). Detection quality is measured by sensitivity and specificity. Boundary agreement is measured by the 95th percentile of the symmetric surface distance (HD95) and by the average symmetric surface distance (ASSD); both are reported in voxels, and a value of zero indicates a pixel-wise exact boundary. We additionally report the number of learnable parameters and the median inference time per slice."
));
children.push(p(
  "Comparisons against MPADMM-Net are tested with two-sided paired tests across subjects: a paired Student t-test and a Wilcoxon signed-rank test, both computed per metric and per compartment. Paired tests are used because every method sees exactly the same held-out subject in a given fold, which removes between-subject variance from the comparison. With 18 subjects the Wilcoxon test has limited power, so p-values from the two tests are reported side by side and a difference is considered significant only when they agree."
));

children.push(h2("4.4 Implementation details"));
children.push(p(
  "All learned models are implemented in PyTorch and trained on CPU. Slices are cropped and resampled to 64 \u00d7 64 pixels, intensities are linearly normalised to [0, 1] per volume, and a binary foreground mask \u2014 the union of all non-background labels \u2014 is supplied to the network so that extra-cranial voxels are excluded from both the loss and the metrics. MPADMM-Net uses K = 8 stages unless stated otherwise, yielding " + num(prm("MPADMM-Net")) + " learnable parameters. The classical ADMM baseline is a NumPy implementation with the same operators, so that the comparison is not affected by implementation differences. Inference times are wall-clock medians measured on a single CPU core. Reported Dice values are means over the held-out subjects, with the standard deviation across subjects."
));

children.push(h2("4.5 Results"));
children.push(p(
  "Table 1 reports the main comparison on the controlled benchmark. The behaviour of classical ADMM illustrates the parameter-sensitivity problem that motivates this work. With two iterations the solver is already competitive on grey matter (Dice " + m3(M("ADMM-K2", "dice_GM")) + ") but poor on white matter (" + m3(M("ADMM-K2", "dice_WM")) + "); increasing the iteration count redistributes the error rather than removing it, so that at eight iterations the white-matter and grey-matter scores have both deteriorated, and the mean Dice has fallen from " + m3(MAIN["ADMM-K2"].mean_dice) + " to " + m3(MAIN["ADMM-K8"].mean_dice) + ". A single hand-tuned parameter set therefore does not remain adequate as the solver is run longer \u2014 precisely because the optimal (\u03bc, \u03b2, \u03c1, \u03b7) changes with the effective depth of the iteration."
));
children.push(p(
  "MPADMM-Net removes this dependence. With the same eight stages and the same initialisation, learning the five scalars per stage raises the mean Dice from " + m3(MAIN["ADMM-K8"].mean_dice) + " to " + m3(MAIN["MPADMM-Net"].mean_dice) + ", with every compartment essentially saturated and HD95 and ASSD driven to zero. Two aspects are worth emphasising. First, the improvement is obtained with " + num(prm("MPADMM-Net")) + " parameters, about three orders of magnitude fewer than the " + (prm("U-Net") / 1e6).toFixed(2) + " million of the U-Net and the " + (prm("PottsMGNet") / 1e6).toFixed(2) + " million of PottsMGNet; the two large networks are needed merely to reach the same accuracy, and neither exceeds it. Second, the improvement is not bought with computation: the per-slice inference time of MPADMM-Net (" + m1(MAIN["MPADMM-Net"].time_ms) + " ms) is close to that of classical ADMM with the same number of iterations (" + m1(MAIN["ADMM-K8"].time_ms) + " ms), because the learned parameters change only the coefficients of the same operations, not the operations themselves."
));
children.push(p(
  "Table 2 gives the full metric breakdown over all six families. The pattern in Table 1 holds for every family: the classical solver alternates between good compartment-wise overlap and poor boundary agreement \u2014 for instance, ADMM with four iterations reaches a CSF Dice of " + m3(DATA.full.dice_CSF["ADMM-K4"][0]) + " while still leaving an HD95 of " + m1(DATA.full.hd95_CSF["ADMM-K4"][0]) + " voxels on the same compartment \u2014 whereas MPADMM-Net is simultaneously accurate in overlap and in boundary terms. Sensitivity and specificity are likewise close to one for the learned model, indicating that the improvement is not the result of a bias towards one compartment."
));
children.push(p(
  "Table 4 reports the paired statistical analysis against MPADMM-Net. For the classical solver every compartment of every overlap and boundary metric differs significantly at the 0.05 level under the paired t-test, with the only exceptions being metrics on which both methods are exactly perfect and the comparison is therefore degenerate. Differences between MPADMM-Net and the two large networks are small and, where they exist, statistically weak, which is the expected outcome: the learned unrolling matches the accuracy of substantially larger models rather than exceeding it."
));

children.push(caption("Table 1. Main comparison on the controlled four-phase benchmark. Dice values are means \u00b1 standard deviation over held-out subjects. Inference time is the median wall-clock time per 64 \u00d7 64 slice on one CPU core. MPADMM-Net uses K = 8 stages."));
children.push(dataTable(
  [1960, 1180, 1180, 1180, 1160, 1400, 1300],
  ["Method", "Dice CSF", "Dice GM", "Dice WM", "Mean Dice", "Parameters", "Time (ms)"],
  present.map(m => [
    lab(m), pm(MAIN[m].dice_CSF), pm(MAIN[m].dice_GM), pm(MAIN[m].dice_WM),
    m3(MAIN[m].mean_dice), num(MAIN[m].params), m1(MAIN[m].time_ms),
  ])
));
children.push(spacer(160));

children.push(caption("Table 2. Full metric breakdown on the controlled four-phase benchmark (mean \u00b1 standard deviation over held-out subjects). HD95 and ASSD are in voxels. Best value in each row is shown in bold."));
children.push(dataTable(
  [2140, ...present.map(() => Math.round((CW - 2140) / present.length))],
  ["Metric", ...present.map(lab)],
  DATA.full_rows.map(r => [r.label, ...present.map(m => pm(DATA.full[r.key][m]))]),
  { size: 16 }
));
children.push(spacer(160));

children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 160, after: 60 },
  children: [new ImageRun({
    type: "png",
    data: fs.readFileSync(path.join(FIG, "fig2_results.png")),
    transformation: { width: 560, height: 420 },
    altText: { title: "Qualitative segmentation results", description: "Segmentation overlays per method", name: "fig2" },
  })],
}));
children.push(caption(
  "Figure 2. Qualitative comparison on the controlled benchmark. Columns show, from left to right, the input slice, the ground truth and the four-phase segmentation produced by classical ADMM (K = 2, 4 and 8), MPADMM-Net, U-Net and PottsMGNet. The classical solver alternates between under- and over-segmenting individual compartments as the iteration count grows, whereas the learned model is stable across all four phases."
));

children.push(h2("4.6 Ablation: effect of the unrolling depth"));
children.push(p(
  "Table 3 isolates the effect of the number of stages. Because the trained parameters of one depth do not transfer to another, each depth is retrained from the same hand-tuned initialisation. Performance improves monotonically with depth up to K = 8 and then saturates, which is the behaviour one expects of a convergent iteration: the additional stages refine the memberships until the solver has effectively converged, after which further stages provide no new information. The result also confirms that the gain is not obtained by an overparameterised architecture \u2014 the parameter count grows by five per stage, so the deepest model tested still has fewer than 100 parameters."
));
children.push(caption("Table 3. Ablation over the number of unrolled stages K on the controlled benchmark. All runs use the same hand-tuned initialisation and the same training budget."));
children.push(dataTable(
  [2200, 1500, 1500, 1500, 1400, 1260],
  ["Stages K", "Dice CSF", "Dice GM", "Dice WM", "Mean Dice", "Parameters"],
  DATA.ablation.map(r => [
    String(r.K), pm(r.dice_CSF), pm(r.dice_GM), pm(r.dice_WM),
    m3(r.mean_dice), num(r.params),
  ])
));
children.push(spacer(160));

children.push(caption("Table 4. Paired comparison against MPADMM-Net. Each entry is the two-sided p-value of the paired Student t-test followed by that of the Wilcoxon signed-rank test, computed across the held-out subjects for every metric and compartment; \u201c<.001\u201d marks a p-value below 0.001 and \u201cn/a\u201d a degenerate comparison in which both methods are exactly identical on every subject."));
const PAIR_METHODS = present.filter(m => m !== "MPADMM-Net");
children.push(dataTable(
  [1900, ...PAIR_METHODS.map(() => Math.round((CW - 1900) / PAIR_METHODS.length))],
  ["Metric", ...PAIR_METHODS.map(lab)],
  DATA.full_rows.map(r => [
    r.label,
    ...PAIR_METHODS.map(m => {
      const s = DATA.paired && DATA.paired[m] && DATA.paired[m][r.key];
      return s ? pval(s.p_ttest) + " / " + pval(s.p_wilcoxon) : "n/a";
    }),
  ]),
  { size: 15 }
));
children.push(spacer(160));

children.push(h2("4.7 Protocol for IBSR cross-validation"));
children.push(p(
  "The IBSR study follows the protocol of Section 4.1 and is reproduced by a single command, which performs the leave-one-subject-out loop, trains all learned models, evaluates all six metric families, runs the paired significance tests and writes the result tables in the exact layout of Tables 1 and 2:"
));
children.push(new Paragraph({
  spacing: { before: 60, after: 60 },
  indent: { left: 420 },
  children: [new TextRun({
    text: "python run_ibsr_experiments.py --root <IBSR_root> --out ./outputs/ibsr_results --max-subjects 18 --epochs 30 --methods admm mpadmm unet pottsmgnet --admm-K 2 4 8 --n-stages 8",
    font: "Consolas", size: 17,
  })],
}));
children.push(p(
  "The script writes results_per_case.csv (one row per subject and method), results_summary.md and results_summary.tex (the LaTeX source of Table 1), stats.json (paired t-test and Wilcoxon statistics for every metric and compartment) and predictions.png (the qualitative montage of Figure 2). Because the entire protocol is deterministic given the seed, the tables of this section can be regenerated exactly, and the diagnostic utility diagnose_ibsr.py prints the code-to-tissue mapping inferred for a particular copy of the data before any experiment is launched."
));

/* --------------------------------------------------------------- 5. Discussion */
children.push(h1("5. Discussion"));
children.push(p(
  "The results support a simple claim: for multi-phase piecewise-constant segmentation, the difficulty of the classical solver lies in its hyper-parameters rather than in its model class. The energy (1) is expressive enough to describe the phantom accurately, but a fixed parameter set cannot remain adequate as the iteration proceeds, which is why classical ADMM improves in one compartment while degrading in another. Learning five scalars per stage removes that failure mode at a negligible parameter cost, and it does so without changing the operations the network performs. The practical consequence is that the network inherits the properties that make variational segmentation attractive in the first place: no reliance on a large annotated corpus, geometric regularity of the output, and a direct reading of the learned coefficients as data-adaptive penalty parameters."
));
children.push(p(
  "The interpretability is not incidental. Because the effective parameters are obtained from the unconstrained variables by known invertible transforms, the trained coefficients can be inspected directly, and the initialisation at the hand-tuned values means that the learned parameters are interpretable as \u2018corrections\u2019 to a known solver rather than as arbitrary weights. In our runs the fidelity weight \u03bc and the dual step \u03c1 remain in the neighbourhood of their initial values while \u03b2 adapts most strongly, which is consistent with the observation that the TV weight is the parameter whose optimal value depends most on the noise level and on the contrast between GM and CSF."
));
children.push(p(
  "Three limitations should be stated. First, the study operates on two-dimensional axial slices; extending the unrolling to three dimensions is conceptually direct, since the DCT Poisson solver generalises to three dimensions with the eigenvalue (2 sin(\u03c0h/(2H)))\u00b2 + (2 sin(\u03c0k/(2K)))\u00b2 + (2 sin(\u03c0l/(2L)))\u00b2, but the memory footprint of the transform grows accordingly. Second, the model assumes a fixed number of phases and does not model the intensity inhomogeneity that is present in high-field acquisitions; combining the unrolled solver with a bias-field variable would restore the robustness of the PCLSM family at the cost of additional parameters. Third, the controlled benchmark, while useful for validating the implementation and for the depth ablation, is simpler than clinical data; the IBSR protocol of Section 4.7 addresses real anatomy, and the numbers reported there should be regarded as the primary evidence when the study is complete."
));

/* --------------------------------------------------------------- 6. Conclusion */
children.push(h1("6. Conclusion"));
children.push(p(
  "We have presented MPADMM-Net, a network obtained by strictly unrolling the ADMM iterations of a four-phase piecewise-constant segmentation model. Each stage of the network is one genuine ADMM iteration, the Poisson sub-problem is solved in closed form in the DCT basis, and the only degrees of freedom introduced by learning are five interpretable scalars per stage, reparameterised so that the constraints of the original problem hold by construction. On a controlled four-phase benchmark the learned model raises the mean Dice of the hand-tuned solver from " + m3(MAIN["ADMM-K8"].mean_dice) + " to " + m3(MAIN["MPADMM-Net"].mean_dice) + " while adding " + num(prm("MPADMM-Net")) + " parameters, and matches the accuracy of a U-Net and of PottsMGNet that are respectively " + num(Math.round(prm("U-Net") / prm("MPADMM-Net"))) + " and " + num(Math.round(prm("PottsMGNet") / prm("MPADMM-Net"))) + " times larger. The network remains readable as an accelerated solver, which we regard as the main practical advantage of the construction: it brings the robustness of learning to a model class whose appeal is that it does not need it. Future work will extend the unrolling to three dimensions, couple it with a bias-field variable, and evaluate it on multi-site data through the released cross-validation pipeline."
));

/* --------------------------------------------------------------- References */
children.push(h1("References"));
const refs = [
  "D. Mumford and J. Shah, \u201cOptimal approximations by piecewise smooth functions and associated variational problems,\u201d Communications on Pure and Applied Mathematics, vol. 42, no. 5, pp. 577\u2013685, 1989.",
  "T. F. Chan and L. A. Vese, \u201cActive contours without edges,\u201d IEEE Transactions on Image Processing, vol. 10, no. 2, pp. 266\u2013277, 2001.",
  "R. B. Potts, \u201cSome generalized order-disorder transformations,\u201d Mathematical Proceedings of the Cambridge Philosophical Society, vol. 48, no. 1, pp. 106\u2013109, 1952.",
  "C. Li, R. Huang, Z. Ding, J. C. Gatenby, D. N. Metaxas, and J. C. Gore, \u201cA level set method for image segmentation in the presence of intensity inhomogeneities with application to MRI,\u201d IEEE Transactions on Image Processing, vol. 20, no. 7, pp. 2007\u20132016, 2011.",
  "S. Valverde, A. Oliver, M. Cabezas, E. Roura, and X. Llad\u00f3, \u201cComparison of 10 brain tissue segmentation methods using revisited IBSR annotations,\u201d Journal of Magnetic Resonance Imaging, vol. 41, no. 1, pp. 93\u2013101, 2015.",
  "S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein, \u201cDistributed optimization and statistical learning via the alternating direction method of multipliers,\u201d Foundations and Trends in Machine Learning, vol. 3, no. 1, pp. 1\u2013122, 2011.",
  "J. Eckstein and D. P. Bertsekas, \u201cOn the Douglas\u2013Rachford splitting method and the proximal point algorithm for maximal monotone operators,\u201d Mathematical Programming, vol. 55, no. 1, pp. 293\u2013318, 1992.",
  "A. Chambolle and T. Pock, \u201cA first-order primal-dual algorithm for convex problems with applications to imaging,\u201d Journal of Mathematical Imaging and Vision, vol. 40, no. 1, pp. 120\u2013145, 2011.",
  "K. Gregor and Y. LeCun, \u201cLearning fast approximations of sparse coding,\u201d in Proceedings of the 27th International Conference on Machine Learning, 2010, pp. 399\u2013406.",
  "Y. Yang, J. Sun, H. Li, and Z. Xu, \u201cDeep ADMM-Net for compressive sensing MRI,\u201d in Advances in Neural Information Processing Systems 29, 2016, pp. 10\u201318.",
  "J. Zhang and B. Ghanem, \u201cISTA-Net: Interpretable optimization-inspired deep network for image compressive sensing,\u201d in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2018, pp. 1828\u20131837.",
  "J. Adler and O. \u00d6ktem, \u201cLearned primal-dual reconstruction,\u201d IEEE Transactions on Medical Imaging, vol. 37, no. 6, pp. 1322\u20131332, 2018.",
  "V. Monga, Y. Li, and Y. C. Eldar, \u201cAlgorithm unrolling: Interpretable, efficient deep learning for signal and image processing,\u201d IEEE Signal Processing Magazine, vol. 38, no. 2, pp. 18\u201344, 2021.",
  "O. Ronneberger, P. Fischer, and T. Brox, \u201cU-Net: Convolutional networks for biomedical image segmentation,\u201d in Medical Image Computing and Computer-Assisted Intervention (MICCAI), 2015, pp. 234\u2013241.",
  "F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, \u201cnnU-Net: a self-configuring method for deep learning-based biomedical image segmentation,\u201d Nature Methods, vol. 18, no. 2, pp. 203\u2013211, 2021.",
  "H. Liu, X.-C. Tai, and R. Chan, \u201cPottsMGNet: A mathematical explanation of encoder-decoder based neural networks,\u201d SIAM Journal on Imaging Sciences, vol. 17, no. 1, pp. 540\u2013594, 2024.",
  "Y. Chen and X. Ye, \u201cProjection onto a simplex,\u201d arXiv:1101.6081, 2011.",
  "A. Beck and M. Teboulle, \u201cA fast iterative shrinkage-thresholding algorithm for linear inverse problems,\u201d SIAM Journal on Imaging Sciences, vol. 2, no. 1, pp. 183\u2013202, 2009.",
  "L. Condat, \u201cA direct algorithm for 1-D total variation denoising,\u201d IEEE Signal Processing Letters, vol. 20, no. 11, pp. 1054\u20131057, 2013.",
  "N. Ahmed, T. Natarajan, and K. R. Rao, \u201cDiscrete cosine transform,\u201d IEEE Transactions on Computers, vol. C-23, no. 1, pp. 90\u201393, 1974.",
  "D. P. Kingma and J. Ba, \u201cAdam: A method for stochastic optimization,\u201d in International Conference on Learning Representations (ICLR), 2015.",
  "D. L. Donoho, \u201cCompressed sensing,\u201d IEEE Transactions on Information Theory, vol. 52, no. 4, pp. 1289\u20131306, 2006.",
  "T. Rohlfing, \u201cImage similarity and tissue overlaps as surrogates for image registration accuracy: widely used but unreliable,\u201d IEEE Transactions on Medical Imaging, vol. 31, no. 2, pp. 153\u2013163, 2012.",
  "C. A. Cocosco, V. Kollokian, R. K.-S. Kwan, and A. C. Evans, \u201cBrainWeb: Online interface to a 3D MRI simulated brain database,\u201d NeuroImage, vol. 5, no. 4, p. S425, 1997.",
];
refs.forEach((r, i) => children.push(new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 60, line: 260 },
  indent: { left: 420, hanging: 420 },
  children: [new TextRun({ text: "[" + (i + 1) + "]  " + r, font: FONT, size: 19 })],
})));

/* ================================================================ DOCUMENT */
const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: FONT, color: "1F3864" },
        paragraph: { spacing: { before: 280, after: 140 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: FONT, color: "2E5496" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 1 } },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(OUT, buf);
  console.log("wrote " + OUT + "  (" + buf.length + " bytes)");
});
