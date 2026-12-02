// η×台数サロゲートのモデル概要（5枚）
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/suzlab/.claude/skills/synced/8066c3fe-21b4-42df-b1ef-489e0ae6068d_f1e79466-5c90-4d22-8a5d-c8369f3d2f82/pptx/scripts/apply_theme.js");

const OUT = process.argv[2];
const THEME = {
  name: "Eta x N surrogate",
  headFontFace: "Yu Gothic",
  bodyFontFace: "Meiryo",
  colors: {
    dk1: "1E262E", lt1: "FFFFFF", dk2: "2B3A47", lt2: "EEF1F4",
    accent1: "E0662E",  // orange: what N changes / the proposal
    accent2: "2A78D6",  // blue: passing heatmap
    accent3: "B97C00",  // amber: staying heatmap
    accent4: "16916A", accent5: "8A949E", accent6: "5B6670",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = { orangeSoft: "FBE9E1", orange: "E0662E", ink: "1E262E", mute: "5B6670", line: "B9C1C8", soft: "EEF1F4" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "η×台数サロゲート モデル概要";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.3, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 1.6, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "TITLE_ONLY",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontSize: 30, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------- drawing helpers ----------
let nObj = 0;
const nm = (s) => `${s}-${++nObj}`;
function box(slide, x, y, w, h, lines, o = {}) {
  const accent = o.accent;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.06, objectName: nm("box"),
    fill: { color: o.fill || (accent ? HEX.orangeSoft : "FFFFFF") },
    line: { color: o.lineColor || (accent ? HEX.orange : HEX.ink), width: o.lineW || (accent ? 1.75 : 1.25), dashType: o.dash || "solid" },
  });
  const runs = [];
  lines.forEach((l, i) => {
    const t = typeof l === "string" ? { text: l } : l;
    runs.push({ text: t.text, options: { fontSize: t.size || 13, bold: !!t.bold, color: t.color || (t.sub ? HEX.mute : HEX.ink), breakLine: i < lines.length - 1 } });
  });
  slide.addText(runs, { x, y, w, h, align: o.align || "center", valign: "middle", margin: 0.05, isTextBox: true, objectName: nm("label") });
}
function circle(slide, cx, cy, r, text) {
  slide.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color: HEX.orangeSoft }, line: { color: HEX.orange, width: 1.75 }, objectName: nm("op") });
  slide.addText(text, { x: cx - r - 0.2, y: cy - r, w: 2 * r + 0.4, h: 2 * r, align: "center", valign: "middle", fontSize: 13, bold: true, color: HEX.orange, margin: 0, isTextBox: true, objectName: nm("oplabel") });
}
// straight segment; arrow head at the end when arrow=true
function seg(slide, x1, y1, x2, y2, o = {}) {
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipH: x2 < x1, flipV: y2 < y1, objectName: nm("edge"),
    line: { color: o.accent ? HEX.orange : HEX.ink, width: o.accent ? 1.75 : 1.25, dashType: o.dash || "solid", endArrowType: o.arrow ? "triangle" : "none" },
  });
}
// polyline through points, arrow on the last segment
function path(slide, pts, o = {}) {
  for (let i = 0; i < pts.length - 1; i++) seg(slide, ...pts[i], ...pts[i + 1], { ...o, arrow: o.arrow !== false && i === pts.length - 2 });
}
function label(slide, x, y, w, text, o = {}) {
  slide.addText(text, { x, y, w, h: o.h || 0.3, fontSize: o.size || 11, color: o.accent ? HEX.orange : HEX.mute, bold: !!o.bold, align: o.align || "left", valign: "middle", margin: 0, isTextBox: true, objectName: nm("note") });
}

// ---------- 1. title ----------
pres.addSection({ title: "概要" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "概要" });
s.addText("η×台数サロゲート", { placeholder: "title" });
s.addText([
  { text: "台数 N を入力にとる2段の CNN で、RHCR のスループットを予測する", options: { breakLine: true } },
  { text: "Stage 1：s1N_heatmap_predictor　／　Stage 2：mNf_eta_s1N_throughput_predictor", options: { fontSize: 14, color: "B9C4CE" } },
], { placeholder: "body" });

// ---------- 2. overall flow ----------
s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "概要" });
s.addText("全体の流れ：台数 N を3か所に入れる", { placeholder: "title" });
// N row
box(s, 0.6, 1.6, 1.6, 0.6, [{ text: "台数 N", bold: true, color: HEX.orange }, { text: "10〜50", sub: true, size: 11 }], { accent: true });
box(s, 2.6, 1.6, 2.4, 0.6, [{ text: "埋め込み e", size: 13 }, { text: "全結合32((N−30)/20)", sub: true, size: 11 }], { accent: true });
seg(s, 2.2, 1.9, 2.6, 1.9, { accent: true, arrow: true });
seg(s, 3.6, 2.2, 3.6, 3.1, { accent: true, arrow: true });
label(s, 3.7, 2.5, 1.2, "FiLM γ, β", { accent: true });
path(s, [[5.0, 1.9], [8.2, 1.9], [8.2, 3.1]], { accent: true });
label(s, 8.3, 2.35, 2.2, "FiLM γ, β ＋ 全結合に e", { accent: true });
// main row
box(s, 0.6, 3.1, 1.6, 1.4, [{ text: "レイアウト画像", bold: true }, { text: "18×18×3", size: 12 }, { text: "障害物・Induct・Eject", sub: true, size: 10.5 }]);
seg(s, 2.2, 3.8, 2.6, 3.8, { arrow: true });
box(s, 2.6, 3.1, 2.0, 1.4, [{ text: "Stage 1", bold: true, size: 15 }, { text: "U-Net（2.73M）", sub: true, size: 11 }, { text: "FiLM 10か所", size: 11, color: HEX.orange }]);
// heatmaps
const maps = [["通過 p(N)", 3.0], ["滞在 s(N)", 3.575], ["衝突 2ps/(p+s)", 4.15]];
seg(s, 4.6, 3.8, 4.8, 3.8);
seg(s, 4.8, 3.225, 4.8, 4.375);
maps.forEach(([t, y]) => { seg(s, 4.8, y + 0.225, 5.0, y + 0.225, { arrow: true }); box(s, 5.0, y, 1.8, 0.45, [{ text: t, size: 12 }]); });
seg(s, 6.8, 3.225, 7.0, 3.225); seg(s, 6.8, 4.375, 7.0, 4.375); seg(s, 7.0, 3.225, 7.0, 4.375);
seg(s, 7.0, 3.8, 7.3, 3.8, { arrow: true });
box(s, 7.3, 3.1, 1.8, 1.4, [{ text: "Stage 2", bold: true, size: 15 }, { text: "CNN 3ブロック＋全結合", sub: true, size: 11 }, { text: "FiLM 3か所", size: 11, color: HEX.orange }]);
seg(s, 9.1, 3.8, 9.5, 3.8, { accent: true, arrow: true });
box(s, 9.5, 3.4, 1.0, 0.8, [{ text: "η̂(N)", bold: true, color: HEX.orange, size: 15 }, { text: "渋滞効率", sub: true, size: 10.5 }], { accent: true });
seg(s, 10.5, 3.8, 10.75, 3.8, { accent: true, arrow: true });
circle(s, 10.975, 3.8, 0.225, "×");
seg(s, 11.2, 3.8, 11.45, 3.8, { accent: true, arrow: true });
box(s, 11.45, 3.4, 1.25, 0.8, [{ text: "T̂(N)", bold: true, size: 15 }, { text: "スループット", sub: true, size: 10.5 }]);
// image straight into Stage 2
path(s, [[1.8, 4.5], [1.8, 5.0], [8.2, 5.0], [8.2, 4.5]]);
label(s, 2.0, 4.68, 5.0, "画像もそのまま入力（画像3ch ＋ 地図3ch ＝ 6ch）");
// FLP term
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.8, y: 5.3, w: 7.1, h: 1.15, rectRadius: 0.08, fill: { color: "FFFFFF", transparency: 100 }, line: { color: HEX.line, width: 1.25, dashType: "dash" }, objectName: "flp-band" });
label(s, 4.95, 5.35, 5.0, "FLP の項（学習なし、画像から式で計算）");
path(s, [[1.0, 4.5], [1.0, 5.95], [5.0, 5.95]]);
box(s, 5.0, 5.7, 2.7, 0.5, [{ text: "平均搬送距離 d̄（最短経路）", size: 12 }], { fill: HEX.soft, lineColor: HEX.line });
seg(s, 7.7, 5.95, 10.25, 5.95, { arrow: true });
box(s, 10.25, 5.7, 1.45, 0.5, [{ text: "上限 N / d̄", size: 13, bold: true }], { accent: true });
seg(s, 10.975, 5.7, 10.975, 4.025, { accent: true, arrow: true });
box(s, 12.05, 5.7, 0.65, 0.5, [{ text: "N", bold: true, color: HEX.orange }], { accent: true });
seg(s, 12.05, 5.95, 11.7, 5.95, { accent: true, arrow: true });
label(s, 0.6, 6.65, 12.1, "オレンジ ＝ 台数 N で変わる部分。T̂(N) ＝ η̂(N) × N / d̄。GA では回転・反転の8通りで予測して平均する。", { size: 12 });

// ---------- 3. FiLM ----------
s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "概要" });
s.addText("台数で特徴を調整する層（FiLM）", { placeholder: "title" });
box(s, 0.6, 1.7, 1.0, 0.6, [{ text: "N", bold: true, color: HEX.orange, size: 16 }], { accent: true });
seg(s, 1.6, 2.0, 2.0, 2.0, { accent: true, arrow: true });
box(s, 2.0, 1.7, 3.2, 0.6, [{ text: "e ＝ 全結合32((N−30)/20)", size: 13 }], { accent: true });
path(s, [[3.6, 2.3], [3.6, 2.65], [3.0, 2.65], [3.0, 3.0]], { accent: true });
path(s, [[3.6, 2.65], [5.0, 2.65], [5.0, 3.0]], { accent: true });
box(s, 2.2, 3.0, 1.6, 0.55, [{ text: "γ ＝ 全結合C", size: 13 }], { accent: true });
box(s, 4.2, 3.0, 1.6, 0.55, [{ text: "β ＝ 全結合C", size: 13 }], { accent: true });
seg(s, 3.0, 3.55, 3.0, 4.38, { accent: true, arrow: true });
seg(s, 5.0, 3.55, 5.0, 4.38, { accent: true, arrow: true });
box(s, 0.6, 4.3, 1.8, 0.9, [{ text: "畳み込みの出力", size: 13 }, { text: "x（H×W×C）", sub: true, size: 11 }]);
seg(s, 2.4, 4.75, 2.6, 4.75, { arrow: true });
circle(s, 3.0, 4.75, 0.38, "×(1+γ)");
seg(s, 3.38, 4.75, 4.62, 4.75, { arrow: true });
circle(s, 5.0, 4.75, 0.38, "＋β");
seg(s, 5.38, 4.75, 5.8, 4.75, { arrow: true });
box(s, 5.8, 4.3, 1.9, 0.9, [{ text: "台数で調整した特徴", size: 13 }, { text: "次のブロックへ", sub: true, size: 11 }]);
label(s, 0.6, 5.6, 7.1, "C はそのブロックのチャネル数。γ と β はチャネルごとに1つずつ。", { size: 12 });
// notes on the right
const notes = [
  ["何をするか", "チャネルごとに、台数に応じて特徴を強めたり弱めたりする。同じレイアウトでも、台数で混む場所と η が変わることを表せる。"],
  ["最初は元のモデルと同じ", "γ・β を出す全結合の重みは最初 0。学習前の出力は台数なしのモデルと一致する（差 0.0 を確認）。"],
  ["入れる場所", "Stage 1：10か所（エンコーダ4、通過・滞在のデコーダ各3）。Stage 2：畳み込み3か所と、全結合2層に e を足す。"],
];
notes.forEach(([h, b], i) => {
  const y = 1.7 + i * 1.6;
  s.addShape(pres.shapes.OVAL, { x: 8.3, y: y + 0.05, w: 0.4, h: 0.4, fill: { color: HEX.orangeSoft }, line: { color: HEX.orange, width: 1.5 }, objectName: `note-dot-${i}` });
  s.addText(String(i + 1), { x: 8.3, y: y + 0.05, w: 0.4, h: 0.4, fontSize: 13, bold: true, color: HEX.orange, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `note-num-${i}` });
  s.addText([{ text: h, options: { bold: true, fontSize: 15, color: HEX.ink, breakLine: true } }, { text: b, options: { fontSize: 13, color: HEX.mute } }],
    { x: 8.9, y, w: 3.8, h: 1.45, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: `note-text-${i}` });
});

// ---------- 4. stages ----------
s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "概要" });
s.addText("2つのステージと学習データ", { placeholder: "title" });
const card = (x, title, rows) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 5.9, h: 3.75, rectRadius: 0.08, fill: { color: HEX.soft }, line: { color: HEX.soft, width: 0.5 }, objectName: nm("card") });
  s.addText(title, { x: x + 0.3, y: 1.65, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: HEX.ink, margin: 0, isTextBox: true, objectName: nm("card-title") });
  rows.forEach(([k, v], i) => {
    const y = 2.25 + i * 0.6;
    s.addText(k, { x: x + 0.3, y, w: 1.2, h: 0.55, fontSize: 13, bold: true, color: HEX.mute, valign: "top", margin: 0, isTextBox: true, objectName: nm("k") });
    s.addText(v, { x: x + 1.5, y, w: 4.2, h: 0.55, fontSize: 13, color: HEX.ink, valign: "top", margin: 0, isTextBox: true, objectName: nm("v") });
  });
};
card(0.6, "Stage 1：ヒートマップ", [
  ["入力", "レイアウト画像 18×18×3 と台数 N"],
  ["構造", "U-Net（2.73M パラメータ）、FiLM 10か所"],
  ["出力", "通過 p(N)・滞在 s(N) の地図（合計1に正規化）"],
  ["損失", "通過：SSIM ＋ 重み付き log-cosh／滞在：重み付き二乗誤差"],
  ["初期値", "filtered（台数なしの Stage 1）から追加学習"],
]);
card(6.8, "Stage 2：η", [
  ["入力", "6ch（画像3 ＋ 通過・滞在・衝突）と台数 N"],
  ["構造", "CNN 3ブロック ＋ 全結合2層、FiLM 3か所"],
  ["出力", "η̂ ＝ μ(N) ＋ σ(N)·z（μ, σ は台数ごとの値を通る2次式）"],
  ["目標", "η ＝ T ÷ (N / d̄)、損失は台数ごとに標準化した Huber"],
  ["初期値", "eta_huber_ft（30台だけの η モデル）から追加学習"],
]);
// data strip
s.addText([
  { text: "学習データ", options: { bold: true, fontSize: 15, color: HEX.ink, breakLine: true } },
  { text: "レイアウト 12,013個（元の学習データ 10,013 ＋ GA の解 2,000）× 10・30・50台。正解は RHCR 1回（PBS、1000ステップ、シード1）。検証は D_val と GA のシード19・20から取ったもの。", options: { fontSize: 13, color: HEX.mute } },
], { x: 0.6, y: 5.5, w: 12.1, h: 1.2, valign: "top", margin: 0, isTextBox: true, objectName: "data-strip" });

// ---------- 5. in the GA ----------
s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "概要" });
s.addText("GA での使い方と結果", { placeholder: "title" });
const steps = [
  ["GA の個体", "施設の位置と向き"],
  ["レイアウト画像", "18×18×3 に変換"],
  ["Stage 1 → Stage 2", "回転・反転8通りで予測して平均"],
  ["T̂ ＝ η̂ × N / d̄", "これを適応度に使う"],
];
steps.forEach(([h, b], i) => {
  const y = 1.55 + i * 1.3;
  box(s, 0.6, y, 4.2, 0.95, [{ text: h, bold: true, size: 15, color: i === 3 ? HEX.orange : HEX.ink }, { text: b, sub: true, size: 12 }], { accent: i >= 2 });
  if (i < steps.length - 1) seg(s, 2.7, y + 0.95, 2.7, y + 1.3, { arrow: true });
});
// stat callouts
s.addText("RHCR そのものを評価に使う GA との比較（集団100・500世代、最終世代を RHCR 5シードで評価）", { x: 5.5, y: 1.5, w: 7.2, h: 0.6, fontSize: 13, color: HEX.mute, margin: 0, valign: "top", isTextBox: true, objectName: "stat-head" });
const stats = [
  ["10台", "1.008", "RHCR の GA 1.000", "1.06 h", "RHCR の GA 1.95 h"],
  ["30台", "2.641", "RHCR の GA 2.622", "1.07 h", "RHCR の GA 8.16 h"],
];
stats.forEach(([n, v, vr, t, tr], i) => {
  const y = 2.3 + i * 2.0;
  s.addText(n, { x: 5.5, y, w: 0.9, h: 1.6, fontSize: 18, bold: true, color: HEX.ink, valign: "middle", margin: 0, isTextBox: true, objectName: `stat-n-${i}` });
  [[v, "スループット", vr, 6.5], [t, "1本の計算時間", tr, 9.6]].forEach(([big, k, cmp, x], j) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.9, h: 1.6, rectRadius: 0.08, fill: { color: HEX.soft }, line: { color: HEX.soft, width: 0.5 }, objectName: `stat-card-${i}-${j}` });
    s.addText([
      { text: k, options: { fontSize: 12, color: HEX.mute, breakLine: true } },
      { text: big, options: { fontSize: 34, bold: true, color: HEX.orange, breakLine: true } },
      { text: cmp, options: { fontSize: 12, color: HEX.mute } },
    ], { x: x + 0.2, y, w: 2.5, h: 1.6, valign: "middle", margin: 0, isTextBox: true, objectName: `stat-text-${i}-${j}` });
  });
});
s.addText("スループットの差は有意でない（10台 p=0.40、30台 p=0.50）。時間は条件がそろっていない：提案は15〜30本を同時に実行して CPU を共有、RHCR の GA は1本の中で RHCR を並列実行（10台は5並列）。",
  { x: 5.5, y: 6.25, w: 7.2, h: 0.7, fontSize: 11, color: HEX.mute, valign: "top", margin: 0, isTextBox: true, objectName: "stat-foot" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
