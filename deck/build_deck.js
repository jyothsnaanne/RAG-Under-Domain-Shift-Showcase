// Builds the slide deck: node deck/build_deck.js   (needs `npm install` in deck/, then the theme helper from the pptx skill is optional)
// Output: deck/RAG-Under-Domain-Shift.pptx. Every number here comes from results/ and docs/FORMULAS.md.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const OUT = path.join(__dirname, "RAG-Under-Domain-Shift.pptx");
const THEME = {
  name: "RAG Under Domain Shift",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14202B", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "EEF2F6",
    accent1: "4C78A8", // non-generative (blue)
    accent2: "F58518", // generative (orange)
    accent3: "59A14F", // green: both right
    accent4: "B07AA1", // purple: both wrong
    accent5: "5F6B77", // muted grey for captions
    accent6: "2B6CB0",
    hlink: "2B6CB0", folHlink: "7440A6",
  },
};
const HEX = THEME.colors;
const BLUE = HEX.accent1, ORANGE = HEX.accent2, GREEN = HEX.accent3, PURPLE = HEX.accent4, GREY = HEX.accent5, INK = HEX.dk1, NAVY = HEX.dk2, SOFT = HEX.lt2;
const GRID = "D9DEE4";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 inches
pres.title = "RAG Under Domain Shift";
pres.author = "Jyothsna Anne";
pres.subject = "How much accuracy do question-answering systems lose from Wikipedia to COVID-19 papers?";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const S = pres.ShapeType;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 8.9, h: 1.7, fontSize: 54, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 8.9, h: 1.5, fontSize: 22, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.95, fontSize: 36, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "RAG Under Domain Shift  ·  Jyothsna Anne", options: { x: 0.6, y: 7.02, w: 7, h: 0.3, fontSize: 10, color: C.accent5, margin: 0, isTextBox: true } } },
  ],
  slideNumber: { x: 12.0, y: 7.02, w: 0.73, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------- helpers ----------
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(S.roundRect, { x, y, w, h, fill: { color: fill || C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: name || "card" });
}
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1 }, o));
}
function badge(slide, x, y, d, label, fill, fs) {
  slide.addShape(S.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: "badge" });
  text(slide, label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: fs || 16, color: C.background1 });
}
function arrow(slide, x1, y1, x2, y2, color) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2);
  slide.addShape(S.line, { x, y, w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
    line: { color: color || GREY, width: 2, endArrowType: "triangle" }, objectName: "arrow" });
}
function section(title) { pres.addSection({ title }); }
function slideOf(title, sec, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function bullets(items, o) { // items: strings or {text, options}; o = options for every item
  return items.map((it, i) => ({ text: typeof it === "string" ? it : it.text,
    options: Object.assign({ bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 }, o || {}, typeof it === "string" ? {} : it.options) }));
}
const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: INK, valAxisLabelColor: GREY, legendColor: INK, titleColor: INK,
  catGridLine: { style: "none" }, valGridLine: { color: GRID, size: 0.5 },
};

// ---------- 1. title ----------
section("Problem");
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Problem" });
  s.addText("RAG Under Domain Shift", { placeholder: "title" });
  s.addText("How much accuracy do question-answering systems lose when the documents change from Wikipedia to COVID-19 papers?", { placeholder: "body" });
  text(s, "Jyothsna Anne  ·  CMSC 516 final project, Fall 2026", { x: 0.8, y: 6.3, w: 9, h: 0.4, fontSize: 16, color: C.background2 });
  s.addShape(S.ellipse, { x: 10.1, y: 0.7, w: 2.4, h: 2.4, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "motif A" });
  s.addShape(S.ellipse, { x: 11.2, y: 1.8, w: 1.9, h: 1.9, fill: { color: C.accent2 }, line: { type: "none" }, transparency: 15, objectName: "motif B" });
  text(s, "A", { x: 10.1, y: 0.7, w: 2.4, h: 2.4, align: "center", valign: "middle", fontSize: 54, bold: true, color: C.background1 });
  text(s, "B", { x: 11.2, y: 1.8, w: 1.9, h: 1.9, align: "center", valign: "middle", fontSize: 44, bold: true, color: C.background1 });
  s.addNotes("Hello, I am Jyothsna Anne. This is my CMSC 516 final project. The question is simple: question-answering systems are usually built and tested on general text, but the documents people need answers from are often specialist text. I measured how much two kinds of system lose when I move from Wikipedia, which I call domain A, to COVID-19 research papers, which I call domain B, and how much of that loss comes back when the system is trained on the new domain.");
}

// ---------- 2. problem ----------
{
  const s = slideOf("Specialist text is not Wikipedia", "Problem",
    "These are the two datasets. SQuAD is Wikipedia paragraphs: short, about 117 words, with answers of about 3 words, and 87,599 training questions. COVID-QA is questions about COVID-19 research papers: documents of about 4,000 words, answers of about 12 words, and only 1,480 training questions. So domain B is longer, more technical, and has much less training data. My research question is on the bottom: how much accuracy is lost, and how much does training on the new domain win back?");
  const cols = [
    { x: 0.6, fill: BLUE, tag: "A", name: "SQuAD (Wikipedia)", stats: [["117 words", "average document"], ["2.9 words", "average answer"], ["87,599", "training questions"]] },
    { x: 6.83, fill: ORANGE, tag: "B", name: "COVID-QA (COVID-19 papers)", stats: [["4,022 words", "average document"], ["11.8 words", "average answer"], ["1,480", "training questions"]] },
  ];
  for (const c of cols) {
    card(s, c.x, 1.55, 5.9, 3.95, C.background2, "domain card");
    s.addShape(S.ellipse, { x: c.x + 0.3, y: 1.8, w: 0.6, h: 0.6, fill: { color: c.fill }, line: { type: "none" } });
    text(s, c.tag, { x: c.x + 0.3, y: 1.8, w: 0.6, h: 0.6, align: "center", valign: "middle", bold: true, fontSize: 20, color: C.background1 });
    text(s, c.name, { x: c.x + 1.1, y: 1.8, w: 4.6, h: 0.6, valign: "middle", bold: true, fontSize: 22, color: C.text2 });
    c.stats.forEach(([big, small], i) => {
      text(s, big, { x: c.x + 0.3, y: 2.65 + i * 0.95, w: 2.9, h: 0.8, bold: true, fontSize: 36, color: c.fill, valign: "middle" });
      text(s, small, { x: c.x + 3.25, y: 2.65 + i * 0.95, w: 2.4, h: 0.8, fontSize: 16, color: GREY, valign: "middle" });
    });
  }
  s.addShape(S.roundRect, { x: 0.6, y: 5.75, w: 12.13, h: 1.05, fill: { color: C.text2 }, line: { type: "none" }, rectRadius: 0.12 });
  text(s, "How much accuracy is lost when a system moves from A to B, and how much does training on B win back?", { x: 0.95, y: 5.75, w: 11.5, h: 1.05, valign: "middle", fontSize: 22, bold: true, color: C.background1 });
}

// ---------- 3. solution ----------
section("Method");
{
  const s = slideOf("Two systems, built the same way in each domain", "Method",
    "Both systems start the same way. A question goes to a BM25 search that returns the top five chunks of 200 words from that domain's own documents. Then the two systems differ. The non-generative one is a DistilBERT model that I fine-tuned to pick the answer words out of the chunks; it can only copy. The generative one is Amazon Nova Lite, which is given the same chunks and three labelled examples and writes the answer. I score both with BERTScore. Each system is built and tested inside each domain: trained or prompted on that domain's training data and tested on that domain's test questions. The three examples always come from the domain being tested.");
  const y = 1.7;
  card(s, 0.6, y, 2.1, 1.7, C.background2); text(s, "Question", { x: 0.6, y, w: 2.1, h: 1.7, align: "center", valign: "middle", bold: true, fontSize: 20 });
  arrow(s, 2.75, y + 0.85, 3.2, y + 0.85);
  card(s, 3.25, y, 2.8, 1.7, C.background2); text(s, [{ text: "BM25 search", options: { bold: true, fontSize: 20, breakLine: true } }, { text: "top 5 chunks of 200 words", options: { fontSize: 14, color: GREY } }], { x: 3.25, y, w: 2.8, h: 1.7, align: "center", valign: "middle" });
  arrow(s, 6.1, y + 0.85, 6.55, y + 0.4); arrow(s, 6.1, y + 0.85, 6.55, y + 1.3);
  s.addShape(S.roundRect, { x: 6.6, y, w: 3.55, h: 0.8, fill: { color: BLUE }, line: { type: "none" }, rectRadius: 0.1 });
  text(s, [{ text: "Non-generative", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "DistilBERT picks a span", options: { fontSize: 14 } }], { x: 6.6, y, w: 3.55, h: 0.8, align: "center", valign: "middle", color: C.background1 });
  s.addShape(S.roundRect, { x: 6.6, y: y + 0.9, w: 3.55, h: 0.8, fill: { color: ORANGE }, line: { type: "none" }, rectRadius: 0.1 });
  text(s, [{ text: "Generative", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "Nova Lite writes the answer", options: { fontSize: 14 } }], { x: 6.6, y: y + 0.9, w: 3.55, h: 0.8, align: "center", valign: "middle", color: C.background1 });
  arrow(s, 10.2, y + 0.85, 10.65, y + 0.85);
  card(s, 10.7, y, 2.03, 1.7, C.background2); text(s, [{ text: "BERTScore", options: { bold: true, fontSize: 18, breakLine: true } }, { text: "against the reference", options: { fontSize: 14, color: GREY } }], { x: 10.7, y, w: 2.03, h: 1.7, align: "center", valign: "middle" });

  const rows = [
    [{ text: "", options: { fill: { color: NAVY } } }, { text: "Trained or prompted on", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } }, { text: "Tested on", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } }],
    [{ text: "System for domain A", options: { bold: true } }, "SQuAD training data", "SQuAD test questions (500)"],
    [{ text: "System for domain B", options: { bold: true } }, "COVID-QA training data", "COVID-QA test questions (539)"],
  ];
  s.addTable(rows, { x: 0.6, y: 3.85, w: 12.13, colW: [3.4, 4.4, 4.33], rowH: 0.55, fontSize: 16, color: INK, border: { type: "solid", pt: 0.5, color: GRID }, fill: { color: "FFFFFF" }, valign: "middle", margin: [0.05, 0.15, 0.05, 0.15] });
  text(s, "The generative system's three examples always come from the domain being tested.", { x: 0.6, y: 5.75, w: 12.13, h: 0.5, fontSize: 18, color: GREY });
  text(s, "Same questions and same retrieved chunks for both systems, so any difference comes from how the answer is produced.", { x: 0.6, y: 6.25, w: 12.13, h: 0.5, fontSize: 18, color: GREY });
}

// ---------- 4. architecture (native shapes) ----------
{
  const s = slideOf("Architecture: AWS for serving, a laptop for training", "Method",
    "This is a simplified version of the architecture; the full diagram is in the repository. Top row: the people. A researcher uses the notebook and scripts on a laptop. An audience member or user asks questions through a web page or the API. An operator watches the dashboard. In the serving row, the API goes through API Gateway to a Lambda function that does plain RAG, or to an agent running on Bedrock AgentCore. Below that, BM25 and the DistilBERT reader run on the laptop, while the Knowledge Base and Nova Lite are Amazon Bedrock services. At the bottom, the data row: the two datasets go through a Glue job that cuts them into chunks, stored in S3 and embedded into S3 Vectors. Everything on AWS is defined as code with CDK, with least-privilege roles, and CloudWatch collects latency, tokens and cost.");
  const lanes = [
    { n: "People", y: 1.5, h: 0.85, c: "D49A00", t: "FFF3C9", boxes: ["Researcher", "Audience or user", "Operator"] },
    { n: "Serving", y: 2.45, h: 1.0, c: "E4700F", t: "FFE3D0", boxes: ["Notebook and web demo (laptop)", "API Gateway + Lambda: plain RAG", "Agent on AgentCore"] },
    { n: "Search and models", y: 3.55, h: 1.0, c: "2B6CB0", t: "DCEAF9", boxes: ["BM25 + DistilBERT reader", "Bedrock Knowledge Base", "Amazon Nova Lite"] },
    { n: "Data and training", y: 4.65, h: 1.0, c: "2F8A44", t: "DDF1E0", boxes: ["SQuAD + COVID-QA", "Glue ETL + S3: 200-word chunks", "S3 Vectors: one embedding per chunk"] },
    { n: "Operations", y: 5.75, h: 0.85, c: "7440A6", t: "EBE0F6", boxes: ["AWS CDK: all as code", "Least-privilege IAM, tested", "CloudWatch + budget"] },
  ];
  const bx = [2.55, 6.1, 9.65], bw = 3.05;
  lanes.forEach((l) => {
    s.addShape(S.roundRect, { x: 0.6, y: l.y, w: 12.13, h: l.h, fill: { color: l.t }, line: { type: "none" }, rectRadius: 0.1, objectName: "lane " + l.n });
    text(s, l.n, { x: 0.75, y: l.y, w: 1.7, h: l.h, valign: "middle", bold: true, fontSize: 13, color: l.c });
    l.boxes.forEach((b, i) => {
      s.addShape(S.roundRect, { x: bx[i], y: l.y + 0.12, w: bw, h: l.h - 0.24, fill: { color: "FFFFFF" }, line: { color: l.c, width: 1.5 }, rectRadius: 0.08, objectName: "box " + b });
      text(s, b, { x: bx[i] + 0.1, y: l.y + 0.12, w: bw - 0.2, h: l.h - 0.24, align: "center", valign: "middle", fontSize: 13, bold: true, color: INK });
    });
  });
  // a few arrows to show the request path
  [0, 1].forEach((i) => arrow(s, bx[i] + bw / 2, 2.35, bx[i] + bw / 2, 2.57, GREY));      // people -> serving
  arrow(s, bx[1] + bw, 2.95, bx[2], 2.95, GREY);                                            // lambda -> agent
  [0, 1, 2].forEach((i) => arrow(s, bx[i] + bw / 2, 3.45, bx[i] + bw / 2, 3.67, GREY));  // serving -> search and models
  [0, 1].forEach((i) => arrow(s, bx[i] + bw / 2, 4.77, bx[i] + bw / 2, 4.43, GREY));    // data -> search and models
  arrow(s, bx[0] + bw, 5.15, bx[1], 5.15, GREY); arrow(s, bx[1] + bw, 5.15, bx[2], 5.15, GREY);
  text(s, "Arrows show the request and data path. A fuller diagram is in the repository README.", { x: 0.6, y: 6.68, w: 12, h: 0.3, fontSize: 11, color: GREY });
}

// ---------- 5. data ----------
section("Data and models");
{
  const s = slideOf("Two datasets, one format", "Data and models",
    "I converted both datasets into the same format: documents, chunks and questions. Each document is cut into chunks of 200 words with 50 words of overlap, and every question is linked to the chunks that contain its reference answer, which I call the gold chunks. SQuAD's test set is 500 questions sampled from its 10,570 development questions, keeping the same mix of question types. COVID-QA is split by paper, 118 papers for training and 29 for testing, so no paper appears in both. The COVID-QA test collection is 778 chunks and SQuAD's is 2,229.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } });
  const rows = [
    [hdr(""), hdr("SQuAD (A)"), hdr("COVID-QA (B)")],
    [{ text: "Training questions", options: { bold: true } }, "87,599", "1,480"],
    [{ text: "Test questions", options: { bold: true } }, "500", "539"],
    [{ text: "Documents (train / test)", options: { bold: true } }, "18,896 / 2,067", "118 / 29"],
    [{ text: "Chunks in the test collection", options: { bold: true } }, "2,229", "778"],
    [{ text: "Average words per document", options: { bold: true } }, "117", "4,022"],
    [{ text: "Average words per answer", options: { bold: true } }, "2.9", "11.8"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.6, w: 7.6, colW: [3.4, 2.1, 2.1], rowH: 0.6, fontSize: 16, color: INK, border: { type: "solid", pt: 0.5, color: GRID }, valign: "middle", margin: [0.05, 0.15, 0.05, 0.15] });
  const facts = [["200 + 50", "words per chunk and words of overlap between chunks"], ["500 of 10,570", "SQuAD dev questions, sampled with the same mix of question types"], ["118 / 29", "COVID-QA papers for training and test, split by paper (seed 42)"]];
  facts.forEach(([big, small], i) => {
    card(s, 8.6, 1.6 + i * 1.7, 4.13, 1.5, C.background2);
    text(s, big, { x: 8.85, y: 1.7 + i * 1.7, w: 3.7, h: 0.65, bold: true, fontSize: 28, color: C.text2 });
    text(s, small, { x: 8.85, y: 2.35 + i * 1.7, w: 3.7, h: 0.7, fontSize: 14, color: GREY });
  });
}

// ---------- 6. the two systems ----------
{
  const s = slideOf("What each system does", "Data and models",
    "The non-generative system is DistilBERT, a small language model, fine-tuned for extractive question answering. For each question it reads the retrieved chunks and returns the span of words with the highest start and end scores. I trained one on SQuAD, 87,599 questions, in 296 seconds on a local GPU, and one on COVID-QA, 1,480 questions, in 42 seconds. The generative system is Amazon Nova Lite, run at temperature zero. Its prompt tells it to answer only from the numbered passages, to copy the shortest phrase that answers the question, and to say I don't know when no passage has the answer. It gets three labelled examples from the training set of the domain being tested. One answer costs about a hundredth of a cent.");
  const sides = [
    { x: 0.6, fill: BLUE, head: "Non-generative", sub: "DistilBERT, fine-tuned", items: ["Reads the 5 chunks and picks one span of words; it cannot write new text", "Trained on SQuAD: 87,599 questions, 296 seconds", "Trained on COVID-QA: 1,480 questions, 42 seconds, 4 epochs", "Runs on a local GPU, no per-answer cost"] },
    { x: 6.83, fill: ORANGE, head: "Generative", sub: "Amazon Nova Lite, 3 examples", items: ["Writes the shortest phrase that answers, only from the 5 chunks", "Says “I don't know” when no chunk has the answer", "3 labelled examples from the tested domain's training set", "About USD 0.0001 per answer"] },
  ];
  sides.forEach((c) => {
    card(s, c.x, 1.55, 5.9, 5.25, C.background2);
    s.addShape(S.roundRect, { x: c.x, y: 1.55, w: 5.9, h: 1.05, fill: { color: c.fill }, line: { type: "none" }, rectRadius: 0.12 });
    text(s, [{ text: c.head, options: { bold: true, fontSize: 24, breakLine: true } }, { text: c.sub, options: { fontSize: 16 } }], { x: c.x + 0.3, y: 1.55, w: 5.3, h: 1.05, valign: "middle", color: C.background1 });
    text(s, bullets(c.items, { paraSpaceAfter: 16 }), { x: c.x + 0.35, y: 2.95, w: 5.2, h: 3.7, fontSize: 21, color: INK });
  });
}

// ---------- 7. metric ----------
{
  const s = slideOf("BERTScore: meaning, not exact words", "Data and models",
    "I use BERTScore as the main metric because the generative system often answers with a short phrase or a sentence while the reference is a few words, so exact match would punish wording. BERTScore compares the meaning of the two texts using a language model, and I rescale it so zero means as similar as a random pair and 100 means identical. An answer counts as right if it scores at least 60. The table shows why I do not trust it blindly. For the reference 10 mg, the correct but wordier answer scores 41. But the wrong answer 20 mg scores 90.5, higher than the correct one, because the two look almost the same. So my error analysis specifically looks for wrong answers that score high.");
  text(s, bullets(["Compares the meaning of the answer and the reference with a language model (roberta-large)", "Rescaled: 0 is as similar as a random pair, 100 is identical", "In this project an answer is right at 60 or more", "Weakness: a wrong number or name can look like the right one"], { paraSpaceAfter: 16 }), { x: 0.6, y: 1.65, w: 5.7, h: 5.0, fontSize: 21, color: INK });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } });
  const cell = (v, c) => ({ text: v, options: { bold: true, color: c, align: "center" } });
  const rows = [
    [hdr("Answer given"), hdr("BERTScore")],
    ["10 mg", cell("100.0", "2F8A44")],
    ["The usual dose is 10 mg daily", cell("41.4", GREY)],
    [{ text: "20 mg", options: { bold: true } }, cell("90.5", "C0550A")],
    ["a different drug entirely", cell("11.3", GREY)],
  ];
  text(s, "Reference answer: “10 mg”", { x: 6.6, y: 1.6, w: 6.1, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  s.addTable(rows, { x: 6.6, y: 2.1, w: 6.13, colW: [4.2, 1.93], rowH: 0.62, fontSize: 17, color: INK, border: { type: "solid", pt: 0.5, color: GRID }, valign: "middle", margin: [0.05, 0.15, 0.05, 0.15] });
  card(s, 6.6, 5.4, 6.13, 1.4, "FFE9D6");
  text(s, "A wrong number scores higher than the correct, wordier answer. The error analysis looks for these cases.", { x: 6.85, y: 5.4, w: 5.65, h: 1.4, fontSize: 18, bold: true, color: "7A3300", valign: "middle" });
}

// ---------- 8. results ----------
section("Results");
{
  const s = slideOf("Both systems lose accuracy in domain B", "Results",
    "This is the main result. Each system is tested in its own domain. The non-generative system scores 75.2 on SQuAD and 35.9 on COVID-QA, a drop of 39.3 points, which is 52 percent of its SQuAD score. The generative system scores 86.0 and 56.1, a drop of 29.9 points, 35 percent. The generative system is better in both domains and it loses less. The gap between the two drops is 9.3 points, with a 95 percent bootstrap interval from 3.0 to 15.8, so it is unlikely to be chance. The intervals on each bar are about plus or minus 3 points. These are single runs on one sample of questions.");
  s.addChart(pres.charts.BAR, [
    { name: "Non-generative", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [75.2, 35.9] },
    { name: "Generative", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [86.0, 56.1] },
  ], Object.assign({}, chartBase, { x: 0.6, y: 1.5, w: 7.6, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [BLUE, ORANGE], barGapWidthPct: 60,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 16, dataLabelColor: INK, dataLabelFormatCode: "0.0",
    catAxisLabelFontSize: 16, valAxisLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
    showLegend: true, legendPos: "b", legendFontSize: 15, showTitle: true, title: "BERTScore F1 (0 to 100), BM25 retrieval", titleFontSize: 16 }));
  const stats = [["−39.3", "non-generative: 52% of its SQuAD score", BLUE], ["−29.9", "generative: 35% of its SQuAD score", ORANGE], ["9.3", "gap between the drops, 95% interval 3.0 to 15.8", C.text2 === undefined ? INK : NAVY]];
  stats.forEach(([big, small, col], i) => {
    card(s, 8.6, 1.55 + i * 1.78, 4.13, 1.6, C.background2);
    text(s, big, { x: 8.85, y: 1.62 + i * 1.78, w: 3.7, h: 0.8, bold: true, fontSize: 40, color: col, valign: "middle" });
    text(s, small, { x: 8.85, y: 2.42 + i * 1.78, w: 3.7, h: 0.6, fontSize: 14, color: GREY });
  });
}

// ---------- 9. four groups ----------
{
  const s = slideOf("Where the two systems agree and differ", "Results",
    "To explain the numbers I sorted every test question into four groups: both systems right, only the non-generative one right, only the generative one right, and both wrong, where right means a BERTScore of at least 60. In SQuAD, 316 of 500 questions are right for both and only 43 are wrong for both. In COVID-QA only 142 of 539 are right for both, and 223 are wrong for both, over 41 percent. The generative system is right alone far more often than the reader is, 103 and 135 questions against 38 and 39, but the reader does win sometimes, so the two are not simply nested.");
  s.addChart(pres.charts.BAR, [
    { name: "Both right", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [316, 142] },
    { name: "Only non-generative right", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [38, 39] },
    { name: "Only generative right", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [103, 135] },
    { name: "Both wrong", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [43, 223] },
  ], Object.assign({}, chartBase, { x: 0.6, y: 1.5, w: 8.2, h: 5.3, barDir: "bar", barGrouping: "percentStacked", chartColors: [GREEN, BLUE, ORANGE, PURPLE], barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "ctr", dataLabelFontSize: 16, dataLabelColor: "FFFFFF", dataLabelFormatCode: "0",
    catAxisLabelFontSize: 16, catAxisOrientation: "maxMin", valAxisLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 14, showTitle: true, title: "Number of test questions in each group (cutoff: BERTScore 60)", titleFontSize: 16 }));
  card(s, 9.2, 1.55, 3.53, 2.4, C.background2);
  text(s, "43 → 223", { x: 9.4, y: 1.7, w: 3.2, h: 0.9, bold: true, fontSize: 40, color: PURPLE, valign: "middle" });
  text(s, "questions where both systems are wrong, in SQuAD (of 500) and in COVID-QA (of 539)", { x: 9.4, y: 2.6, w: 3.2, h: 1.2, fontSize: 15, color: GREY });
  card(s, 9.2, 4.15, 3.53, 2.65, C.background2);
  text(s, "103 and 135", { x: 9.4, y: 4.3, w: 3.2, h: 0.8, bold: true, fontSize: 32, color: ORANGE, valign: "middle" });
  text(s, "questions only the generative system gets right, against 38 and 39 for the reader. The reader still wins sometimes.", { x: 9.4, y: 5.1, w: 3.2, h: 1.55, fontSize: 15, color: GREY });
}

// ---------- 10. why wrong ----------
{
  const s = slideOf("Why the generative answers are wrong", "Results",
    "For each wrong generative answer I checked whether retrieval missed the passage with the reference answer, or whether the passage was retrieved and the model still got it wrong. In SQuAD, 81 answers were wrong: 29 were retrieval misses and 52 were not. In COVID-QA, 262 were wrong: 69 retrieval misses and 193 not. So in the medical domain most errors happen even when the right passage was in front of the model. One caution: that second group includes answers that are right but sized differently from the reference, for example a longer phrase, and BERTScore penalises that too, so not all of them are misreadings. The reader's numbers look similar: 146 wrong in SQuAD and 358 in COVID-QA.");
  s.addChart(pres.charts.BAR, [
    { name: "Retrieval missed the passage", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [29, 69] },
    { name: "Had the passage, still wrong", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [52, 193] },
  ], Object.assign({}, chartBase, { x: 0.6, y: 1.5, w: 7.2, h: 5.3, barDir: "col", barGrouping: "stacked", chartColors: [GREY, ORANGE], barGapWidthPct: 70,
    showValue: true, dataLabelPosition: "ctr", dataLabelFontSize: 18, dataLabelColor: "FFFFFF", dataLabelFormatCode: "0",
    catAxisLabelFontSize: 16, valAxisLabelFontSize: 12, valAxisMinVal: 0, showLegend: true, legendPos: "b", legendFontSize: 14,
    showTitle: true, title: "Wrong generative answers (81 in SQuAD, 262 in COVID-QA)", titleFontSize: 16 }));
  card(s, 8.2, 1.55, 4.53, 2.5, C.background2);
  text(s, "69 of 262", { x: 8.45, y: 1.65, w: 4.0, h: 0.9, bold: true, fontSize: 38, color: GREY, valign: "middle" });
  text(s, "COVID-QA answers were wrong because retrieval missed the passage", { x: 8.45, y: 2.55, w: 4.0, h: 1.3, fontSize: 16, color: INK });
  card(s, 8.2, 4.25, 4.53, 2.55, C.background2);
  text(s, "193 of 262", { x: 8.45, y: 4.35, w: 4.0, h: 0.9, bold: true, fontSize: 38, color: ORANGE, valign: "middle" });
  text(s, "were wrong with the passage in front of the model. Some are right answers sized differently from the reference.", { x: 8.45, y: 5.25, w: 4.0, h: 1.4, fontSize: 16, color: INK });
}

// ---------- 11. examples ----------
{
  const s = slideOf("Two examples from the error analysis", "Results",
    "Two real examples. On the left, a COVID-QA question from the group where only the generative system is right. The reference is the three temperatures. The reader, which can only copy, picked a span about Iceland from a different passage and scored minus 13. Nova Lite found the temperatures in the right passage and scored 100. On the right, the metric's weakness. For a SQuAD question about the year Doctor Who began in HDTV, the reference is 2009 and the system answered 2015. That is wrong, but BERTScore gave it 86, which my cutoff of 60 counts as right. A second example in the notebook: 35 percent against a reference of 42 percent, also 86. I found 16 answers like this, counting each system separately.");
  const ex = [
    { x: 0.6, tag: "Only the generative system is right (COVID-QA)", col: ORANGE, rows: [["Question", "At what temperatures was the assay completed?"], ["Reference", "32uC, 37uC, 42uC"], ["Non-generative", "“and adapted to Iceland's particular global situation”"], ["Generative", "“32uC, 37uC, 42uC”"]], foot: "BERTScore: non-generative −13, generative 100" },
    { x: 6.83, tag: "A wrong answer that BERTScore likes (SQuAD)", col: PURPLE, rows: [["Question", "In what year did Doctor Who begin being shown in HDTV?"], ["Reference", "2009"], ["Non-generative", "2015"], ["Also seen", "“35 %” for a reference of “42 %” (COVID-QA), also 86"]], foot: "BERTScore for “2015”: 86, which counts as right at 60" },
  ];
  ex.forEach((e) => {
    card(s, e.x, 1.55, 5.9, 5.25, C.background2);
    s.addShape(S.roundRect, { x: e.x, y: 1.55, w: 5.9, h: 0.75, fill: { color: e.col }, line: { type: "none" }, rectRadius: 0.12 });
    text(s, e.tag, { x: e.x + 0.3, y: 1.55, w: 5.3, h: 0.75, valign: "middle", bold: true, fontSize: 16, color: C.background1 });
    e.rows.forEach(([k, v], i) => {
      text(s, k, { x: e.x + 0.3, y: 2.5 + i * 0.85, w: 1.6, h: 0.8, fontSize: 14, bold: true, color: GREY });
      text(s, v, { x: e.x + 1.95, y: 2.5 + i * 0.85, w: 3.7, h: 0.8, fontSize: 16, color: INK });
    });
    text(s, e.foot, { x: e.x + 0.3, y: 6.05, w: 5.3, h: 0.6, fontSize: 15, bold: true, color: e.col === PURPLE ? "7A3F6D" : "B85A00", valign: "middle" });
  });
}

// ---------- 12. adaptation and retrieval ----------
{
  const s = slideOf("What helps: new-domain data, keyword search", "Results",
    "Two extra results. On the left, all tested on COVID-QA. A reader trained only on COVID-QA, with just 1,480 questions, scores 35.9. A reader trained on SQuAD scores 44.0 even though it never saw COVID text. A reader trained on SQuAD first and then on COVID-QA scores 52.4, the best of the readers. For the generative system, switching the three examples from SQuAD to COVID-QA moves it from 53.4 to 56.1. On the right, retrieval: I compared BM25 with an Amazon Bedrock Knowledge Base using embeddings, on the identical chunks. BM25 found the right chunk in the top five more often in both domains, and the gap is large for COVID-QA, 87.0 percent against 68.8.");
  s.addChart(pres.charts.BAR, [
    { name: "BERTScore on COVID-QA", labels: ["Reader: COVID-QA only", "Reader: SQuAD only", "Reader: SQuAD, then COVID-QA", "Generative: SQuAD examples", "Generative: COVID-QA examples"], values: [35.9, 44.0, 52.4, 53.4, 56.1] },
  ], Object.assign({}, chartBase, { x: 0.6, y: 1.5, w: 6.5, h: 5.3, barDir: "bar", barGrouping: "clustered", chartColors: [BLUE, BLUE, BLUE, ORANGE, ORANGE], barGapWidthPct: 40, invertedColors: undefined,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 15, dataLabelColor: INK, dataLabelFormatCode: "0.0",
    catAxisLabelFontSize: 13, catAxisOrientation: "maxMin", valAxisLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 70, valAxisHidden: true, valGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "Tested on COVID-QA (BERTScore)", titleFontSize: 16 }));
  s.addChart(pres.charts.BAR, [
    { name: "BM25", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [92.4, 87.0] },
    { name: "Knowledge Base", labels: ["SQuAD (A)", "COVID-QA (B)"], values: [87.2, 68.8] },
  ], Object.assign({}, chartBase, { x: 7.4, y: 1.5, w: 5.33, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [GREEN, GREY], barGapWidthPct: 60,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 15, dataLabelColor: INK, dataLabelFormatCode: "0.0",
    catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
    showLegend: true, legendPos: "b", legendFontSize: 14, showTitle: true, title: "Right chunk in the top 5 (%)", titleFontSize: 16 }));
}

// ---------- 13. agent ----------
section("Engineering");
{
  const s = slideOf("The agent did not beat plain RAG", "Engineering",
    "I also built an agent with the Strands framework, deployed on Amazon Bedrock AgentCore Runtime. It can search the documents, ask the reader for a span, and check that its answer appears in the passage it cites. A code guardrail replaces any answer that fails that check with I don't know. I expected it to help, but with BM25 it scored below plain RAG in both domains: 77.3 against 86.0 in SQuAD and 46.8 against 53.4 in COVID-QA, and the intervals exclude zero. Part of the reason is my own safety limit: it stops after eight tool calls, and it reached that limit on about 7 to 8 percent of questions, often after it had already found the right passage. It also costs about seven times as much per question. So I report it as an extra that did not help, not as an improvement.");
  text(s, bullets(["Strands agent on Bedrock AgentCore Runtime", "Tools: search the documents, ask the reader, check the answer against the passage", "Code guardrail: unsupported answers become “I don't know”", "Limit of 8 tool calls and retries for temporary errors"]), { x: 0.6, y: 1.65, w: 5.6, h: 3.1, fontSize: 18, color: INK });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: NAVY }, align: "center" } });
  const rows = [
    [{ text: "BERTScore, BM25", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } }, hdr("SQuAD"), hdr("COVID-QA")],
    [{ text: "Reader", options: { bold: true } }, { text: "75.2", options: { align: "center" } }, { text: "44.0", options: { align: "center" } }],
    [{ text: "Plain RAG", options: { bold: true } }, { text: "86.0", options: { align: "center" } }, { text: "53.4", options: { align: "center" } }],
    [{ text: "Agent", options: { bold: true } }, { text: "77.3", options: { align: "center", bold: true, color: "C0550A" } }, { text: "46.8", options: { align: "center", bold: true, color: "C0550A" } }],
  ];
  s.addTable(rows, { x: 6.6, y: 1.65, w: 6.13, colW: [2.6, 1.77, 1.76], rowH: 0.62, fontSize: 18, color: INK, border: { type: "solid", pt: 0.5, color: GRID }, valign: "middle" });
  text(s, "All three trained or prompted on SQuAD and tested in both domains.", { x: 6.6, y: 4.2, w: 6.13, h: 0.5, fontSize: 13, color: GREY });
  card(s, 0.6, 5.0, 12.13, 1.8, C.background2);
  const st = [["7.2% and 7.8%", "of questions reached the 8-call limit (SQuAD, COVID-QA)"], ["about 7×", "the cost per question of plain RAG"], ["−8.7 and −6.6", "points against plain RAG; both intervals exclude 0"]];
  st.forEach(([big, small], i) => {
    text(s, big, { x: 0.9 + i * 4.0, y: 5.15, w: 3.7, h: 0.75, bold: true, fontSize: 30, color: ORANGE, valign: "middle" });
    text(s, small, { x: 0.9 + i * 4.0, y: 5.9, w: 3.6, h: 0.8, fontSize: 14, color: INK });
  });
}

// ---------- 14. decisions ----------
{
  const s = slideOf("Key technical decisions", "Engineering",
    "Five decisions shaped the results. First, BM25 and the Knowledge Base index exactly the same chunks, so any difference in retrieval is down to the retriever, not the data. Second, the main design tests each system in its own domain, and the cross-domain runs are an extra, which matches how the question is posed. Third, BERTScore is the main metric but I fixed a cutoff, showed how sensitive it is at 50, 60 and 70, and looked for the cases where it is fooled. Fourth, safety rules live in code and tests, not only in prompts: the grounding check and the eight-call limit. Fifth, everything on AWS is defined as code with least-privilege permissions, and the tests fail if someone adds a wildcard.");
  const items = [
    ["Same chunks for every retriever", "BM25 and the Knowledge Base index identical 200-word chunks, so retrieval is compared fairly"],
    ["Each system tested in its own domain", "The main table follows the study design; cross-domain runs are labelled as an extra"],
    ["A cutoff, and a check on the metric", "BERTScore of 60 counts as right; results shown at 50, 60 and 70; wrong answers that score high are listed"],
    ["Safety rules in code, not only prompts", "A grounding check and an 8-call limit, each covered by a test with a scripted model"],
    ["Infrastructure as code, tested", "CDK stack with least-privilege IAM; tests fail on wildcard Bedrock permissions"],
  ];
  items.forEach(([h, d], i) => {
    const wide = i >= 3;                       // the second row has two wider cards
    const col = wide ? i - 3 : i, row = wide ? 1 : 0;
    const w = wide ? 5.95 : 3.93, x = wide ? 0.6 + col * 6.18 : 0.6 + col * 4.1, y = 1.55 + row * 2.7;
    card(s, x, y, w, 2.5, C.background2);
    badge(s, x + 0.25, y + 0.25, 0.55, String(i + 1), i % 2 ? ORANGE : BLUE, 18);
    text(s, h, { x: x + 0.95, y: y + 0.2, w: w - 1.15, h: 0.7, bold: true, fontSize: 18, color: C.text2, valign: "middle" });
    text(s, d, { x: x + 0.3, y: y + 1.05, w: w - 0.6, h: 1.35, fontSize: 16, color: INK });
  });
}

// ---------- 15. challenges ----------
{
  const s = slideOf("Problems I found and fixed", "Engineering",
    "Testing found real problems, and fixing them is a big part of this project. One question made the agent search 86 times, 87 tool calls and 22 cents on a single question, so I added a hard limit of eight calls and a test. Temporary Bedrock errors stopped three long runs, so the agent now retries the known temporary ones and still stops on errors that should stop a run. The agent's cost and latency never reached CloudWatch because the container was not set to export them; I found it while checking the dashboard. A Glue job could not install the project because CDK renamed the package file. A bug that only appeared on a full run on Windows read files with the wrong text encoding. And the organisation blocked a Region, and a Knowledge Base data source got stuck while deleting.");
  const items = [
    ["A runaway agent", "86 searches on one question (USD 0.22). Fixed with a hard limit of 8 calls and a test"],
    ["Temporary Bedrock errors", "Stopped three long runs. Now retried, but real errors still stop a run"],
    ["Missing agent metrics", "Cost and latency never reached CloudWatch. Fixed with one setting and a test"],
    ["A Glue job that could not install", "CDK renamed the package file and pip rejected it. Fixed in the upload step"],
    ["A Windows-only bug", "Full runs crashed on a non-English character. Every file now names UTF-8"],
    ["A blocked Region, a stuck deletion", "Moved to us-east-2; deleting the stack again finished it. Both are in the guide"],
  ];
  items.forEach(([h, d], i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.6 + col * 4.1, y = 1.55 + row * 2.7, w = 3.93;
    card(s, x, y, w, 2.5, C.background2);
    badge(s, x + 0.25, y + 0.25, 0.55, String(i + 1), i % 2 ? ORANGE : BLUE, 18);
    text(s, h, { x: x + 0.95, y: y + 0.2, w: w - 1.15, h: 0.7, bold: true, fontSize: 18, color: C.text2, valign: "middle" });
    text(s, d, { x: x + 0.3, y: y + 1.05, w: w - 0.6, h: 1.35, fontSize: 16, color: INK });
  });
}

// ---------- 16. demo ----------
section("Wrap-up");
{
  const s = slideOf("The live demo, step by step", "Wrap-up",
    "This is the plan for the live demo, about six minutes in total. Step one, the local showcase page: I pick a question from each of the four groups and show the retrieved passages, the reader's span in blue and Nova Lite's answer in orange, with the reference and both BERTScores. Step two, I type my own question to show it works on new text. Step three, the AWS page: plain RAG next to the agent, through API Gateway and Lambda, with the agent's steps visible. Step four, an unanswerable question, to show it can say I don't know. Step five, back to the slides for the numbers.");
  const steps = [
    ["Showcase page", "Pick a test question from each of the four groups; see the passages, both answers, the reference and BERTScore", "2 min"],
    ["Ask my own question", "Type a COVID-19 question; the reader copies, Nova Lite writes", "1 min"],
    ["AWS page: RAG vs agent", "Same question through API Gateway and Lambda; the agent's steps and grounding check are shown", "1 min"],
    ["An unanswerable question", "The agent should say “I don't know” instead of guessing", "30 s"],
    ["Back to the numbers", "Results, four groups, and what went wrong", "1.5 min"],
  ];
  steps.forEach(([h, d, t], i) => {
    const y = 1.55 + i * 1.04;
    card(s, 0.6, y, 12.13, 0.92, C.background2);
    badge(s, 0.85, y + 0.17, 0.58, String(i + 1), i % 2 ? ORANGE : BLUE, 18);
    text(s, h, { x: 1.7, y, w: 3.6, h: 0.92, bold: true, fontSize: 18, color: C.text2, valign: "middle" });
    text(s, d, { x: 5.4, y, w: 6.2, h: 0.92, fontSize: 14, color: INK, valign: "middle" });
    text(s, t, { x: 11.7, y, w: 0.9, h: 0.92, fontSize: 14, bold: true, color: GREY, align: "right", valign: "middle" });
  });
}

// ---------- 17. skills ----------
{
  const s = slideOf("Skills this project shows", "Wrap-up",
    "Here is what the project demonstrates, by area. AI agents: a tool-using agent with a guardrail, deployed and evaluated against a baseline. Data engineering: an ETL pipeline, chunking, a split by paper, and a stratified sample. Machine learning: fine-tuning a span model and designing an evaluation around a metric's weaknesses. Backend: Lambda and API Gateway with Bedrock calls. Frontend: two small web pages with highlighted answer spans. Security: API keys, least privilege, no stored secrets. Operations: infrastructure as code, metrics, cost tracking, and a documented teardown.");
  const areas = [
    ["AI agents", "Strands agent on AgentCore with tools, a guardrail, a call limit; compared with a baseline"],
    ["Data engineering", "ETL, 200-word chunks, split by paper, stratified sample, Glue and S3"],
    ["Machine learning", "Fine-tuned DistilBERT, domain adaptation, BERTScore, bootstrap intervals, error analysis"],
    ["Backend", "Lambda behind API Gateway, Bedrock calls, Knowledge Base retrieval, cost per call"],
    ["Frontend", "Two web pages: side-by-side answers, highlighted spans, dark mode"],
    ["Security", "API key and rate limit, private S3, least-privilege IAM enforced by tests, no stored keys"],
    ["Operations", "CDK, CloudWatch metrics and budget, a documented teardown, per-run cost records"],
  ];
  areas.forEach(([h, d], i) => {
    const col = i % 4, row = Math.floor(i / 4);
    const x = 0.6 + col * 3.07, y = 1.55 + row * 2.75, w = 2.9;
    card(s, x, y, w, 2.55, C.background2);
    text(s, h, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.55, bold: true, fontSize: 18, color: i % 2 ? ORANGE : BLUE, valign: "middle" });
    text(s, d, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 1.6, fontSize: 15, color: INK });
  });
  card(s, 0.6 + 3 * 3.07, 1.55 + 2.75, 2.9, 2.55, C.text2);
  text(s, "Everything above was built, run and measured", { x: 0.6 + 3 * 3.07 + 0.25, y: 1.55 + 2.75, w: 2.4, h: 2.55, bold: true, fontSize: 18, color: C.background1, valign: "middle" });
}

// ---------- 18. numbers and next ----------
{
  const s = slideOf("By the numbers, and what is next", "Wrap-up",
    "Some numbers to close. 1,039 test questions were scored, 500 plus 539. The repository has 67 offline tests. The AWS stack is about 25 resources and deployed in roughly two minutes. The three readers trained in about six minutes on a local GPU. And the model calls for the whole study cost about 2.4 dollars as recorded, a little more in reality because failed attempts are not metered. On the right, what I would do next: test a prompt that allows longer answers, because many COVID-QA references are about twelve words; give the agent a higher limit or a stricter prompt; train both readers for the same number of epochs, which I did not do; and repeat each run to measure the model's own variation. Thank you.");
  const stats = [["1,039", "test questions scored"], ["67", "offline tests"], ["~25", "AWS resources in CDK"], ["~6 min", "to train three readers"], ["~USD 2.4", "model calls for the study"], ["~2 min", "to deploy the stack"]];
  stats.forEach(([big, small], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 3.2, y = 1.55 + row * 1.75, w = 3.05;
    card(s, x, y, w, 1.6, C.background2);
    text(s, big, { x: x + 0.2, y: y + 0.1, w: w - 0.4, h: 0.85, bold: true, fontSize: 32, color: i % 2 ? ORANGE : BLUE, valign: "middle" });
    text(s, small, { x: x + 0.2, y: y + 0.95, w: w - 0.4, h: 0.6, fontSize: 14, color: GREY });
  });
  card(s, 7.2, 1.55, 5.53, 5.15, C.text2);
  text(s, "What is next", { x: 7.5, y: 1.7, w: 5.0, h: 0.6, bold: true, fontSize: 24, color: C.background1 });
  text(s, bullets(["Test a prompt that allows longer answers (many COVID-QA references are about 12 words)", "Raise the agent's call limit or tighten its prompt", "Train both readers for the same number of epochs", "Repeat each run to measure the language model's own variation"]), { x: 7.5, y: 2.45, w: 5.0, h: 4.1, fontSize: 18, color: C.background1 });
}

pres.writeFile({ fileName: OUT }).then(async () => {
  // write the theme colors into the deck (pptxgenjs only writes the fonts); the helper ships with the pptx skill
  const helper = process.env.PPTX_THEME_HELPER;
  if (helper && fs.existsSync(helper)) {
    await require(helper).applyTheme(OUT, THEME);
    console.log("applied theme");
  } else {
    console.log("theme helper not found: set PPTX_THEME_HELPER to apply_theme.js (scheme colors would show Office's palette)");
  }
  console.log("wrote " + OUT);
});
