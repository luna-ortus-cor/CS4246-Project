// CS5446 Group 5 presentation deck (light theme, ~15 min). Build: node build.js
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const md = require("react-icons/md");
const fa = require("react-icons/fa");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const THEME = {
  name: "Push-T Group 5",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "52606D", lt2: "F2F5F8",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "9AA5B1",
    accent5: "6250D6", accent6: "E34948", hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = THEME.colors;
const BORDER = "DDE3EA";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Planning with a Frozen LLM or a Learned Policy?";
pres.author = "CS5446 Group 5";
const C = pres.SchemeColor;

const W = 13.33, M = 0.6;

pres.defineSlideMaster({
  title: "TITLE_SLIDE",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: 6.6, h: 1.9,
      fontSize: 38, bold: true, color: C.text1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.05, w: 6.6, h: 0.9,
      fontSize: 18, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.85,
      fontSize: 32, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// Small reusable pieces -------------------------------------------------------
function card(slide, x, y, w, h, name, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: fill }, line: { color: BORDER, width: 0.75 }, objectName: name });
}
function pill(slide, x, y, text, color, name, w = 1.5) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.32, rectRadius: 0.16,
    fill: { color }, line: { color, width: 0.5 }, objectName: name + " pill" });
  slide.addText(text, { x, y, w, h: 0.32, fontSize: 11, bold: true, color: C.background1,
    align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " pill text" });
}
function stat(slide, x, y, w, big, label, color, name) {
  slide.addText(big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color, margin: 0,
    valign: "bottom", isTextBox: true, objectName: name + " number" });
  slide.addText(label, { x, y: y + 0.88, w, h: 0.6, fontSize: 14, color: C.text2, margin: 0,
    valign: "top", isTextBox: true, objectName: name + " label" });
}
function ownerTag(slide, name) {
  slide.addText([{ text: "Methodology · ", options: { color: C.text2 } }, { text: name, options: { bold: true, color: C.text1 } }],
    { x: M, y: 6.95, w: 4.5, h: 0.3, fontSize: 11, margin: 0, isTextBox: true, objectName: "owner tag" });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, dataLabelColor: HEX.dk1 };

(async () => {
  const ic = {
    flag: await icon(fa.FaFlagCheckered, HEX.dk1), clock: await icon(fa.FaRegClock, HEX.dk1),
    cogs: await icon(fa.FaCogs, HEX.dk1), redo: await icon(fa.FaRedo, HEX.dk1),
    brain: await icon(fa.FaComments, HEX.accent2), robot: await icon(fa.FaRobot, HEX.accent1),
    hand: await icon(fa.FaHandPointer, HEX.accent1), sitemap: await icon(fa.FaSitemap, HEX.accent3),
    layer: await icon(fa.FaLayerGroup, HEX.accent5), bolt: await icon(fa.FaBolt, HEX.accent1),
    dirs: {
      N: await icon(md.MdNorth, HEX.dk1), NE: await icon(md.MdNorthEast, HEX.dk1), E: await icon(md.MdEast, HEX.dk1),
      SE: await icon(md.MdSouthEast, HEX.dk1), S: await icon(md.MdSouth, HEX.dk1), SW: await icon(md.MdSouthWest, HEX.dk1),
      W: await icon(md.MdWest, HEX.dk1), NW: await icon(md.MdNorthWest, HEX.dk1), none: await icon(md.MdBlock, HEX.accent4),
    },
    rotL: await icon(md.MdRotateLeft, HEX.dk1), rotR: await icon(md.MdRotateRight, HEX.dk1),
    rotNone: await icon(md.MdBlock, HEX.accent4),
  };

  // 1. Title ------------------------------------------------------------------
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE_SLIDE", sectionTitle: "Introduction" });
  pill(s, M, 1.45, "CS5446 · Group 5", C.text1, "course", 1.9);
  s.addText("Planning with a frozen LLM or a learned policy?", { placeholder: "title" });
  s.addText("A common benchmark for hierarchical control of Push-T", { placeholder: "body" });
  s.addText("Jin Yiting · Marcus Chan · Russell Ng · Cheong Rui Feng · Kwan Li Hao",
    { x: M, y: 6.3, w: 7.2, h: 0.4, fontSize: 14, color: C.text2, margin: 0, isTextBox: true, objectName: "team" });
  card(s, 7.95, 0.95, 4.8, 5.6, "gif frame", C.background1);
  s.addImage({ path: "assets/scripted.gif", x: 8.15, y: 1.15, w: 4.4, h: 4.4, objectName: "Push-T animation",
    altText: "Animation: the scripted controller pushes the grey T onto the green goal" });
  s.addText("The task: push the grey T onto the green goal with the blue pusher",
    { x: 8.15, y: 5.65, w: 4.4, h: 0.7, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "gif caption" });
  s.addNotes("Hi, we are Group 5. Our project asks a simple question: if you split a hard control task into a high-level planner and a low-level worker, can a frozen large language model act as the planner, and how does it compare with planners and policies trained by reinforcement learning? We test this on Push-T, shown on the right.");

  // 2. Push-T -----------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Push-T: precise pushing with a single point of contact", { placeholder: "title" });
  card(s, M, 1.55, 5.2, 5.2, "gif frame", C.background1);
  s.addImage({ path: "assets/scripted.gif", x: M + 0.2, y: 1.75, w: 4.8, h: 4.8, objectName: "Push-T animation",
    altText: "Animation of a Push-T episode solved by the scripted controller" });
  stat(s, 6.6, 1.65, 6.0, "1 contact", "The block only moves while pushed, and every push also rotates it", C.text1, "contact");
  stat(s, 6.6, 3.35, 6.0, "≈ 2 px", "Success needs > 95% overlap with the goal — about 2 px and 1.5° of error", C.accent2, "precision");
  stat(s, 6.6, 5.05, 6.0, "65%", "Best published success: Diffusion Policy trained on 206 human demos", C.accent1, "published");
  s.addNotes("Push-T is a 2D physics task: a disc pusher must push a T-shaped block into a target pose. It is hard because there is only one point of contact, every push both translates and rotates the block, and success requires more than 95 percent overlap, which in practice means about 2 pixels and 1.5 degrees of error. The best public imitation-learning policies reach about 65 percent success.");

  // 3. Idea -------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Our idea: split the task into a planner and a worker", { placeholder: "title" });
  const bx = [M, 3.75, 6.9, 10.05], bw = 2.65, by = 1.8, bh = 1.75;
  const boxes = [
    ["Planner", "What should the T do next?", C.accent2, "greedy · LLM · PPO"],
    ["Command", "down-right + clockwise", C.text1, "26 readable words"],
    ["Worker", "How should the pusher move?", C.accent1, "scripted · PPO · CEM"],
    ["Push-T", "physics at 10 Hz, 30 s", C.accent4, "the environment"],
  ];
  boxes.forEach(([t, d, col, sub], i) => {
    card(s, bx[i], by, bw, bh, t + " box");
    s.addText(t, { x: bx[i] + 0.2, y: by + 0.15, w: bw - 0.4, h: 0.45, fontSize: 20, bold: true, color: col, margin: 0, isTextBox: true, objectName: t + " title" });
    s.addText(d, { x: bx[i] + 0.2, y: by + 0.62, w: bw - 0.4, h: 0.6, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: t + " text" });
    s.addText(sub, { x: bx[i] + 0.2, y: by + 1.22, w: bw - 0.4, h: 0.4, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: t + " sub" });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: bx[i] + bw + 0.1, y: by + bh / 2 - 0.17, w: 0.3, h: 0.34,
      fill: { color: C.accent4 }, line: { color: C.accent4, width: 0 }, objectName: "arrow " + i });
  });
  const qs = [[ic.brain, "Can a frozen LLM be the planner — zero-shot, no training?"],
              [ic.robot, "How does it compare with planners and policies learned by RL?"]];
  qs.forEach(([img, q], i) => {
    const x = M + i * 6.15;
    card(s, x, 4.35, 5.95, 1.6, "question " + (i + 1), C.background1);
    s.addImage({ data: img, x: x + 0.3, y: 4.8, w: 0.7, h: 0.7, objectName: "question icon " + (i + 1) });
    s.addText(q, { x: x + 1.25, y: 4.5, w: 4.5, h: 1.3, fontSize: 18, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: "question text " + (i + 1) });
  });
  s.addText("Every planner can be paired with every worker through the same interface.",
    { x: M, y: 6.3, w: 12, h: 0.4, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "note" });
  s.addNotes("Our approach: a planner decides what should happen to the block next and issues a human-readable command, such as move down-right and rotate clockwise. A worker turns that into pusher motions. Because the commands are words, the planner can be a frozen LLM. Our two questions: can the LLM plan zero-shot, and how does it compare with learned planners and with flat policies? Key design choice: every planner and worker share one interface, so we can swap them.");

  // 4. Benchmark -------------------------------------------------------------
  pres.addSection({ title: "Setup" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("A fair fight: one frozen benchmark for every method", { placeholder: "title" });
  ownerTag(s, "Yiting");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text1 }, fontSize: 14 };
  s.addTable([
    [{ text: "Split", options: hdr }, { text: "Seeds", options: hdr }, { text: "Used for", options: hdr }],
    ["Train", "0 – 99,999", "training, data collection"],
    ["Dev", "200,000 – 200,099", "tuning prompts and models"],
    [{ text: "Test", options: { bold: true } }, { text: "100,000 – 100,499", options: { bold: true } }, { text: "final numbers only", options: { bold: true } }],
  ], { x: M, y: 1.75, w: 6.6, colW: [1.2, 2.4, 3.0], fontSize: 14, color: C.text1, fontFace: "Arial",
    border: { type: "solid", color: BORDER, pt: 0.75 }, fill: { color: C.background1 }, rowH: 0.55, valign: "middle",
    objectName: "splits table" });
  s.addText("Each run writes one result file: per-episode outcomes, git commit, interface version.",
    { x: M, y: 4.25, w: 6.6, h: 0.7, fontSize: 14, color: C.text2, margin: 0, isTextBox: true, objectName: "result file note" });
  const conds = [[ic.flag, "500 test episodes", "same start poses for everyone"],
                 [ic.clock, "30 s at 10 Hz", "300 actions per episode"],
                 [ic.cogs, "Same physics & goal", "T kept inside the walls"],
                 [ic.redo, "5 training runs", "per learned method, mean ± s.d."]];
  conds.forEach(([img, t, d], i) => {
    const x = 7.75 + (i % 2) * 2.55, y = 1.75 + Math.floor(i / 2) * 2.3;
    card(s, x, y, 2.35, 2.05, "condition " + i);
    s.addImage({ data: img, x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, objectName: "condition icon " + i });
    s.addText(t, { x: x + 0.25, y: y + 0.9, w: 1.95, h: 0.5, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "condition title " + i });
    s.addText(d, { x: x + 0.25, y: y + 1.35, w: 1.95, h: 0.55, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "condition text " + i });
  });
  s.addNotes("To compare four families of methods built by five people, we froze a benchmark in code. Seeds fix the start pose. Training uses seeds below 100,000, tuning uses the dev split, and the 500 test episodes are only used for final numbers. Everyone gets 30 seconds per episode at 10 actions per second, the same physics and the same goal, and learned methods are trained five times.");

  // 5. Interface design study -----------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("First, design the command language", { placeholder: "title" });
  ownerTag(s, "Yiting");
  const designs = ["6 single-axis (proposal)", "+ commanded-axis done", "+ capped steps", "coarse + fine sizes",
    "3 sizes", "8 dirs, no rotation combos", "4 dirs × rotation", "8 dirs × rotation, uncapped", "8 dirs × rotation, capped", "same, 60 px / 30° (final)"];
  const succ = [10, 8, 8, 70, 66, 44, 64, 22, 96, 97];
  s.addChart(pres.charts.BAR, [
    { name: "Candidate", labels: designs, values: succ.map((v, i) => (i === 9 ? 0 : v)) },
    { name: "Final interface", labels: designs, values: succ.map((v, i) => (i === 9 ? v : 0)) },
  ], { x: M, y: 1.45, w: 7.8, h: 5.5, barDir: "bar", barGrouping: "stacked", chartColors: [HEX.accent4, HEX.accent1],
    catAxisOrientation: "maxMin", valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFormatCode: "0\"%\"",
    showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0;;;", dataLabelColor: "FFFFFF", dataLabelFontSize: 11, dataLabelFontBold: true,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: "E6E9EE", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "Success of a greedy oracle planner per interface", titleFontSize: 13, titleColor: HEX.dk2,
    barGapWidthPct: 45, ...chartText, dataLabelColor: "FFFFFF", objectName: "interface study chart" });
  s.addText([{ text: "10% → 97%", options: { fontSize: 44, bold: true, color: C.accent1, breakLine: true } },
             { text: "oracle success, same planner and worker", options: { fontSize: 14, color: C.text2 } }],
    { x: 8.85, y: 1.6, w: 3.9, h: 1.6, margin: 0, valign: "top", isTextBox: true, objectName: "headline" });
  const lessons = [["Move and rotate together", "single-axis commands stay ≤ 70%"],
                   ["Cap at the remaining error", "uncapped commands overshoot: 22%"],
                   ["Bigger steps, fewer calls", "13 decisions per episode"]];
  lessons.forEach(([t, d], i) => {
    const y = 3.45 + i * 1.15;
    card(s, 8.85, y, 3.9, 0.98, "lesson " + i);
    s.addText(t, { x: 9.05, y: y + 0.1, w: 3.5, h: 0.4, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "lesson title " + i });
    s.addText(d, { x: 9.05, y: y + 0.5, w: 3.5, h: 0.38, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "lesson text " + i });
  });
  s.addNotes("Before training anything, we asked how well any planner could do with a given command set, using a greedy oracle planner on a scripted worker. The proposal's six single-axis commands gave only 10 percent: every push also rotates the block, and moving one axis at a time is too slow. Only compound commands that move and rotate at once, capped so they never overshoot the goal, worked: 96 percent, and 97 percent with larger steps, at about 13 decisions per episode. That is the interface we froze.");

  // 6. Commands ---------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("26 commands = direction × rotation", { placeholder: "title" });
  ownerTag(s, "Yiting");
  const grid = [["NW", "N", "NE"], ["W", "none", "E"], ["SW", "S", "SE"]];
  const gx = M + 0.2, gy = 1.75, cell = 1.15;
  grid.forEach((row, r) => row.forEach((k, c) => {
    card(s, gx + c * cell, gy + r * cell, cell - 0.12, cell - 0.12, "dir " + k, k === "none" ? C.background1 : C.background2);
    s.addImage({ data: ic.dirs[k], x: gx + c * cell + 0.27, y: gy + r * cell + 0.27, w: 0.5, h: 0.5, objectName: "dir icon " + k });
  }));
  s.addText("direction", { x: gx, y: gy + 3.45, w: 3.4, h: 0.4, fontSize: 14, color: C.text2, align: "center", margin: 0, isTextBox: true, objectName: "dir label" });
  s.addText("×", { x: 4.35, y: 2.75, w: 0.6, h: 0.9, fontSize: 40, bold: true, color: C.accent4, align: "center", margin: 0, isTextBox: true, objectName: "times" });
  const rots = [[ic.rotL, "counter-\nclockwise"], [ic.rotNone, "none"], [ic.rotR, "clockwise"]];
  rots.forEach(([img, t], i) => {
    const y = gy + i * cell;
    card(s, 5.05, y, 1.6, cell - 0.12, "rot " + i, i === 1 ? C.background1 : C.background2);
    s.addImage({ data: img, x: 5.15, y: y + 0.24, w: 0.55, h: 0.55, objectName: "rot icon " + i });
    s.addText(t, { x: 5.75, y, w: 0.85, h: cell - 0.12, fontSize: 11, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "rot text " + i });
  });
  s.addText("rotation", { x: 5.05, y: gy + 3.45, w: 1.6, h: 0.4, fontSize: 14, color: C.text2, align: "center", margin: 0, isTextBox: true, objectName: "rot label" });
  s.addText([{ text: "e.g. ", options: { color: C.text2 } }, { text: "down-right + clockwise", options: { bold: true, color: C.text1 } },
             { text: "   (9 × 3 − “none + none” = 26)", options: { color: C.text2 } }],
    { x: M + 0.2, y: 5.85, w: 6.4, h: 0.45, fontSize: 15, margin: 0, isTextBox: true, objectName: "example" });
  const facts = [["≤ 60 px and 30°", "per command"],
                 ["Never overshoots", "each part capped at the remaining error"],
                 ["Done within 5 px / 3°", "or re-plan after 30 steps"],
                 ["Two JSON fields", "{direction, rotation} for the LLM"]];
  facts.forEach(([t, d], i) => {
    const y = 1.75 + i * 1.18;
    card(s, 7.45, y, 5.3, 1.0, "fact " + i);
    s.addText(t, { x: 7.7, y: y + 0.12, w: 4.9, h: 0.42, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "fact title " + i });
    s.addText(d, { x: 7.7, y: y + 0.54, w: 4.9, h: 0.36, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "fact text " + i });
  });
  s.addNotes("The frozen interface: a command is a direction, one of eight or none, combined with a rotation, giving 26 commands. Each moves the block by up to 60 pixels and 30 degrees, capped at the remaining error so it never overshoots. A command is done within 5 pixels and 3 degrees, otherwise the planner is asked again after 30 steps. For the LLM, a command is just two JSON fields.");

  // 7. Hierarchy GIF ---------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("The hierarchy in action", { placeholder: "title" });
  card(s, M, 1.4, 5.55, 5.55, "gif frame", C.background1);
  s.addImage({ path: "assets/hierarchy.gif", x: M + 0.15, y: 1.55, w: 5.25, h: 5.25, objectName: "hierarchy animation",
    altText: "Animation: greedy planner issues commands, PPO worker pushes the T to each orange target pose" });
  const legend = [[C.accent2, "Orange outline", "the planner's target pose for the current command"],
                  [C.accent1, "Blue disc", "the pusher, moved by the PPO worker every step"],
                  [C.accent3, "Green T", "the goal"]];
  legend.forEach(([col, t, d], i) => {
    const y = 1.7 + i * 1.15;
    s.addShape(pres.shapes.OVAL, { x: 6.75, y: y + 0.08, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col, width: 0 }, objectName: "legend dot " + i });
    s.addText(t, { x: 7.25, y, w: 5.4, h: 0.45, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "legend title " + i });
    s.addText(d, { x: 7.25, y: y + 0.45, w: 5.4, h: 0.45, fontSize: 14, color: C.text2, margin: 0, isTextBox: true, objectName: "legend text " + i });
  });
  card(s, 6.75, 5.3, 6.0, 1.45, "episode stats");
  stat(s, 7.0, 5.3, 2.6, "13", "planner decisions", C.accent2, "decisions");
  stat(s, 9.8, 5.3, 2.8, "14.4 s", "to solve test episode 100,001", C.text1, "time");
  s.addNotes("Here is one test episode with the greedy planner and the PPO worker. The banner shows the current command; the orange outline is the target pose it implies. The worker pushes toward it, and when it is reached, or after 30 steps, the planner issues the next command. This episode takes 13 decisions and 14 seconds.");

  // 8. Methods: LLM planners (Li Hao) -----------------------------------------
  pres.addSection({ title: "Methods" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
  s.addText("LLM planners: a frozen model picks each command", { placeholder: "title" });
  ownerTag(s, "Li Hao");
  const llmFlow = [["State as JSON", "T pose, pusher, goal, pose error, coverage", C.text1],
                   ["Frozen LLM", "openai/gpt-6-luna, fixed instruction with the 26 commands", C.accent2],
                   ["{direction, rotation}", "validated against the vocabulary, retried once", C.text1],
                   ["Worker executes", "decision and outcome logged for analysis", C.accent1]];
  llmFlow.forEach(([t, d, col], i) => {
    const y = 1.55 + i * 1.28;
    card(s, M, y, 5.4, 1.05, "llm step " + i, i === 1 ? C.background1 : C.background2);
    s.addText(String(i + 1), { x: M + 0.2, y: y + 0.27, w: 0.5, h: 0.5, fontSize: 20, bold: true, color: col, margin: 0, isTextBox: true, objectName: "llm step num " + i });
    s.addText(t, { x: M + 0.75, y: y + 0.1, w: 4.5, h: 0.42, fontSize: 16, bold: true, color: col, margin: 0, isTextBox: true, objectName: "llm step title " + i });
    s.addText(d, { x: M + 0.75, y: y + 0.52, w: 4.5, h: 0.45, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "llm step text " + i });
    if (i < 3) s.addShape(pres.shapes.DOWN_ARROW, { x: M + 2.55, y: y + 1.06, w: 0.3, h: 0.2, fill: { color: C.accent4 }, line: { color: C.accent4, width: 0 }, objectName: "llm arrow " + i });
  });
  s.addText("Three prompting strategies", { x: 6.55, y: 1.55, w: 6.2, h: 0.45, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "strategies title" });
  const strat = [["Zero-shot", "Each decision on its own — no memory", "84%"],
                 ["Conversation history", "Last 3 state–command exchanges as chat history", "83%"],
                 ["ReAct", "Last 3 commands with intended vs actual change, then reasoning", "70%*"]];
  strat.forEach(([t, d, n], i) => {
    const y = 2.15 + i * 1.45;
    card(s, 6.55, y, 6.2, 1.25, "strategy " + i);
    s.addText(t, { x: 6.8, y: y + 0.12, w: 4.4, h: 0.42, fontSize: 16, bold: true, color: C.accent2, margin: 0, isTextBox: true, objectName: "strategy title " + i });
    s.addText(d, { x: 6.8, y: y + 0.55, w: 4.4, h: 0.6, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, objectName: "strategy text " + i });
    s.addText(n, { x: 11.2, y: y + 0.25, w: 1.35, h: 0.75, fontSize: 24, bold: true, color: C.text1, align: "right", margin: 0, isTextBox: true, objectName: "strategy number " + i });
  });
  s.addText("Success with the scripted worker on test100; *30 dev episodes.",
    { x: 6.55, y: 6.5, w: 6.2, h: 0.35, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "strategy note" });
  s.addNotes("Li Hao built the LLM planners. At every decision the planner sends the current state as JSON to a frozen model, gpt-6-luna, with a fixed instruction listing the 26 commands and the coordinate conventions. The model answers with two fields, direction and rotation, which are validated, and every decision is logged. Three strategies: zero-shot with no memory, conversation history with the last three exchanges, and ReAct-style feedback with intended versus actual movement plus reasoning. Memory did not help: 84, 83, and 70 percent.");

  // 9. Methods: PPO hierarchies (Marcus) --------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
  s.addText("PPO hierarchies: commands or continuous subgoals", { placeholder: "title" });
  ownerTag(s, "Marcus");
  const recipe = [["1", "Train the worker", "48M steps on random commands, shaped reward"],
                  ["2", "Freeze it", "same worker for every planner update"],
                  ["3", "Train the planner", "33.6M steps on the task reward, 5 seeds"]];
  recipe.forEach(([n, t, d], i) => {
    const x = M + i * 4.1;
    card(s, x, 1.5, 3.85, 1.25, "recipe " + n);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.8, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: "recipe circle " + n });
    s.addText(n, { x: x + 0.2, y: 1.8, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "recipe num " + n });
    s.addText(t, { x: x + 0.95, y: 1.6, w: 2.8, h: 0.45, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "recipe title " + n });
    s.addText(d, { x: x + 0.95, y: 2.05, w: 2.8, h: 0.6, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "recipe text " + n });
  });
  const variants = [["Two planners", "Macro-command: one of the 26 commands\nContinuous subgoal: a target pose within ±40 px, ±30°"],
                    ["Two worker frames", "T frame: inputs and actions relative to the block\nWorld frame: arena coordinates"]];
  variants.forEach(([t, d], i) => {
    const y = 3.1 + i * 1.75;
    card(s, M, y, 5.2, 1.55, "variant " + i);
    s.addText(t, { x: M + 0.25, y: y + 0.12, w: 4.8, h: 0.42, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "variant title " + i });
    s.addText(d, { x: M + 0.25, y: y + 0.55, w: 4.8, h: 0.9, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, objectName: "variant text " + i });
  });
  s.addChart(pres.charts.BAR, [
    { name: "T frame", labels: ["Macro-command planner", "Continuous-subgoal planner"], values: [82.7, 95.0] },
    { name: "World frame", labels: ["Macro-command planner", "Continuous-subgoal planner"], values: [35.4, 81.9] },
  ], { x: 6.1, y: 3.0, w: 6.65, h: 3.85, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent1, HEX.accent4],
    valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFormatCode: "0\"%\"", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelFontBold: true, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
    valGridLine: { color: "E6E9EE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 12,
    barGapWidthPct: 70, showTitle: true, title: "Test success, mean of 5 runs", titleFontSize: 13, titleColor: HEX.dk2,
    ...chartText, objectName: "ppo hierarchy chart" });
  s.addNotes("Marcus trained the PPO hierarchies. The recipe: train the worker first for 48 million steps on random commands, freeze it, then train the planner for 33.6 million steps on the task reward, five seeds each. He compared two planners, one choosing among our 26 commands and one outputting a continuous target pose, and two worker frames. Seeing the block in its own frame is the decisive choice: it wins on every run, by 47 points for the command hierarchy.");

  // 10. Methods: flat RL baselines (Rui Feng) ---------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
  s.addText("Flat RL baselines: one network, no hierarchy", { placeholder: "title" });
  ownerTag(s, "Rui Feng");
  const flat = [["Input", "5 state features scaled to [−1, 1]"], ["Network", "SB3 default MLP, 256 × 256"],
                ["Action", "absolute pusher target in the arena"], ["Reward", "task reward: progress + finishing bonus, γ = 0.999"]];
  flat.forEach(([t, d], i) => {
    const y = 1.5 + i * 1.12;
    card(s, M, y, 4.9, 0.95, "flat setup " + i);
    s.addText(t, { x: M + 0.25, y: y + 0.1, w: 1.3, h: 0.75, fontSize: 15, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true, objectName: "flat setup title " + i });
    s.addText(d, { x: M + 1.6, y: y + 0.1, w: 3.15, h: 0.75, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "flat setup text " + i });
  });
  s.addText([{ text: "PPO with defaults: 0%", options: { bold: true, color: C.text1, breakLine: true } },
             { text: "SAC with gym-pusht's coverage reward: 1%", options: { color: C.text2 } }],
    { x: M, y: 6.05, w: 4.9, h: 0.75, fontSize: 14, margin: 0, isTextBox: true, objectName: "flat failures" });
  s.addChart(pres.charts.LINE, [
    { name: "SAC, task reward", labels: ["1.5M", "2.0M", "2.5M", "3.0M", "3.5M", "4.0M", "4.5M", "5.0M"], values: [2, 18, 60, 73, 85, 90, 94, 94] },
  ], { x: 5.85, y: 1.45, w: 6.9, h: 4.65, chartColors: [HEX.accent1], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8,
    valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFormatCode: "0\"%\"", showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0",
    dataLabelFontSize: 11, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: "E6E9EE", size: 0.5 },
    catGridLine: { style: "none" }, showLegend: false, showTitle: true, title: "SAC learning curve: dev success, mean of 5 runs",
    titleFontSize: 13, titleColor: HEX.dk2, ...chartText, objectName: "sac curve" });
  s.addText([{ text: "95.1% ± 4.0 ", options: { bold: true, color: C.accent1 } }, { text: "on the test split after 5M steps", options: { color: C.text1 } }],
    { x: 5.85, y: 6.2, w: 6.9, h: 0.5, fontSize: 18, margin: 0, isTextBox: true, objectName: "sac result" });
  s.addNotes("Rui Feng built the flat baselines: one network maps the five normalised state features straight to a pusher target, with no hierarchy. The reward made the difference: with the environment's coverage reward SAC almost never finishes; with a task reward that pays for progress and finishing it climbs from 2 percent at 1.5 million steps to 94 percent on dev at 5 million, and 95 percent on test. Default PPO never learned within 10 million steps.");

  // 11. Methods: joint training (Russell) -------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
  s.addText("Joint training: TD3 parent and child, HIRO and HAC", { placeholder: "title" });
  ownerTag(s, "Russell");
  card(s, M, 1.5, 2.8, 1.5, "parent box", C.background1);
  s.addText([{ text: "Parent (TD3)", options: { bold: true, color: C.accent5, breakLine: true } }, { text: "a target pose every 20 steps", options: { color: C.text2 } }],
    { x: M + 0.2, y: 1.6, w: 2.45, h: 1.3, fontSize: 15, margin: 0, valign: "middle", isTextBox: true, objectName: "parent text" });
  s.addShape(pres.shapes.DOWN_ARROW, { x: M + 1.2, y: 3.08, w: 0.4, h: 0.4, fill: { color: C.accent4 }, line: { color: C.accent4, width: 0 }, objectName: "parent child arrow" });
  card(s, M, 3.55, 2.8, 1.5, "child box", C.background1);
  s.addText([{ text: "Child (TD3)", options: { bold: true, color: C.accent1, breakLine: true } }, { text: "cloned from the scripted worker, then fine-tuned", options: { color: C.text2 } }],
    { x: M + 0.2, y: 3.65, w: 2.45, h: 1.3, fontSize: 15, margin: 0, valign: "middle", isTextBox: true, objectName: "child text" });
  card(s, 3.75, 1.5, 4.3, 3.55, "problem card");
  s.addText("The problem", { x: 4.0, y: 1.65, w: 3.9, h: 0.45, fontSize: 17, bold: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "problem title" });
  s.addText("When both learn together, the parent's stored experience goes stale: a subgoal it issued earlier no longer leads to what today's child would do with it.",
    { x: 4.0, y: 2.15, w: 3.85, h: 2.7, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "problem text" });
  const fixes = [["HIRO", "Relabel each stored subgoal with one that would explain what the child actually did"],
                 ["HAC", "Replace it with the pose the child actually reached (hindsight)"],
                 ["Frozen child", "Avoid the problem: train only the parent"]];
  fixes.forEach(([t, d], i) => {
    const y = 1.5 + i * 1.22;
    card(s, 8.35, y, 4.4, 1.07, "fix " + i);
    s.addText(t, { x: 8.55, y: y + 0.08, w: 4.0, h: 0.4, fontSize: 15, bold: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "fix title " + i });
    s.addText(d, { x: 8.55, y: y + 0.48, w: 4.0, h: 0.55, fontSize: 12, color: C.text1, margin: 0, isTextBox: true, objectName: "fix text " + i });
  });
  card(s, M, 5.35, 12.15, 1.35, "precision card", C.background1);
  s.addText([{ text: "Child precision mattered most. ", options: { bold: true, color: C.text1 } },
             { text: "Rewarding the child only within 5 px missed the ≈2 px needed for success; a tighter reward tier raised success with a hand-coded parent from 23% to 55%.", options: { color: C.text2 } }],
    { x: M + 0.25, y: 5.45, w: 11.7, h: 1.15, fontSize: 15, margin: 0, valign: "middle", isTextBox: true, objectName: "precision text" });
  s.addNotes("Russell studied training both levels at once with TD3: a parent that sets a target pose every 20 steps and a child, cloned from the scripted worker and fine-tuned. The classic problem is stale experience: once the child changes, the parent's old subgoals no longer mean what they did. HIRO relabels each subgoal with one that explains what the child did; HAC replaces it with what the child actually reached; or you freeze the child. He also found the child's reward was too loose: success needs about 2 pixels, and adding a tighter reward tier doubled success.");

  // 9. Results at a glance ---------------------------------------------------
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Results at a glance: 500 test episodes", { placeholder: "title" });
  s.addImage({ path: "assets/fig_results.png", x: M, y: 1.4, w: 8.9, h: 8.9 * 920 / 1828 * 1.0, objectName: "results chart",
    altText: "Dot plot of test success for every method" });
  const glance = [["99.6%", "scripted controller — still the best", C.accent3],
                  ["95%", "best learned: PPO continuous hierarchy and flat SAC", C.accent1],
                  ["81.4%", "zero-shot LLM planner, no training", C.accent2]];
  glance.forEach(([n, t, col], i) => {
    const y = 1.55 + i * 1.75;
    card(s, 9.75, y, 3.0, 1.55, "glance " + i);
    s.addText(n, { x: 9.95, y: y + 0.1, w: 2.6, h: 0.7, fontSize: 32, bold: true, color: col, margin: 0, isTextBox: true, objectName: "glance number " + i });
    s.addText(t, { x: 9.95, y: y + 0.8, w: 2.65, h: 0.65, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, objectName: "glance text " + i });
  });
  s.addText("Large markers: mean over training runs; small markers: individual runs.",
    { x: M, y: 6.0, w: 8.9, h: 0.35, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "chart note" });
  s.addNotes("Every method on the same 500 test episodes. Nothing beats the scripted controller at 99.6 percent. The best learned systems, a continuous-subgoal PPO hierarchy and flat SAC, reach about 95. The zero-shot LLM planner reaches 81 percent without any training, level with a PPO command hierarchy trained for 81 million steps. Note the spread of the small dots: learned methods vary a lot between training runs.");

  // 11. Worker is the bottleneck -------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Swapping parts: the worker sets the ceiling", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Greedy planner", labels: ["Scripted worker", "PPO worker (run 0)", "CEM worker*"], values: [91, 93, 98] },
    { name: "LLM zero-shot", labels: ["Scripted worker", "PPO worker (run 0)", "CEM worker*"], values: [84, 91, 0] },
    { name: "PPO planner", labels: ["Scripted worker", "PPO worker (run 0)", "CEM worker*"], values: [0, 84, 0] },
  ], { x: M, y: 1.45, w: 7.9, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent2, HEX.accent1],
    valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFormatCode: "0\"%\"", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0;;;", dataLabelFontSize: 12, dataLabelFontBold: true, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
    valGridLine: { color: "E6E9EE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 13,
    barGapWidthPct: 60, showTitle: true, title: "Success on the same 100 test episodes", titleFontSize: 13, titleColor: HEX.dk2,
    ...chartText, objectName: "planner worker chart" });
  s.addText("Missing bars: combinations not run. *privileged reference.",
    { x: M, y: 6.5, w: 7.9, h: 0.35, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "chart note" });
  const pts = [["91% → 98%", "same greedy planner, better worker"],
               ["74 – 94%", "greedy planner across the five PPO worker runs"],
               ["96%", "PPO planner's share of the greedy planner's success, with 30% fewer decisions"]];
  pts.forEach(([n, t], i) => {
    const y = 1.55 + i * 1.65;
    card(s, 8.85, y, 3.9, 1.45, "point " + i);
    s.addText(n, { x: 9.05, y: y + 0.1, w: 3.5, h: 0.6, fontSize: 26, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "point number " + i });
    s.addText(t, { x: 9.05, y: y + 0.72, w: 3.55, h: 0.65, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "point text " + i });
  });
  s.addNotes("Because everything shares one interface, we can swap planners and workers. With the same greedy planner, success goes from 91 to 98 percent just by changing the worker, and it ranges from 74 to 94 across the five PPO worker runs. Every planner, by contrast, sits close to its worker's ceiling: the trained PPO planner gets 96 percent of what the greedy oracle gets on its own workers, with fewer decisions. The worker is the bottleneck.");

  const th = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
  // 12. LLM vs PPO -----------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Same worker: LLM vs learned planner", { placeholder: "title" });
  const hh = [["91%", "LLM zero-shot", C.accent2], ["93%", "Greedy oracle", C.accent3], ["84%", "PPO planner", C.accent1]];
  hh.forEach(([n, t, col], i) => {
    const x = M + i * 2.75;
    card(s, x, 1.5, 2.55, 2.0, "head " + i);
    s.addText(n, { x: x + 0.2, y: 1.6, w: 2.15, h: 1.0, fontSize: 48, bold: true, color: col, margin: 0, align: "center", isTextBox: true, objectName: "head number " + i });
    s.addText(t, { x: x + 0.2, y: 2.65, w: 2.15, h: 0.5, fontSize: 15, bold: true, color: C.text1, margin: 0, align: "center", isTextBox: true, objectName: "head label " + i });
  });
  s.addText("PPO worker run 0, same 100 test episodes. Paired by episode, differences are not significant (LLM vs PPO p = 0.23; vs greedy p = 0.80).",
    { x: M, y: 3.65, w: 8.05, h: 0.75, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "significance" });
  const cmpRows = [
    [th(""), th("LLM planner"), th("PPO planner")],
    ["Training", "none", "81.6M env steps"],
    ["Time per decision", "3.4 s", "< 1 ms"],
    ["Decisions per success", "21", "13"],
    ["Cost of 100 episodes", "2,384 API calls", "free after training"],
  ];
  s.addTable(cmpRows, { x: M, y: 4.55, w: 8.05, colW: [2.85, 2.6, 2.6], fontSize: 14, color: C.text1, fontFace: "Arial",
    border: { type: "solid", color: BORDER, pt: 0.75 }, fill: { color: C.background1 }, rowH: 0.4, valign: "middle", objectName: "cost table" });
  card(s, 9.05, 1.5, 3.7, 5.15, "llm insight");
  s.addImage({ data: ic.brain, x: 9.3, y: 1.75, w: 0.55, h: 0.55, objectName: "insight icon" });
  s.addText("What the LLM logs show", { x: 9.3, y: 2.4, w: 3.3, h: 0.45, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "insight title" });
  s.addText([
    { text: "Memory did not help: history 83%, zero-shot 84%, ReAct 70%", options: { bullet: true, breakLine: true } },
    { text: "~75% of commands were already done when issued — the greedy oracle does the same", options: { bullet: true, breakLine: true } },
    { text: "Wasted calls near the goal come from the interface, not the LLM", options: { bullet: true } },
  ], { x: 9.3, y: 2.95, w: 3.25, h: 3.5, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 10, isTextBox: true, objectName: "insight list" });
  s.addNotes("The fair comparison puts both planners on the same worker and the same 100 episodes. The LLM gets 91 percent, the greedy oracle 93, the PPO planner 84. None of these differences is significant, but the LLM is clearly not worse. The trade-off is cost: no training for the LLM, but 3.4 seconds and an API call per decision. From the logs: adding memory did not help, and about three quarters of the LLM's commands were already done when issued. The greedy oracle does exactly the same, so this is a property of our interface near the goal, not of the LLM.");

  // 13. What learning needs ---------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("What learning needs: reward, frame and budget", { placeholder: "title" });
  const needs = [["Reward", "1% → 74%", "SAC at 3M steps: coverage reward vs a task reward that pays for finishing"],
                 ["Frame", "+47 pts", "worker sees the T in its own frame instead of the world frame"],
                 ["Budget", "16× fewer", "flat SAC matches the best hierarchy with 5M instead of 81.6M steps"]];
  needs.forEach(([t, n, d], i) => {
    const y = 1.5 + i * 1.75;
    card(s, M, y, 4.6, 1.55, "need " + i);
    s.addText(t, { x: M + 0.25, y: y + 0.12, w: 1.6, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "need title " + i });
    s.addText(n, { x: M + 1.85, y: y + 0.05, w: 2.6, h: 0.55, fontSize: 26, bold: true, color: C.accent1, margin: 0, align: "right", isTextBox: true, objectName: "need number " + i });
    s.addText(d, { x: M + 0.25, y: y + 0.68, w: 4.15, h: 0.8, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, objectName: "need text " + i });
  });
  s.addImage({ path: "assets/fig_budget.png", x: 5.5, y: 1.55, w: 7.25, h: 7.25 * 614 / 1313, objectName: "budget chart",
    altText: "Test success against training budget for each learned method" });
  s.addText("Off-policy learners (SAC, TD3) reach high success with far less experience than on-policy PPO.",
    { x: 5.5, y: 5.2, w: 7.25, h: 0.7, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "budget note" });
  s.addNotes("For the learned methods, three things mattered more than the choice of algorithm. Reward: with the environment's coverage reward SAC almost never finishes; a task reward that pays for finishing raises it from 1 to 74 percent at the same budget, and to 95 at 5 million steps. Frame: workers that see the block in its own frame beat world-frame workers by up to 47 points. Budget: off-policy SAC and TD3 need one to two orders of magnitude less experience than PPO.");

  // 14. Joint training --------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Training both levels at once needs a fix", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Test success", labels: ["Frozen child", "Joint, no fix", "Joint + HIRO", "Joint + HAC"], values: [69.4, 25.4, 65.2, 71.4] },
  ], { x: M, y: 1.45, w: 7.4, h: 5.0, barDir: "col", chartColors: [HEX.accent5], valAxisMaxVal: 100, valAxisMinVal: 0,
    valAxisLabelFormatCode: "0\"%\"", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 14,
    dataLabelFontBold: true, catAxisLabelFontSize: 14, valAxisLabelFontSize: 11, valGridLine: { color: "E6E9EE", size: 0.5 },
    catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 70, showTitle: true,
    title: "TD3 hierarchies, 500 test episodes, 0.4M steps each", titleFontSize: 13, titleColor: HEX.dk2, ...chartText, objectName: "joint chart" });
  const jt = [["Stale experience", "the parent's old subgoals stop matching a changing child: 25%"],
              ["Relabelling fixes it", "HIRO and HAC each recover ~40 points (p < 0.001)"],
              ["Order not settled", "HIRO vs HAC flipped from an earlier evaluation; one run each"]];
  jt.forEach(([t, d], i) => {
    const y = 1.55 + i * 1.6;
    card(s, 8.4, y, 4.35, 1.4, "joint point " + i);
    s.addText(t, { x: 8.6, y: y + 0.12, w: 3.95, h: 0.45, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "joint title " + i });
    s.addText(d, { x: 8.6, y: y + 0.6, w: 3.95, h: 0.7, fontSize: 13, color: C.text2, margin: 0, isTextBox: true, objectName: "joint text " + i });
  });
  s.addNotes("Finally, training both levels together. With a frozen child, the parent reaches 69 percent. Training both jointly without a fix collapses to 25: the parent's stored subgoals no longer describe what the changing child will do. HIRO and HAC relabelling each recover about 40 points. Which of the two is better we cannot say from one training run each; the order flipped from an earlier evaluation.");

  // 15. Takeaways ---------------------------------------------------------------
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Takeaways", { placeholder: "title" });
  const tk = [["1", "Design the interface before the learner", "Oracle success went from 10% to 97% by changing the commands alone."],
              ["2", "The worker, not the planner, limits success", "Every planner lands near its worker's ceiling; fine positioning is the hard part."],
              ["3", "A frozen LLM plans as well as an oracle", "Zero training, but 3.4 s and an API call per decision."]];
  tk.forEach(([n, t, d], i) => {
    const y = 1.55 + i * 1.45;
    s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.1, w: 0.8, h: 0.8, fill: { color: C.text1 }, line: { color: C.text1, width: 0 }, objectName: "takeaway circle " + n });
    s.addText(n, { x: M, y: y + 0.1, w: 0.8, h: 0.8, fontSize: 24, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "takeaway number " + n });
    s.addText(t, { x: M + 1.1, y, w: 7.0, h: 0.5, fontSize: 20, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "takeaway title " + n });
    s.addText(d, { x: M + 1.1, y: y + 0.52, w: 7.0, h: 0.5, fontSize: 15, color: C.text2, margin: 0, isTextBox: true, objectName: "takeaway text " + n });
  });
  card(s, 9.05, 1.55, 3.7, 4.1, "thanks card");
  s.addImage({ data: ic.sitemap, x: 9.35, y: 1.85, w: 0.6, h: 0.6, objectName: "thanks icon" });
  s.addText("Thank you", { x: 9.35, y: 2.65, w: 3.2, h: 0.6, fontSize: 28, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "thanks" });
  s.addText("Questions?", { x: 9.35, y: 3.25, w: 3.2, h: 0.5, fontSize: 20, color: C.accent2, margin: 0, isTextBox: true, objectName: "questions" });
  s.addText("Jin Yiting · Marcus Chan · Russell Ng · Cheong Rui Feng · Kwan Li Hao",
    { x: 9.35, y: 4.05, w: 3.2, h: 1.4, fontSize: 13, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "team" });
  s.addNotes("Three takeaways. First, design the interface before the learner: changing only the commands took an oracle from 10 to 97 percent. Second, the worker, not the planner, limits success: every planner sits near its worker's ceiling. Third, a frozen LLM plans about as well as an oracle once it has a competent worker, at zero training cost but with real per-decision latency and API cost. Thank you, we are happy to take questions.");

  await pres.writeFile({ fileName: "cs5446_group5_slides.pptx" });
  await applyTheme("cs5446_group5_slides.pptx", THEME);
  console.log("written");
})();
