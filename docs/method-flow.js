"use strict";

// Diagram geometry, waveforms, feature cells and probability bars are schematic.
// Equations and the G=4 setting follow the supplied paper. No model runs here.
(() => {
  const root = document.querySelector("#method-flow");
  if (!root) return;

  const labels = [
    ["Listen", "Audio representation"], ["Generate", "Four candidates"],
    ["Bridge", "Student → teacher"], ["Evaluate", "Token likelihood"],
    ["Reward", "Three components"], ["Learn", "GRPO update"],
  ];
  root.innerHTML = `
    <div class="flow-toolbar">
      <span class="flow-caption">Follow one training iteration</span>
      <label class="flow-model"><span class="sr-only">Student architecture</span><select id="flow-model"><option value="fun">Fun-Audio-Chat-8B</option><option value="step">StepAudio2-mini</option></select></label>
      <button id="flow-play" type="button" aria-pressed="false">Play sequence</button>
    </div>
    <div class="flow-tabs" role="tablist" aria-label="Explore the WaveRL training process">
      ${labels.map(([name, detail], i) => `<button type="button" id="flow-tab-${i}" role="tab" aria-controls="flow-panel" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" data-flow-step="${i}"><span>${name}</span><small>${detail}</small><i></i></button>`).join("")}
    </div>
    <div class="flow-overview-label"><span>The waveform connects two different speech vocabularies.</span><div class="flow-legend"><span><i class="student-key"></i>Student</span><span><i class="teacher-key"></i>Frozen teacher</span><span><i class="reward-key"></i>Reward</span></div></div>
    <div class="flow-diagram" id="flow-diagram"></div>
    <div class="flow-mobile" aria-label="WaveRL process overview">
      ${["Input speech → frozen audio encoder", "Student → text + native speech tokens", "Audio decoder → waveform → teacher tokenizer", "Frozen teacher → conditional token log scores", "Acoustic + semantic − quality penalties", "Group-relative advantages → student update"].map((text, i) => `<div data-flow-stages="${i}"><span class="mobile-node-label">${labels[i][0]}</span><span>${text}</span></div>`).join("")}
    </div>
    <div class="flow-inspector" id="flow-panel" role="tabpanel" aria-labelledby="flow-tab-0" tabindex="0">
      <div class="flow-inspector-copy"><span class="flow-detail-kicker">Inside this step</span><h3 id="flow-title"></h3><p id="flow-description"></p><div id="flow-equation" class="flow-equation"></div><button id="flow-mask" type="button" aria-pressed="true" hidden><i aria-hidden="true"></i>Silence mask <strong>on</strong></button></div>
      <div class="flow-detail" id="flow-detail"></div>
    </div>
    <div class="flow-footnote"><span>Interactive method illustration · waveforms, tokens and probability bars are schematic.</span><span>G = 4 · λ<sub>T</sub> = 1 · λ<sub>S</sub> = 0.5</span></div>`;

  const text = (value, x, y, kind = "node-title", anchor = "middle") => `<text class="${kind}" x="${x}" y="${y}" text-anchor="${anchor}">${value}</text>`;
  const box = (x, y, w, h, theme, stages, body) => `<g class="flow-node ${theme}" data-flow-stages="${stages}" transform="translate(${x} ${y})"><rect class="node-box" width="${w}" height="${h}" rx="9"/>${body}</g>`;
  const line = (d, stages, extra = "") => `<path class="flow-path ${extra}" d="${d}" data-flow-stages="${stages}" marker-end="url(#flow-arrow)"/>`;
  const arrow = (x, y, length = 27) => `<path class="detail-arrow" d="M${x} ${y}h${length}m-5-4 5 4-5 4"/>`;
  const wave = (x, y, width, height, count = 34, variant = 0) => `<g class="waveform-strip">${Array.from({length: count}, (_, i) => {
    const silent = i >= count * .43 && i <= count * .59;
    const h = silent ? 2 : 4 + Math.abs(Math.sin(i * 1.71 + variant) * Math.cos(i * .39)) * height;
    return `<rect class="wave-bar" x="${x + i * width / count}" y="${y - h / 2}" width="${width / count * .55}" height="${h}" rx="1.1" style="--bar:${i}"/>`;
  }).join("")}</g>`;
  const cells = (x, y, n, kind, size = 24, prefix = "u") => Array.from({length:n}, (_, i) => `<g class="token-cell" style="--cell:${i}"><rect class="${kind}" x="${x + i * (size + 5)}" y="${y}" width="${size}" height="22" rx="4"/>${text(`${prefix}${["₁", "₂", "₃", "₄", "₅", "₆"][i] || "…"}`, x + i * (size + 5) + size / 2, y + 15, "chip-label")}</g>`).join("");
  const featureGrid = (x, y, columns, rows, step = 8) => Array.from({length: columns * rows}, (_, i) => `<rect x="${x + i % columns * step}" y="${y + Math.floor(i / columns) * step}" width="${step - 2}" height="${step - 2}" rx="1" fill="#243b45" opacity="${.12 + Math.abs(Math.sin(i * 1.37)) * .66}"/>`).join("");
  const detailSVG = (body, description) => `<svg viewBox="0 0 540 218" role="img" aria-label="${description}">${body}</svg>`;
  const chip = (x, y, width, label, kind) => `<rect class="${kind}" x="${x}" y="${y}" width="${width}" height="30" rx="5"/>${text(label, x + width / 2, y + 20, "detail-label")}`;

  let architecture = "fun";
  let stage = 0;
  let masked = true;
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  let requestedPlay = !motionPreference.matches && !window.matchMedia("(max-width: 720px)").matches;
  let visible = false, elapsed = 0, lastFrame = 0, frame = null;
  const duration = 7500;
  const play = root.querySelector("#flow-play");
  const mask = root.querySelector("#flow-mask");
  const tabs = [...root.querySelectorAll("[data-flow-step]")];

  function renderOverview() {
    root.querySelector("#flow-diagram").innerHTML = `
      <svg viewBox="0 0 1140 600" role="img" aria-labelledby="flow-svg-title flow-svg-description">
        <title id="flow-svg-title">WaveRL: speech input, waveform bridging, teacher feedback and student learning</title>
        <desc id="flow-svg-description">A frozen input audio encoder feeds the trainable student. Four native text-and-speech candidates are decoded to waveforms and re-encoded in the frozen TTS teacher's vocabulary. The teacher provides token log likelihoods; silence masking, a semantic judge and five quality constraints produce group rewards. GRPO updates the student only. Diagram values and signals are schematic.</desc>
        <defs><marker id="flow-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M1 1 7 4 1 7" fill="none" stroke="#243b45" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>
        ${line("M159 91H193", "0")}${line("M352 91H390", "0 1")}${line("M635 91H680", "1")}${line("M864 91H913", "4")}
        ${line("M510 144V174H111V238", "1")}${line("M774 139V214H810V259", "3")}${line("M682 311H723", "2 3")}${line("M893 311H933", "3")}
        ${line("M1015 359V407H170V444", "4")}${line("M1014 139V185H1100V425H405V444", "4")}
        ${line("M435 381V430H638V444", "4")}${line("M170 522V540H760V483H779", "4 5")}<path class="flow-path" data-flow-stages="4" d="M410 522V540M645 522V540"/>${line("M900 483H929", "5")}
        ${line("M1089 483H1121V18H510V44", "5", "feedback-path")}
        ${text("POLICY UPDATE · STUDENT ONLY", 783, 12, "edge-label")}
        ${box(20, 44, 139, 100, "input", "0", text("Input speech", 69.5, 26) + wave(18, 62, 105, 33, 23) + text("x", 69.5, 91, "node-sub"))}
        ${box(193, 44, 159, 100, "input", "0", text("Audio encoder", 79.5, 26) + featureGrid(48, 40, 8, 4, 8) + text("frozen input modules", 79.5, 91, "node-sub"))}
        ${box(390, 44, 245, 100, "student", "0 1 5", text(architecture === "fun" ? "Fun-Audio-Chat-8B" : "StepAudio2-mini", 122.5, 29) + text(architecture === "fun" ? "Shared LLM + speech-token decoder" : "Shared text / speech generation", 122.5, 56, "node-sub") + text("πθ · trainable", 122.5, 83, "node-math"))}
        ${box(680, 44, 184, 95, "text", "1 3 4", text("Response text", 92, 28) + text("tᵢ", 92, 53, "node-math") + text("+ expressive condition c", 92, 78, "node-sub"))}
        ${box(913, 44, 195, 95, "teacher", "4", text("Semantic judge", 97.5, 28) + text("Jψ(xᵗᵉˣᵗ, tᵢ)", 97.5, 56, "node-math") + text("frozen · score 1–5", 97.5, 79, "node-sub"))}
        <g class="candidate-group" data-flow-stages="1 2"><rect x="20" y="211" width="662" height="189" rx="10"/><text x="36" y="199" class="edge-label">G = 4 RESPONSES TO THE SAME REQUEST</text>${text("Native speech tokens", 111, 237)}${text("Audio waveform", 350, 237)}${text("Teacher speech tokens", 575, 237)}${text("Dₛ · frozen", 226, 256, "edge-label")}${text("Eₜ · frozen", 461, 256, "edge-label")}
        ${Array.from({length:4}, (_, i) => `<g class="candidate-row" style="--candidate:${i}">${text(`${i + 1}`, 37, 278 + i * 30, "edge-label")}${cells(53, 262 + i * 30, 4, "student-chip", 24)}${line(`M172 ${273 + i * 30}H270`, "2")}${wave(276, 273 + i * 30, 148, 18, 38, i * .9)}${line(`M430 ${273 + i * 30}H498`, "2")}${cells(507, 262 + i * 30, 5, "teacher-chip", 24, "z")}</g>`).join("")}</g>
        ${box(723, 259, 170, 100, "teacher", "3", text("TTS teacher", 85, 29) + text("pφ(zᵢ,ₖ | tᵢ, c, zᵢ,&lt;ₖ)", 85, 55, "node-sub") + text("frozen · teacher forcing", 85, 80, "node-sub"))}
        ${box(933, 259, 175, 100, "teacher", "3 4", text("Token log scores", 87.5, 29) + cells(28, 42, 3, "teacher-chip", 35, "ℓ") + text("full speech context", 87.5, 85, "node-sub"))}
        ${box(60, 444, 220, 78, "reward", "4", text("Acoustic reward", 110, 27) + text("Masked teacher likelihood", 110, 51, "node-sub") + '<text id="flow-mask-label" x="110" y="68" text-anchor="middle" class="node-sub">m = [1, 0, 1]</text>')}
        ${box(304, 444, 211, 78, "text", "4", text("Semantic reward", 105.5, 27) + text("λS · (sᵢ − 3) / 2", 105.5, 55, "node-math"))}
        ${box(539, 444, 211, 78, "quality", "4", text("Quality penalties", 105.5, 27) + text("WER · MOS · edge silence", 105.5, 48, "node-sub") + text("EOS · clipping", 105.5, 66, "node-sub"))}
        ${box(779, 444, 121, 78, "reward", "4 5", text("Combine", 60.5, 27) + text("Rᵢ", 60.5, 55, "node-math"))}
        ${box(929, 444, 160, 78, "reward", "5", text("GRPO", 80, 27) + text("Group advantage", 80, 49, "node-sub") + text("Clip + reference KL", 80, 67, "node-sub"))}
        ${text("Rᵢ = Rᵢᵀᵀˢ + Rᵢˢᵉᵐ − Pᵢᵠᵘᵃˡⁱᵗʸ", 575, 581, "formula-label")}
      </svg>`;
  }

  const steps = [
    { title: "A spoken request becomes model context.", description: "The student's native audio input modules encode the request into audio features. These modules stay frozen during WaveRL; the trainable generation model receives the encoded speech.", equation: "x → native audio features → π<sub>θ</sub>" },
    { title: "One request. Four native responses.", description: "The current student samples G = 4 text-and-speech candidates. Each uses its own native output architecture; no teacher speech tokens are inserted into the student's generation stream.", equation: "yᵢ ∼ π<sub>θold</sub>( · | x ), &nbsp; i = 1, …, 4" },
    { title: "The waveform carries expression across.", description: "A frozen audio decoder converts student speech tokens into a waveform. The frozen teacher tokenizer encodes that same waveform in its own vocabulary, preserving an audio interface across incompatible token spaces.", equation: "wᵢ = D<sub>S</sub>(uᵢ) &nbsp; · &nbsp; zᵢ = E<sub>T</sub>(wᵢ)" },
    { title: "Score the speech the student actually made.", description: "Given reply text, expressive condition and previous teacher tokens, the frozen TTS teacher computes the log probability of each observed token. It evaluates the candidate speech through teacher forcing.", equation: "ℓᵢ,ₖ = log p<sub>φ</sub>(zᵢ,ₖ | tᵢ, c, zᵢ,&lt;ₖ)" },
    { title: "Expression, meaning and speech quality.", description: "The RMS-based mask excludes silent units from the likelihood average while retaining the complete teacher context. Semantic reward and five nonnegative quality penalties complete the candidate reward.", equation: "Rᵢ = Rᵢ<sup>TTS</sup> + Rᵢ<sup>sem</sup> − Pᵢ<sup>quality</sup>" },
    { title: "Compare the group. Update the student.", description: "Rewards are normalized within each candidate group. The resulting advantages enter a clipped GRPO objective with reference KL regularization. Only the student generation policy is updated; reward models stay frozen.", equation: "Âᵢ = (Rᵢ − μ<sub>R</sub>) / (σ<sub>R</sub> + δ)" },
  ];

  function renderDetail() {
    let body = "", description = "";
    if (stage === 0) {
      body = text("INPUT AUDIO", 82, 24, "detail-kicker") + text("NATIVE AUDIO FEATURES", 287, 24, "detail-kicker") + text("CONTEXT", 476, 24, "detail-kicker") + wave(12, 104, 142, 72, 37) + arrow(173, 102) + featureGrid(229, 61, 12, 8, 10) + arrow(370, 102) + chip(418, 78, 116, "Student LALM", "student-chip") + text("Frozen audio encoder", 287, 178, "detail-label") + '<rect class="scan-line" x="226" y="58" width="2" height="82" rx="1"/>';
      description = "A schematic waveform is encoded into native audio features and fed to the student.";
    } else if (stage === 1 && architecture === "fun") {
      body = chip(18, 89, 147, "Shared LLM", "student-chip") + '<path class="detail-arrow" d="M166 104h28V53h29m-29 51v51h29"/>' + chip(224, 38, 180, "Text projection", "text-chip") + chip(224, 140, 180, "Speech-token decoder", "student-chip") + arrow(408, 53, 34) + text("tᵢ", 486, 62, "detail-math") + arrow(408, 155, 34) + text("uᵢ", 486, 164, "detail-math") + text("Both generation branches train in Ours.", 270, 204, "detail-label");
      description = "Fun-Audio-Chat has a shared LLM, text projection and separate speech-token decoder.";
    } else if (stage === 1) {
      body = chip(121, 24, 297, "Shared generation model", "student-chip") + '<path class="detail-arrow" d="M270 55v33m-4-5 4 5 4-5"/>' + chip(12, 106, 77, "text", "text-chip") + chip(99, 106, 77, "speech", "student-chip") + chip(186, 106, 77, "control", "control-chip") + chip(273, 106, 77, "text", "text-chip") + chip(360, 106, 77, "speech", "student-chip") + text("…", 478, 128, "detail-math") + text("One native interleaved stream · schematic token groups", 270, 178, "detail-label");
      description = "StepAudio2-mini generates text, speech and control tokens in one native interleaved stream.";
    } else if (stage === 2) {
      body = text("STUDENT VOCABULARY", 98, 26, "detail-kicker") + text("WAVEFORM", 280, 26, "detail-kicker") + text("TEACHER VOCABULARY", 455, 26, "detail-kicker") + cells(27, 83, 4, "student-chip", 24) + arrow(146, 94, 49) + wave(204, 94, 137, 52, 36) + arrow(350, 94, 34) + cells(390, 83, 5, "teacher-chip", 22, "z") + text("Dₛ", 172, 66, "detail-math") + text("Eₜ", 368, 66, "detail-math") + text("frozen decode", 123, 150, "detail-label") + text("frozen re-encode", 416, 150, "detail-label") + text("Different token counts and codebooks. The same candidate speech.", 270, 196, "detail-label");
      description = "A student's token sequence is decoded to audio and re-encoded to a different teacher vocabulary.";
    } else if (stage === 3) {
      body = text("pφ( · | tᵢ, c, zᵢ,&lt;ₖ)", 270, 22, "detail-math") + [0, 1, 2].map((position) => {
        const x = 30 + position * 174;
        const bars = [30, 66, 43, 87, 52, 26].map((height, i) => `<rect class="probability-bar ${i === (position + 2) % 6 ? "observed-token" : ""}" x="${x + i * 20}" y="${131 - height}" width="12" height="${height}" rx="2" style="--cell:${i}"/>`).join("");
        return bars + `<path class="distribution-axis" d="M${x - 5} 133h127"/>` + text(`observed z${["₁", "₂", "₃"][position]}`, x + 58, 157, "detail-label") + text(`ℓ${["₁", "₂", "₃"][position]} = log pφ(z${["₁", "₂", "₃"][position]})`, x + 58, 184, "detail-math");
      }).join("") + text("Highlighted bar: probability assigned to the observed token", 270, 213, "detail-kicker");
      description = "Three schematic full-vocabulary distributions highlight the likelihood assigned to observed speech tokens.";
    } else if (stage === 4) {
      body = text("SPEECH", 96, 20, "detail-kicker") + text("SILENCE", 270, 20, "detail-kicker") + text("SPEECH", 444, 20, "detail-kicker") + wave(37, 52, 118, 34, 30) + '<path class="silent-line" d="M214 52h114"/>' + wave(386, 52, 118, 34, 30, 2) + [0, 1, 2].map((i) => `<g class="${i === 1 ? "mask-middle" : ""}">${chip(50 + i * 174, 88, 92, `ℓ${["₁", "₂", "₃"][i]}`, "reward-chip")}${text(`m${["₁", "₂", "₃"][i]} = ${i === 1 && masked ? 0 : 1}`, 96 + i * 174, 143, "detail-label")}</g>`).join("") + text(masked ? "Rᵀᵀˢ = λT · Σₖ mₖℓₖ / Σₖ mₖ" : "Rᵘⁿᵐᵃˢᵏᵉᵈ = λT · Σₖ ℓₖ / K", 270, 190, "detail-math");
      description = "The silence mask changes which token log scores contribute to the reward average, not the scoring context.";
    } else {
      body = text("CANDIDATE REWARDS", 107, 22, "detail-kicker") + text("GROUP ADVANTAGES", 311, 22, "detail-kicker") + [0, 1, 2, 3].map((i) => chip(55, 41 + i * 38, 104, `R${["₁", "₂", "₃", "₄"][i]}`, "reward-chip") + arrow(178, 56 + i * 38, 42) + chip(248, 41 + i * 38, 126, `Â${["₁", "₂", "₃", "₄"][i]}`, "reward-chip")).join("") + '<path class="detail-arrow" d="M389 56h15v114h-15m15-57h19"/>' + chip(428, 97, 107, "GRPO", "student-chip") + text("μR, σR from the same four responses", 270, 210, "detail-label");
      description = "Four candidate rewards become group-relative advantages for GRPO; no numeric reward outcomes are simulated.";
    }
    root.querySelector("#flow-detail").innerHTML = detailSVG(body, description);
  }

  function renderMask() {
    root.dataset.masked = String(masked);
    mask.setAttribute("aria-pressed", String(masked));
    mask.querySelector("strong").textContent = masked ? "on" : "off";
    root.querySelector("#flow-mask-label").textContent = masked ? "m = [1, 0, 1]" : "m = [1, 1, 1]";
    if (stage === 4) {
      root.querySelector("#flow-description").textContent = masked ? steps[4].description : "Without the aggregation mask, silent units also enter the likelihood average. The full speech context and teacher scores stay unchanged. Semantic reward and quality penalties are still separate components.";
      renderDetail();
    }
  }

  function renderStep(value) {
    stage = value;
    elapsed = 0;
    root.dataset.stage = String(stage);
    root.style.setProperty("--flow-progress", "0");
    root.querySelectorAll("[data-flow-stages]").forEach((element) => element.classList.toggle("is-active", element.dataset.flowStages.split(" ").includes(String(stage))));
    tabs.forEach((tab, i) => { tab.setAttribute("aria-selected", String(i === stage)); tab.tabIndex = i === stage ? 0 : -1; });
    root.querySelector("#flow-panel").setAttribute("aria-labelledby", `flow-tab-${stage}`);
    root.querySelector("#flow-title").textContent = steps[stage].title;
    root.querySelector("#flow-description").textContent = steps[stage].description;
    root.querySelector("#flow-equation").innerHTML = steps[stage].equation;
    mask.hidden = stage !== 4;
    renderDetail();
    renderMask();
  }

  function tick(now) {
    if (lastFrame) elapsed += now - lastFrame;
    lastFrame = now;
    if (elapsed >= duration) renderStep((stage + 1) % steps.length);
    root.style.setProperty("--flow-progress", String(Math.min(1, elapsed / duration)));
    frame = requestAnimationFrame(tick);
  }
  function updatePlayback() {
    const running = requestedPlay && visible && !document.hidden;
    root.dataset.playing = String(running);
    play.textContent = requestedPlay ? "Pause sequence" : "Play sequence";
    play.setAttribute("aria-pressed", String(requestedPlay));
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    lastFrame = 0;
    if (running) frame = requestAnimationFrame(tick);
  }
  function selectStep(index, focus = false) {
    requestedPlay = false;
    renderStep(index);
    updatePlayback();
    if (focus) tabs[index].focus();
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectStep(index));
    tab.addEventListener("keydown", (event) => {
      const target = {ArrowRight: (index + 1) % steps.length, ArrowLeft: (index + steps.length - 1) % steps.length, Home: 0, End: steps.length - 1}[event.key];
      if (target !== undefined) { event.preventDefault(); selectStep(target, true); }
    });
  });
  root.querySelector("#flow-model").addEventListener("change", (event) => {
    architecture = event.target.value;
    renderOverview();
    selectStep(1);
  });
  play.addEventListener("click", () => { requestedPlay = !requestedPlay; updatePlayback(); });
  mask.addEventListener("click", () => { requestedPlay = false; masked = !masked; renderMask(); updatePlayback(); });
  root.addEventListener("focusin", (event) => {
    if (event.target.matches("[data-flow-step], #flow-panel")) { requestedPlay = false; updatePlayback(); }
  });
  document.addEventListener("visibilitychange", updatePlayback);
  motionPreference.addEventListener("change", () => { if (motionPreference.matches) requestedPlay = false; updatePlayback(); });
  new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; updatePlayback(); }, {threshold: .12}).observe(root);
  renderOverview();
  renderStep(0);
  updatePlayback();
  root.dataset.ready = "true";
})();
