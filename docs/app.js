"use strict";

const state = {
  samples: [], results: null,
  demoFamily: "Fun-Audio-Chat-8B", resultFamily: "Fun-Audio-Chat-8B",
  benchmark: "expressive", demoPage: 0,
};
const DEMO_PAGE_SIZE = 4;
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const clock = (value) => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;
const playIcon = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m6 3 11 7-11 7Z"/></svg>';
const pauseIcon = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3h4v14H5Zm7 0h4v14h-4Z"/></svg>';

function stopAudio() {
  $$("audio").forEach((audio) => audio.pause());
}

const overview = $("#video");
let suspendingOverview = false;

function suspendOverview() {
  overview.muted = true;
  if (!overview.paused) {
    suspendingOverview = true;
    overview.pause();
  }
}

function wireOverview() {
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const demos = $("#demo-grid");
  let visible = false;
  let pausedByViewer = false;
  const listening = () => $$("#demo-grid audio").some((audio) => !audio.paused && !audio.ended);
  const available = () => visible && !document.hidden && !listening();

  function syncPlayback() {
    if (!available()) {
      suspendOverview();
    } else if (overview.paused && !pausedByViewer && !motion.matches) {
      overview.muted = true;
      // Native controls remain available when the browser blocks autoplay.
      overview.play().catch(() => {});
    }
  }

  overview.addEventListener("pause", () => {
    if (!suspendingOverview && available()) pausedByViewer = true;
    suspendingOverview = false;
  });
  overview.addEventListener("play", () => {
    pausedByViewer = false;
    if (listening() || document.hidden) suspendOverview();
  });
  overview.addEventListener("volumechange", () => {
    if (!overview.muted && listening()) suspendOverview();
  });
  // Media events do not bubble. Capture also covers samples on subsequent pages.
  demos.addEventListener("play", suspendOverview, true);
  demos.addEventListener("pause", syncPlayback, true);
  document.addEventListener("visibilitychange", syncPlayback);
  motion.addEventListener("change", () => motion.matches ? suspendOverview() : syncPlayback());
  if (!window.IntersectionObserver) return;
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting && entry.intersectionRatio >= 0.2;
    syncPlayback();
  }, { threshold: 0.2 }).observe(overview);
}

function playerMarkup(record, description) {
  return `<div class="audio-player">
      <button class="play-button" type="button" aria-label="Play ${escapeHTML(description)}">${playIcon}</button>
      <div class="waveform" role="slider" tabindex="0" aria-label="Playback position for ${escapeHTML(description)}" aria-valuemin="0" aria-valuemax="${record.duration}" aria-valuenow="0" aria-valuetext="0:00 of ${clock(record.duration)}">${record.waveform.map((peak) => `<i style="height:${Math.max(4, peak * 100)}%"></i>`).join("")}</div>
      <span class="audio-time">${clock(record.duration)}</span>
      <audio preload="none" src="${escapeHTML(record.audio)}" data-label="${escapeHTML(description)}" data-duration="${record.duration}"></audio>
    </div>`;
}

function userMarkup(sample) {
  return `<div class="user-request">
    <div class="response-meta"><span class="response-name">User question</span><span class="input-label">Spoken input</span></div>
    ${playerMarkup(sample.user, `User question, ${sample.family}, VStyle example ${sample.id}`)}
    <details class="transcript"><summary>Question transcript</summary><p>${escapeHTML(sample.prompt)}</p></details>
  </div>`;
}

function audioMarkup(sample, method) {
  const response = sample.responses[method];
  return `<div class="response ${method === "Ours" ? "ours" : "base"}">
    <div class="response-meta"><span class="response-name">${method}${method === "Ours" ? "<small>WaveRL</small>" : ""}</span></div>
    ${playerMarkup(response, `${method}, ${sample.family}, VStyle example ${sample.id}`)}
    ${response.transcript ? `<details class="transcript"><summary>Transcript</summary><p>${escapeHTML(response.transcript)}</p>${response.transcript_source === "archived_evaluation_transcript" ? '<small class="transcript-source">Transcribed in the original evaluation record.</small>' : ""}</details>` : ""}
  </div>`;
}

function wireAudio() {
  $$(".audio-player").forEach((player) => {
    const audio = player.querySelector("audio");
    const button = player.querySelector(".play-button");
    const waveform = player.querySelector(".waveform");
    const bars = [...waveform.children];
    const time = player.querySelector(".audio-time");
    const duration = () => Number.isFinite(audio.duration) ? audio.duration : Number(audio.dataset.duration);
    const update = () => {
      const progress = audio.currentTime / duration();
      bars.forEach((bar, i) => bar.classList.toggle("is-played", i / bars.length < progress));
      time.textContent = audio.currentTime > 0 ? `${clock(audio.currentTime)} / ${clock(duration())}` : clock(duration());
      waveform.setAttribute("aria-valuenow", audio.currentTime.toFixed(1));
      waveform.setAttribute("aria-valuetext", `${clock(audio.currentTime)} of ${clock(duration())}`);
    };
    const toggle = async () => {
      if (!audio.paused) { audio.pause(); return; }
      suspendOverview();
      stopAudio();
      try {
        if (audio.ended) audio.currentTime = 0;
        await audio.play();
      } catch (error) {
        if (error.name === "AbortError") return;
        let message = player.parentElement.querySelector(".audio-error");
        if (!message) {
          message = document.createElement("p");
          message.className = "audio-error";
          message.setAttribute("role", "status");
          player.after(message);
        }
        message.textContent = "Playback could not start. Please try again.";
      }
    };
    const seek = (seconds) => {
      const apply = () => { audio.currentTime = Math.min(duration(), Math.max(0, seconds)); update(); };
      if (audio.readyState === 0) {
        audio.addEventListener("loadedmetadata", apply, { once: true });
        audio.load();
      } else apply();
    };
    button.addEventListener("click", toggle);
    audio.addEventListener("play", () => {
      button.innerHTML = pauseIcon;
      button.setAttribute("aria-label", `Pause ${audio.dataset.label}`);
    });
    audio.addEventListener("pause", () => {
      button.innerHTML = playIcon;
      button.setAttribute("aria-label", `Play ${audio.dataset.label}`);
    });
    audio.addEventListener("ended", update);
    audio.addEventListener("timeupdate", update);
    waveform.addEventListener("click", (event) => {
      const bounds = waveform.getBoundingClientRect();
      seek((event.clientX - bounds.left) / bounds.width * duration());
    });
    waveform.addEventListener("keydown", (event) => {
      const actions = { ArrowLeft: () => seek(audio.currentTime - 5), ArrowRight: () => seek(audio.currentTime + 5), Home: () => seek(0), End: () => seek(duration()), " ": toggle };
      if (actions[event.key]) { event.preventDefault(); actions[event.key](); }
    });
  });
}

function renderSamples() {
  stopAudio();
  const familySamples = state.samples.filter((sample) => sample.family === state.demoFamily);
  // Keep the existing order, alternating between speaking tasks.
  const categories = ["acoustic_attributes", "instruction", "role_play", "empathy"];
  const groups = categories.map((category) => familySamples.filter((sample) => sample.category === category));
  const samples = Array.from({length: Math.max(0, ...groups.map((group) => group.length))}, (_, index) => index).flatMap((index) => groups.map((group) => group[index]).filter(Boolean));
  const totalPages = Math.max(1, Math.ceil(samples.length / DEMO_PAGE_SIZE));
  state.demoPage = Math.max(0, Math.min(state.demoPage, totalPages - 1));
  const start = state.demoPage * DEMO_PAGE_SIZE;
  const visibleSamples = samples.slice(start, start + DEMO_PAGE_SIZE);
  $("#sample-count").textContent = samples.length ? `${start + 1}–${start + visibleSamples.length} of ${samples.length} paired examples` : "No paired examples available.";
  $("#demo-grid").innerHTML = visibleSamples.map((sample) => `<article class="demo-card" data-sample="${sample.key}">
    <div class="demo-card-top"><span class="category-tag">${sample.category_label}</span></div>
    ${userMarkup(sample)}
    ${audioMarkup(sample, "Base")}${audioMarkup(sample, "Ours")}
  </article>`).join("");
  $("#demo-pagination").hidden = totalPages <= 1;
  $("#demo-page-status").textContent = `Page ${state.demoPage + 1} of ${totalPages}`;
  $("#demo-previous").disabled = state.demoPage === 0;
  $("#demo-next").disabled = state.demoPage === totalPages - 1;
  wireAudio();
}

function changeDemoPage(direction) {
  state.demoPage += direction;
  renderSamples();
  $("#demo-grid .play-button")?.focus({ preventScroll: true });
  $("#listen .demo-toolbar").scrollIntoView({
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    block: "start",
  });
}

const expressiveHeaders = ["Acous.", "Instr.", "Role play", "Empathy", "Overall", "NISQA", "DNSMOS", "EmoAlign (%)", "VES", "WER (%) ↓"];
const voiceHeaders = ["AlpacaEval", "CommonEval", "WildVoice", "SD-QA PANDA", "SD-QA Acc.", "MMSU", "BBH", "OpenBookQA", "IFEval", "AdvBench", "Overall"];

function renderResults() {
  const expressive = state.results.expressive.filter((row) => row.family === state.resultFamily);
  const voice = state.results.voicebench.filter((row) => row.family === state.resultFamily);
  const base = expressive.find((row) => row.method === "Base");
  const ours = expressive.find((row) => row.method === "Ours");
  const baseVoice = voice.find((row) => row.method === "Base");
  const oursVoice = voice.find((row) => row.method === "Ours");
  const metrics = [
    ["VStyle Overall", base.values[4], ours.values[4], "Higher is better"],
    ["EchoMind VES", base.values[8], ours.values[8], "Higher is better"],
    ["VoiceBench Overall", baseVoice.values[10], oursVoice.values[10], "Higher is better"],
    ["Seed-TTS-Eval WER", base.values[9], ours.values[9], "Lower is better · %"],
  ];
  $("#score-summary").innerHTML = metrics.map(([name, before, after, note]) => `<div class="score-cell"><div class="score-cell-label">${name}</div><div class="score-cell-values"><span class="old">${before.toFixed(2)}</span><span class="vs">to</span><span class="new">${after.toFixed(2)}</span></div><div class="score-cell-note">Base to Ours · ${note}</div></div>`).join("");
  const rows = state.benchmark === "expressive" ? expressive : voice;
  const headers = state.benchmark === "expressive" ? expressiveHeaders : voiceHeaders;
  const groups = state.benchmark === "expressive" ? '<tr class="group-header"><th scope="col">Training method</th><th colspan="5" scope="colgroup">VStyle</th><th colspan="4" scope="colgroup">EchoMind</th><th scope="colgroup">Seed-TTS-Eval</th></tr>' : '<tr class="group-header"><th scope="col">Training method</th><th colspan="11" scope="colgroup">VoiceBench</th></tr>';
  $("#results-table").innerHTML = `<caption class="sr-only">${state.resultFamily} — ${state.benchmark === "expressive" ? "Expressive speech" : "VoiceBench"} paper results</caption><thead>${groups}<tr><th scope="col">${state.resultFamily}</th>${headers.map((header) => `<th scope="col">${header}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr class="${row.method === "Ours" ? "ours-row" : row.method === "Base" ? "base-row" : ""}"><td>${escapeHTML(row.method)}</td>${row.values.map((value, index) => `<td class="${row.emphasized[index] ? "best" : ""}">${value.toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  $("#table-note").textContent = state.benchmark === "expressive" ? "VStyle Overall gives equal weight to its four dimensions, using the official category weights within each dimension. EmoAlign and WER are percentages. Bold values reproduce the paper’s highlighting among post-training methods; lower WER is better. CV3 denotes CosyVoice3." : "AlpacaEval, CommonEval, and WildVoice report judge scores. The remaining task columns report percentages. Overall averages nine tasks on a 0–100 scale: the three judge scores are multiplied by 20, and the two SD-QA columns are averaged into one task. Bold values reproduce the paper’s highlighting among post-training methods. CV3 denotes CosyVoice3.";
  $("#results-panel").setAttribute("aria-labelledby", `tab-${state.benchmark}`);
  const references = state.results.expressive.filter((row) => row.family === "Closed-source Models");
  $("#reference-table").innerHTML = `<caption class="sr-only">Closed-source models on VStyle, EchoMind, and Seed-TTS-Eval</caption><thead><tr class="group-header"><th scope="col">Reference model</th><th colspan="5" scope="colgroup">VStyle</th><th colspan="4" scope="colgroup">EchoMind</th><th scope="colgroup">Seed-TTS-Eval</th></tr><tr><th scope="col">Model</th>${expressiveHeaders.map((header) => `<th scope="col">${header}</th>`).join("")}</tr></thead><tbody>${references.map((row) => `<tr><td>${escapeHTML(row.method)}</td>${row.values.map((value) => `<td>${value.toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function wireControls() {
  $$("[data-demo-family]").forEach((button) => button.addEventListener("click", () => {
    state.demoFamily = button.dataset.demoFamily;
    state.demoPage = 0;
    $$("[data-demo-family]").forEach((item) => { const active = item === button; item.classList.toggle("is-active", active); item.setAttribute("aria-pressed", String(active)); });
    renderSamples();
  }));
  $("#demo-previous").addEventListener("click", () => changeDemoPage(-1));
  $("#demo-next").addEventListener("click", () => changeDemoPage(1));
  $$("[data-result-family]").forEach((button) => button.addEventListener("click", () => {
    state.resultFamily = button.dataset.resultFamily;
    $$("[data-result-family]").forEach((item) => { const active = item === button; item.classList.toggle("is-active", active); item.setAttribute("aria-pressed", String(active)); });
    renderResults();
  }));
  $$("[data-benchmark]").forEach((button) => {
    button.addEventListener("click", () => {
      state.benchmark = button.dataset.benchmark;
      $$("[data-benchmark]").forEach((item) => { const active = item === button; item.classList.toggle("is-active", active); item.setAttribute("aria-selected", String(active)); item.tabIndex = active ? 0 : -1; });
      renderResults();
    });
    button.addEventListener("keydown", (event) => {
      if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
        event.preventDefault();
        const buttons = $$("[data-benchmark]");
        const next = event.key === "Home" ? buttons[0] : event.key === "End" ? buttons.at(-1) : buttons.find((item) => item !== button);
        next.click(); next.focus();
      }
    });
  });

}

function wireCitation() {
  const button = $("#copy-citation");
  const label = button.querySelector("span");
  const code = $("#bibtex");
  const status = $("#citation-status");
  let timer;
  button.hidden = false;
  button.addEventListener("click", async () => {
    clearTimeout(timer);
    status.textContent = "";
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = "Copied!";
    } catch {
      window.getSelection()?.selectAllChildren(code);
      status.textContent = "Use your device’s Copy command to copy the selected BibTeX.";
      label.textContent = "Copy BibTeX";
    }
    timer = setTimeout(() => {
      label.textContent = "Copy BibTeX";
      status.textContent = "";
    }, 3000);
  });
}

async function main() {
  try {
    const [samples, results] = await Promise.all(["data/samples.json", "data/results.json"].map(async (path) => {
      const response = await fetch(path, { cache: "no-cache" });
      if (!response.ok) throw new Error(`Could not load ${path}: ${response.status}`);
      return response.json();
    }));
    state.samples = samples;
    state.results = results;
    $("#abstract-text").textContent = results.abstract;
    renderSamples(); renderResults(); wireControls();
    document.documentElement.dataset.ready = "true";
  } catch (error) {
    $("#sample-count").textContent = "The page data could not be loaded.";
    $("#demo-pagination").hidden = true;
    $("#demo-grid").innerHTML = '<p class="load-error">Please reload the page to try again.</p>';
    console.error(error);
  }
}
wireOverview();
wireCitation();
main();
