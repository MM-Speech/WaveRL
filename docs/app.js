"use strict";

const state = {
  samples: [], results: null,
  demoFamily: "Fun-Audio-Chat-8B", resultFamily: "Fun-Audio-Chat-8B",
  category: "all", benchmark: "expressive", visible: 4,
};
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const clock = (value) => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;
const playIcon = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m6 3 11 7-11 7Z"/></svg>';
const pauseIcon = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3h4v14H5Zm7 0h4v14h-4Z"/></svg>';
const categoryLabels = { acoustic_attributes: "Acoustic attributes", instruction: "Expressive instructions", role_play: "Role play", empathy: "Empathy" };

function stopAudio() {
  $$("audio").forEach((audio) => audio.pause());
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
  const availableCategories = Object.keys(categoryLabels).filter((category) => familySamples.some((sample) => sample.category === category));
  if (state.category !== "all" && !availableCategories.includes(state.category)) state.category = "all";
  $("#category-filter").innerHTML = '<option value="all">All categories</option>' + availableCategories.map((category) => `<option value="${category}">${categoryLabels[category]}</option>`).join("");
  $("#category-filter").value = state.category;
  let samples = familySamples.filter((sample) => state.category === "all" || sample.category === state.category);
  if (state.category === "all") {
    // Rotate categories so the first examples cover different speaking tasks.
    const categories = ["acoustic_attributes", "instruction", "role_play", "empathy"];
    const groups = categories.map((category) => samples.filter((s) => s.category === category));
    samples = Array.from({length: Math.max(...groups.map((group) => group.length))}, (_, index) => index).flatMap((index) => groups.map((group) => group[index]).filter(Boolean));
  }
  const visible = samples.slice(0, state.visible);
  $("#sample-count").textContent = `${visible.length} of ${samples.length} paired examples`;
  $("#demo-grid").innerHTML = visible.map((sample) => `<article class="demo-card" data-sample="${sample.key}">
    <div class="demo-card-top"><span class="category-tag">${sample.category_label}</span><span>${sample.content_matched ? "Matched words" : "Different wording"} · #${sample.id}</span></div>
    ${userMarkup(sample)}
    ${audioMarkup(sample, "Base")}${audioMarkup(sample, "Ours")}
  </article>`).join("");
  $("#more-examples").hidden = visible.length >= samples.length;
  $("#more-examples").textContent = `Show ${Math.min(4, samples.length - visible.length)} more examples`;
  wireAudio();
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
    state.visible = 4;
    $$("[data-demo-family]").forEach((item) => { const active = item === button; item.classList.toggle("is-active", active); item.setAttribute("aria-pressed", String(active)); });
    renderSamples();
  }));
  $("#category-filter").addEventListener("change", (event) => { state.category = event.target.value; state.visible = 4; renderSamples(); });
  $("#more-examples").addEventListener("click", () => { state.visible += 4; renderSamples(); });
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

async function main() {
  try {
    const [samples, results] = await Promise.all(["data/samples.json", "data/results.json"].map(async (path) => {
      const response = await fetch(path);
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
    $("#demo-grid").innerHTML = '<p class="load-error">Please reload the page to try again.</p>';
    console.error(error);
  }
}
main();
