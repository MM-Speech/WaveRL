"use strict";

// Confidence intervals and agreement counts are transcribed by tools/sync_paper.py.
(async () => {
  const section = document.querySelector("#statistics");
  if (!section) return;
  const escape = (value) => String(value).replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  const signed = (value) => `${value > 0 ? "+" : ""}${value.toFixed(3)}`;
  let family = "Fun-Audio-Chat-8B";
  try {
    const response = await fetch("data/evidence.json");
    if (!response.ok) throw new Error(`Could not load evidence: ${response.status}`);
    const data = await response.json();

    function renderStatistics() {
      const rows = data.bootstrap.rows.filter((row) => row.family === family);
      section.querySelector("#statistics-table").innerHTML = `<caption class="sr-only">${escape(family)}: WaveRL minus baseline, with WER direction reversed. Absolute improvements and 95% confidence intervals.</caption>
        <thead><tr><th scope="col">Ours vs.</th>${data.bootstrap.metrics.map((metric) => `<th scope="col">${escape(metric)}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((row) => `<tr><th scope="row">${escape(row.baseline)}</th>${row.metrics.map((metric) => {
          const positive = metric.low > 0;
          return `<td><span class="interval-estimate${positive ? " interval-positive" : ""}">${positive ? "<strong>" : ""}${signed(metric.delta)}${positive ? "</strong>" : ""}</span><span class="interval-range">[${metric.low.toFixed(3)}, ${metric.high.toFixed(3)}]</span></td>`;
        }).join("")}</tr>`).join("")}</tbody>`;
      section.querySelector("#statistics-context").textContent = family === "Fun-Audio-Chat-8B"
        ? "Against OPD (CV3), all four confidence intervals are above zero. Against SFT (LLM-Text), the VStyle interval includes zero; the VES, EmoAlign and WER intervals are above zero."
        : "VStyle and VES gains over Base, GRPO (Discrete Reward), and w/o Semantic Reward have intervals above zero. All four intervals against SFT (LLM-Text) include zero; EmoAlign and WER intervals also include zero for every comparison.";
      section.dataset.family = family;
    }
    section.querySelectorAll("[data-stat-family]").forEach((button) => button.addEventListener("click", () => {
      family = button.dataset.statFamily;
      section.querySelectorAll("[data-stat-family]").forEach((item) => {
        item.setAttribute("aria-pressed", String(item === button));
        item.classList.toggle("is-active", item === button);
      });
      renderStatistics();
    }));
    renderStatistics();

    document.querySelector("#agreement-table").innerHTML = `<caption class="sr-only">Scoring agreement with human preferences on ${data.agreement.samples} response pairs</caption>
      <thead><tr><th scope="col">Scoring method</th><th scope="col">Correct</th><th scope="col">Incorrect</th><th scope="col">ACC (%)</th></tr></thead>
      <tbody>${data.agreement.rows.map((row, index, rows) => `<tr class="${index > 0 && rows[index - 1].method !== row.method ? "scoring-group-start" : ""}"><th scope="row"><span>${escape(row.method)}</span><small class="scoring-configuration">${escape(row.configuration)}</small></th><td>${row.correct}</td><td>${row.incorrect}</td><td>${row.accuracy.toFixed(2)}</td></tr>`).join("")}</tbody>`;
    section.dataset.ready = "true";
  } catch (error) {
    section.querySelector("#statistics-context").textContent = "The confidence intervals and agreement results could not be loaded. Please reload the page.";
    document.querySelector("#agreement-table").innerHTML = '<caption>Agreement results could not be loaded. Please reload the page.</caption>';
    console.error(error);
  }
})();
