"use strict";

// Every plotted value comes from the supplied paper tables. No rescaling per method.
(async () => {
  const root = document.querySelector("#ablations");
  if (!root) return;
  const escape = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  try {
    const [results, teachers] = await Promise.all(["data/results.json", "data/teacher-comparison.json"].map(async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Could not load ${url}`);
      return response.json();
    }));
    let family = "StepAudio2-mini";
    const methods = ["Base", "w/o Semantic Reward", "Ours"];
    const labels = methods;
    const colors = ["#999894", "#b99750", "#a82117"];

    function bars(values, maximum, metric) {
      const y = [39, 103, 167];
      const left = 15, width = 424;
      const ticks = Array.from({length:6}, (_, i) => i * maximum / 5);
      return `<svg viewBox="0 0 495 248" role="img" aria-label="${escape(family + ', ' + metric + ': ' + values.map((v, i) => labels[i] + ' ' + v.toFixed(2)).join('; '))}">
        ${ticks.map((tick) => `<path d="M${left + tick / maximum * width} 34V218" class="ablation-grid"/><text x="${left + tick / maximum * width}" y="239" class="ablation-tick" text-anchor="middle">${tick}</text>`).join("")}
        ${values.map((value, i) => `<text x="${left}" y="${y[i] - 10}" class="ablation-label">${labels[i]}</text><rect x="${left}" y="${y[i]}" width="${value / maximum * width}" height="23" rx="3" fill="${colors[i]}"/><text class="ablation-value" x="${left + value / maximum * width + 9}" y="${y[i] + 17}">${value.toFixed(2)}</text>`).join("")}
      </svg>`;
    }

    function renderSemantic() {
      const metric = Number(root.querySelector("#semantic-metric").value);
      const metricName = root.querySelector("#semantic-metric").selectedOptions[0].textContent;
      const expression = methods.map((method) => results.expressive.find((r) => r.family === family && r.method === method).values[metric]);
      const voice = methods.map((method) => results.voicebench.find((r) => r.family === family && r.method === method).values[10]);
      root.querySelector("#semantic-expression").innerHTML = bars(expression, 5, metricName);
      root.querySelector("#semantic-voicebench").innerHTML = bars(voice, 100, "VoiceBench Overall");
      root.querySelector("#semantic-takeaway").textContent = `${family}: moving from w/o Semantic Reward to Ours changes ${metricName} from ${expression[1].toFixed(2)} to ${expression[2].toFixed(2)}, and VoiceBench Overall from ${voice[1].toFixed(2)} to ${voice[2].toFixed(2)}.`;
      root.querySelector("#semantic-scope").textContent = family === "StepAudio2-mini" ? "StepAudio2-mini uses one model for text, speech and control actions. w/o Semantic Reward and Ours both update the shared generation model. The comparison measures the effect of semantic supervision under this training setup." : "For Fun-Audio-Chat-8B, w/o Semantic Reward trains only the speech-token decoder. Ours also trains the shared LLM backbone and text projection. This comparison changes both reward composition and trainable scope.";
      root.dataset.family = family;
    }
    root.querySelectorAll("[data-ablation-family]").forEach((button) => button.addEventListener("click", () => {
      family = button.dataset.ablationFamily;
      root.querySelectorAll("[data-ablation-family]").forEach((item) => { item.setAttribute("aria-pressed", String(item === button)); item.classList.toggle("is-active", item === button); });
      renderSemantic();
    }));
    root.querySelector("#semantic-metric").addEventListener("change", renderSemantic);
    renderSemantic();

    const overall = teachers.rows.find((r) => r.benchmark === "VStyle" && r.metric === "Overall");
    const highlightMethods = [["Base", "", 0], ["OPD (CV3)", "CosyVoice3", 3], ["w/o Semantic Reward", "CosyVoice3", 5], ["w/o Semantic Reward", "Qwen3-TTS", 4]];
    root.querySelector("#teacher-highlights").innerHTML = highlightMethods.map(([method, teacher, index]) => `<div class="${index >= 4 ? "teacher-highlight-ours" : ""}"><span>${method}</span><span class="teacher-context">${teacher}</span><strong>${overall.values[index].toFixed(2)}</strong><small>VStyle Overall</small></div>`).join("");
    const headings = teachers.methods.map(escape);
    let previousGroup = null;
    const tableRows = teachers.rows.map((row) => {
      let group = "";
      if (row.benchmark !== previousGroup) {
        group = `<tr class="teacher-group"><th colspan="7" scope="colgroup">${escape(row.benchmark)}</th></tr>`;
        previousGroup = row.benchmark;
      }
      const name = {"Acous.":"Acoustic attributes", "Instr.":"Expressive instructions", "EmoAlign":"EmoAlign (%)", "WER":"WER (%) ↓"}[row.metric] || row.metric;
      return group + `<tr><th scope="row">${escape(name)}</th>${row.values.map((value, i) => `<td class="${i >= 4 ? "teacher-ours" : ""}">${row.emphasized[i] ? "<strong>" : ""}${value.toFixed(2)}${row.emphasized[i] ? "</strong>" : ""}</td>`).join("")}</tr>`;
    }).join("");
    root.querySelector("#teacher-table").innerHTML = `<caption class="sr-only">${escape(teachers.source)}. Fun-Audio-Chat-8B, all six methods and ten metrics.</caption><thead><tr><th scope="col">Metric</th>${headings.map((name) => `<th scope="col">${name}</th>`).join("")}</tr></thead><tbody>${tableRows}</tbody>`;
    root.dataset.ready = "true";
  } catch (error) {
    root.querySelector("#semantic-takeaway").textContent = "The experiment tables could not be loaded. Please reload the page.";
    console.error(error);
  }
})();
