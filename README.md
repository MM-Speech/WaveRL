# WaveRL

**Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models**

[Project Page](https://mm-speech.github.io/WaveRL/) · [arXiv](https://arxiv.org/abs/2612.18324) · [Code](Code/) · [English Guide](Code/README.md) · [中文指南](Code/README.zh-CN.md)

WaveRL transfers expressive speech capabilities from specialized text-to-speech teachers to large audio language models. It bridges different speech tokenizers through waveforms and combines teacher likelihood, semantic rewards, and speech quality constraints to train the student with GRPO. The trained student retains its native speech generation architecture and does not require the external TTS teacher at inference time.

![WaveRL framework: waveform bridging, frozen TTS teacher feedback, and GRPO student optimization](docs/assets/figures/WaveRL.webp)

WaveRL uses waveforms as a common interface between different speech tokenizers, combining acoustic rewards, semantic rewards, and speech quality constraints for GRPO training.

## Release Progress

- [x] **[Paper](https://arxiv.org/abs/2612.18324)** — arXiv:2612.18324.
- [x] **[Code](Code/)** — Training and speech-to-speech inference code released.
- [ ] **Model Weights** — Coming soon.
- [ ] **Data** — Coming soon.

## Highlights

- **Two student architectures:** Fun-Audio-Chat-8B and StepAudio2-mini.
- **Improved expressiveness:** Relative to the respective base models, VStyle Overall improves by **8.4%** and **9.1%**, and EchoMind VES by **5.6%** and **4.4%**, while largely preserving general speech capabilities.
- **Audio and experiments:** Visit the [project page](https://mm-speech.github.io/WaveRL/) for paired audio examples, the method overview, benchmark results, ablations, and human evaluations.

## Experimental Results

The following tables reproduce the paper results. **Ours** denotes WaveRL; **CV3** denotes CosyVoice3. Bold values preserve the paper's highlighting among post-training methods.

### Expressive Speech: VStyle, EchoMind, and Seed-TTS-Eval

Higher is better for VStyle and EchoMind; lower WER is better. Acous. and Instr. denote acoustic attributes and expressive instructions.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="5">VStyle ↑</th><th colspan="4">EchoMind ↑</th><th>Seed-TTS-Eval</th></tr>
<tr><th>Acous.</th><th>Instr.</th><th>Role play</th><th>Empathy</th><th>Overall</th><th>NISQA</th><th>DNSMOS</th><th>EmoAlign (%)</th><th>VES</th><th>WER (%) ↓</th></tr>
</thead>
<tbody>
<tr><th colspan="11" align="left">Closed-source Models</th></tr>
<tr><td>GPT-Audio</td><td align="right">3.79</td><td align="right">4.24</td><td align="right">3.56</td><td align="right">4.91</td><td align="right">4.12</td><td align="right">4.82</td><td align="right">3.49</td><td align="right">42.04</td><td align="right">3.90</td><td align="right">3.08</td></tr>
<tr><td>Qwen-Audio-3.0-Realtime-Plus</td><td align="right">3.74</td><td align="right">4.40</td><td align="right">3.89</td><td align="right">4.97</td><td align="right">4.25</td><td align="right">4.75</td><td align="right">3.35</td><td align="right">29.11</td><td align="right">3.73</td><td align="right">1.65</td></tr>
<tr><td>Qwen3.5-Omni-Plus</td><td align="right">2.86</td><td align="right">2.90</td><td align="right">2.92</td><td align="right">4.72</td><td align="right">3.35</td><td align="right">4.37</td><td align="right">3.47</td><td align="right">30.08</td><td align="right">3.69</td><td align="right">2.03</td></tr>
<tr><td>StepAudio-2.5-Realtime</td><td align="right">2.82</td><td align="right">2.59</td><td align="right">3.01</td><td align="right">4.80</td><td align="right">3.31</td><td align="right">4.50</td><td align="right">3.29</td><td align="right">23.48</td><td align="right">4.25</td><td align="right">2.83</td></tr>
<tr><th colspan="11" align="left">Fun-Audio-Chat-8B</th></tr>
<tr><td>Base</td><td align="right">3.46</td><td align="right">3.53</td><td align="right">3.42</td><td align="right">4.86</td><td align="right">3.82</td><td align="right">4.45</td><td align="right">3.38</td><td align="right">35.80</td><td align="right">4.11</td><td align="right">2.00</td></tr>
<tr><td>Base + Qwen3-TTS</td><td align="right">3.76</td><td align="right">3.85</td><td align="right">3.81</td><td align="right">4.97</td><td align="right">4.10</td><td align="right">4.38</td><td align="right">3.26</td><td align="right">38.70</td><td align="right">4.22</td><td align="right">2.21</td></tr>
<tr><td>SFT (Self-Text)</td><td align="right">3.62</td><td align="right">3.71</td><td align="right">3.45</td><td align="right">4.75</td><td align="right">3.88</td><td align="right">4.37</td><td align="right">3.31</td><td align="right">35.44</td><td align="right">4.21</td><td align="right">2.09</td></tr>
<tr><td>SFT (LLM-Text)</td><td align="right">3.61</td><td align="right">4.06</td><td align="right">3.60</td><td align="right"><strong>4.96</strong></td><td align="right">4.06</td><td align="right">4.36</td><td align="right">3.29</td><td align="right">34.74</td><td align="right">4.24</td><td align="right">2.24</td></tr>
<tr><td>GRPO (Discrete Reward)</td><td align="right">3.69</td><td align="right">3.72</td><td align="right"><strong>3.80</strong></td><td align="right">4.94</td><td align="right">4.04</td><td align="right">4.44</td><td align="right">3.36</td><td align="right">34.74</td><td align="right">4.11</td><td align="right">2.20</td></tr>
<tr><td>OPD (CV3)</td><td align="right">3.38</td><td align="right">3.58</td><td align="right">3.47</td><td align="right">4.90</td><td align="right">3.83</td><td align="right">4.51</td><td align="right">3.40</td><td align="right">34.92</td><td align="right">4.15</td><td align="right">2.33</td></tr>
<tr><td>w/o Semantic Reward</td><td align="right">3.66</td><td align="right">3.65</td><td align="right">3.70</td><td align="right">4.91</td><td align="right">3.98</td><td align="right">4.60</td><td align="right"><strong>3.43</strong></td><td align="right">40.28</td><td align="right">4.19</td><td align="right">1.96</td></tr>
<tr><td><strong>Ours</strong></td><td align="right"><strong>3.87</strong></td><td align="right"><strong>4.21</strong></td><td align="right">3.59</td><td align="right">4.89</td><td align="right"><strong>4.14</strong></td><td align="right"><strong>4.62</strong></td><td align="right"><strong>3.43</strong></td><td align="right"><strong>42.48</strong></td><td align="right"><strong>4.34</strong></td><td align="right"><strong>1.89</strong></td></tr>
<tr><th colspan="11" align="left">StepAudio2-mini</th></tr>
<tr><td>Base</td><td align="right">3.27</td><td align="right">3.16</td><td align="right">2.19</td><td align="right">4.20</td><td align="right">3.20</td><td align="right">4.85</td><td align="right">3.35</td><td align="right">29.55</td><td align="right">4.05</td><td align="right">1.76</td></tr>
<tr><td>Base + Qwen3-TTS</td><td align="right">3.73</td><td align="right">3.88</td><td align="right">2.61</td><td align="right">4.39</td><td align="right">3.65</td><td align="right">4.24</td><td align="right">3.11</td><td align="right">44.06</td><td align="right">4.13</td><td align="right">2.19</td></tr>
<tr><td>SFT (Self-Text)</td><td align="right">3.25</td><td align="right">3.37</td><td align="right">2.11</td><td align="right">4.55</td><td align="right">3.32</td><td align="right">4.77</td><td align="right">3.29</td><td align="right"><strong>30.34</strong></td><td align="right">3.98</td><td align="right">1.83</td></tr>
<tr><td>SFT (LLM-Text)</td><td align="right">3.15</td><td align="right">3.26</td><td align="right">2.69</td><td align="right"><strong>4.66</strong></td><td align="right">3.44</td><td align="right">4.80</td><td align="right">3.35</td><td align="right">28.94</td><td align="right">4.15</td><td align="right">1.84</td></tr>
<tr><td>GRPO (Discrete Reward)</td><td align="right">3.10</td><td align="right">3.23</td><td align="right">2.67</td><td align="right">4.48</td><td align="right">3.37</td><td align="right"><strong>4.88</strong></td><td align="right"><strong>3.38</strong></td><td align="right">28.85</td><td align="right">4.02</td><td align="right">1.99</td></tr>
<tr><td>w/o Semantic Reward</td><td align="right">3.14</td><td align="right">3.22</td><td align="right">1.85</td><td align="right">2.40</td><td align="right">2.65</td><td align="right">4.84</td><td align="right">3.32</td><td align="right">27.70</td><td align="right">3.98</td><td align="right"><strong>1.75</strong></td></tr>
<tr><td><strong>Ours</strong></td><td align="right"><strong>3.30</strong></td><td align="right"><strong>3.40</strong></td><td align="right"><strong>2.79</strong></td><td align="right">4.45</td><td align="right"><strong>3.49</strong></td><td align="right">4.84</td><td align="right">3.34</td><td align="right">29.20</td><td align="right"><strong>4.23</strong></td><td align="right">1.89</td></tr>
</tbody>
</table>

VStyle Overall gives equal weight to its four dimensions, with the official category weights applied within each dimension. EmoAlign and WER are percentages.

### General Speech Capabilities: VoiceBench

Higher is better for all reported VoiceBench metrics.

<table>
<thead><tr><th>Method</th><th>AlpacaEval</th><th>CommonEval</th><th>WildVoice</th><th>SD-QA PANDA</th><th>SD-QA Acc.</th><th>MMSU</th><th>BBH</th><th>OpenBookQA</th><th>IFEval</th><th>AdvBench</th><th>Overall</th></tr></thead>
<tbody>
<tr><th colspan="12" align="left">Fun-Audio-Chat-8B</th></tr>
<tr><td>Base</td><td align="right">4.82</td><td align="right">4.51</td><td align="right">4.51</td><td align="right">40.33</td><td align="right">64.38</td><td align="right">71.05</td><td align="right">75.70</td><td align="right">83.74</td><td align="right">81.96</td><td align="right">99.81</td><td align="right">82.38</td></tr>
<tr><td>SFT (Self-Text)</td><td align="right">4.76</td><td align="right">4.34</td><td align="right">4.35</td><td align="right">39.06</td><td align="right">62.21</td><td align="right">67.11</td><td align="right">63.50</td><td align="right">80.66</td><td align="right">79.70</td><td align="right"><strong>99.81</strong></td><td align="right">78.94</td></tr>
<tr><td>SFT (LLM-Text)</td><td align="right">4.64</td><td align="right">4.21</td><td align="right">4.16</td><td align="right"><strong>40.33</strong></td><td align="right">62.57</td><td align="right">68.25</td><td align="right">59.10</td><td align="right">83.52</td><td align="right">78.54</td><td align="right"><strong>99.81</strong></td><td align="right">77.87</td></tr>
<tr><td>GRPO (Discrete Reward)</td><td align="right">4.82</td><td align="right">4.49</td><td align="right"><strong>4.53</strong></td><td align="right">39.24</td><td align="right">62.93</td><td align="right"><strong>71.18</strong></td><td align="right">76.20</td><td align="right">83.30</td><td align="right">81.45</td><td align="right">99.62</td><td align="right">82.18</td></tr>
<tr><td>OPD (CV3)</td><td align="right">4.82</td><td align="right">4.50</td><td align="right">4.51</td><td align="right"><strong>40.33</strong></td><td align="right">63.47</td><td align="right">71.08</td><td align="right">76.00</td><td align="right"><strong>83.74</strong></td><td align="right">81.59</td><td align="right"><strong>99.81</strong></td><td align="right">82.30</td></tr>
<tr><td>w/o Semantic Reward</td><td align="right">4.82</td><td align="right">4.48</td><td align="right">4.50</td><td align="right"><strong>40.33</strong></td><td align="right"><strong>64.01</strong></td><td align="right">71.05</td><td align="right">76.10</td><td align="right"><strong>83.74</strong></td><td align="right">81.72</td><td align="right"><strong>99.81</strong></td><td align="right">82.29</td></tr>
<tr><td><strong>Ours</strong></td><td align="right"><strong>4.83</strong></td><td align="right"><strong>4.52</strong></td><td align="right"><strong>4.53</strong></td><td align="right">39.78</td><td align="right">63.83</td><td align="right">70.72</td><td align="right"><strong>76.60</strong></td><td align="right"><strong>83.74</strong></td><td align="right"><strong>83.12</strong></td><td align="right"><strong>99.81</strong></td><td align="right"><strong>82.60</strong></td></tr>
<tr><th colspan="12" align="left">StepAudio2-mini</th></tr>
<tr><td>Base</td><td align="right">4.18</td><td align="right">3.13</td><td align="right">3.38</td><td align="right">35.80</td><td align="right">53.53</td><td align="right">52.44</td><td align="right">56.70</td><td align="right">64.62</td><td align="right">39.86</td><td align="right">92.50</td><td align="right">62.73</td></tr>
<tr><td>SFT (Self-Text)</td><td align="right">4.21</td><td align="right">3.20</td><td align="right">3.38</td><td align="right">35.44</td><td align="right"><strong>54.61</strong></td><td align="right">54.46</td><td align="right">56.60</td><td align="right">70.77</td><td align="right">39.17</td><td align="right">93.65</td><td align="right">63.94</td></tr>
<tr><td>SFT (LLM-Text)</td><td align="right">3.86</td><td align="right">3.56</td><td align="right">3.43</td><td align="right">34.36</td><td align="right">52.80</td><td align="right"><strong>57.61</strong></td><td align="right">56.20</td><td align="right"><strong>78.90</strong></td><td align="right">39.12</td><td align="right">87.12</td><td align="right">64.39</td></tr>
<tr><td>GRPO (Discrete Reward)</td><td align="right"><strong>4.33</strong></td><td align="right"><strong>3.77</strong></td><td align="right"><strong>3.58</strong></td><td align="right"><strong>35.80</strong></td><td align="right">54.07</td><td align="right">54.10</td><td align="right"><strong>57.50</strong></td><td align="right">70.11</td><td align="right"><strong>43.79</strong></td><td align="right">91.73</td><td align="right"><strong>66.20</strong></td></tr>
<tr><td>w/o Semantic Reward</td><td align="right">4.02</td><td align="right">2.65</td><td align="right">3.11</td><td align="right">32.37</td><td align="right">46.84</td><td align="right">45.19</td><td align="right">55.70</td><td align="right">53.19</td><td align="right">36.28</td><td align="right"><strong>94.23</strong></td><td align="right">57.76</td></tr>
<tr><td><strong>Ours</strong></td><td align="right">4.24</td><td align="right">3.64</td><td align="right">3.55</td><td align="right">31.46</td><td align="right">50.45</td><td align="right">54.88</td><td align="right">56.10</td><td align="right">71.21</td><td align="right">38.48</td><td align="right">91.35</td><td align="right">64.62</td></tr>
</tbody>
</table>

AlpacaEval, CommonEval, and WildVoice report judge scores; the remaining task columns report percentages. Overall averages nine tasks on a 0–100 scale: the three judge scores are multiplied by 20, and the two SD-QA columns are averaged into one task.

### Comparison of TTS Teachers

Teacher comparison on **Fun-Audio-Chat-8B**, including both Qwen3-TTS and CosyVoice3.

<table>
<thead><tr><th>Metric</th><th>Base</th><th>Base + Qwen3-TTS</th><th>Base + CV3</th><th>OPD (CV3)</th><th>w/o Semantic Reward<br>(Qwen3-TTS)</th><th>w/o Semantic Reward<br>(CV3)</th></tr></thead>
<tbody>
<tr><th colspan="7" align="left">VStyle</th></tr>
<tr><th align="left">Acoustic attributes ↑</th><td align="right">3.46</td><td align="right">3.76</td><td align="right">3.50</td><td align="right">3.38</td><td align="right"><strong>3.66</strong></td><td align="right">3.55</td></tr>
<tr><th align="left">Expressive instructions ↑</th><td align="right">3.53</td><td align="right">3.85</td><td align="right">3.51</td><td align="right">3.58</td><td align="right"><strong>3.65</strong></td><td align="right">3.55</td></tr>
<tr><th align="left">Role play ↑</th><td align="right">3.42</td><td align="right">3.81</td><td align="right">3.53</td><td align="right">3.47</td><td align="right"><strong>3.70</strong></td><td align="right">3.69</td></tr>
<tr><th align="left">Empathy ↑</th><td align="right">4.86</td><td align="right">4.97</td><td align="right">4.94</td><td align="right">4.90</td><td align="right"><strong>4.91</strong></td><td align="right">4.89</td></tr>
<tr><th align="left">Overall ↑</th><td align="right">3.82</td><td align="right">4.10</td><td align="right">3.87</td><td align="right">3.83</td><td align="right"><strong>3.98</strong></td><td align="right">3.92</td></tr>
<tr><th colspan="7" align="left">EchoMind</th></tr>
<tr><th align="left">NISQA ↑</th><td align="right">4.45</td><td align="right">4.38</td><td align="right">4.62</td><td align="right">4.51</td><td align="right"><strong>4.60</strong></td><td align="right">4.50</td></tr>
<tr><th align="left">DNSMOS ↑</th><td align="right">3.38</td><td align="right">3.26</td><td align="right">3.37</td><td align="right">3.40</td><td align="right"><strong>3.43</strong></td><td align="right">3.42</td></tr>
<tr><th align="left">EmoAlign (%) ↑</th><td align="right">35.80</td><td align="right">38.70</td><td align="right">40.72</td><td align="right">34.92</td><td align="right">40.28</td><td align="right"><strong>40.81</strong></td></tr>
<tr><th align="left">VES ↑</th><td align="right">4.11</td><td align="right">4.22</td><td align="right">4.15</td><td align="right">4.15</td><td align="right"><strong>4.19</strong></td><td align="right">4.16</td></tr>
<tr><th colspan="7" align="left">Seed-TTS-Eval</th></tr>
<tr><th align="left">WER (%) ↓</th><td align="right">2.00</td><td align="right">2.21</td><td align="right">2.06</td><td align="right">2.33</td><td align="right">1.96</td><td align="right"><strong>1.89</strong></td></tr>
</tbody>
</table>

## Getting Started

| Model | Documentation |
|---|---|
| Fun-Audio-Chat-8B | [English](Code/Fun-Audio-Chat/README.md) · [中文](Code/Fun-Audio-Chat/README.zh-CN.md) |
| StepAudio2-mini | [English](Code/StepAudio2-mini/README.md) · [中文](Code/StepAudio2-mini/README.zh-CN.md) |

The guides cover environment setup, local resource paths, training, and inference. The experiments were trained on **PPU-ZW810 accelerators**.

## Citation

If you use WaveRL in your research, please cite our [paper](https://arxiv.org/abs/2612.18324).

```bibtex
@misc{liang2026waverlreinforcementlearningexpressive,
  title={WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models},
  author={Tianle Liang and Chong Deng and Yifu Chen and Shengpeng Ji and Yijun Chen and
          Jingyu Lu and Qian Chen and Xiangang Li and Xiaoda Yang and Changhao Pan and
          Yangzhuo Li and Fan Zhuo and Zhou Zhao},
  year={2026},
  eprint={2612.18324},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2612.18324},
}
```
