#!/usr/bin/env python3
"""
Generates COM3025 Term Project Report in a classic Microsoft Word academic layout
(Times New Roman / Liberation Serif, black-and-white tables, Draw.io-style flowchart,
Excel-style chart, and plain monospace code listings).
"""
import html
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_src(rel_path: str) -> str:
    return (PROJECT_DIR / rel_path).read_text(encoding="utf-8")


def code_block_html(sec_num: str, rel_path: str) -> str:
    content = read_src(rel_path)
    lines = content.splitlines()
    numbered = "\n".join(
        f'<span class="ln">{i + 1:4d}</span> {html.escape(line)}'
        for i, line in enumerate(lines)
    )
    return f"""
    <h3>{html.escape(sec_num)} {html.escape(rel_path)}</h3>
    <pre class="code-box"><code>{numbered}</code></pre>
    """


# Classic Draw.io / Visio black-and-white academic flowchart (no shadows, no neon colors)
FLOWCHART_SVG = """
<svg viewBox="0 0 700 595" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Program Flow Chart">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#000000"/>
    </marker>
  </defs>
  <style>
    .term  { fill: #ffffff; stroke: #000000; stroke-width: 1.3; }
    .proc  { fill: #ffffff; stroke: #000000; stroke-width: 1.2; }
    .asm   { fill: #f2f2f2; stroke: #000000; stroke-width: 1.2; }
    .dec   { fill: #ffffff; stroke: #000000; stroke-width: 1.2; }
    .dash  { fill: #ffffff; stroke: #000000; stroke-width: 1.1; stroke-dasharray: 4 2; }
    .t-b   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #000000; text-anchor: middle; }
    .t-r   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.8px; fill: #222222; text-anchor: middle; }
    .t-m   { font-family: 'Liberation Mono', 'Courier New', monospace; font-size: 8.8px; fill: #111111; text-anchor: middle; }
    .t-e   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.5px; font-weight: 700; fill: #000000; }
    .ln    { stroke: #000000; stroke-width: 1.15; fill: none; marker-end: url(#arr); }
  </style>

  <!-- Start -->
  <rect x="260" y="14" width="180" height="32" rx="16" class="term"/>
  <text x="350" y="34" class="t-b">Start (main.cpp)</text>
  <path d="M 350 46 L 350 72" class="ln"/>

  <!-- CLI & Load -->
  <rect x="165" y="72" width="370" height="48" class="proc"/>
  <text x="350" y="92" class="t-b">Parse CLI Mode &amp; Load Data (C++)</text>
  <text x="350" y="108" class="t-r">Modes: verify / test / bmp / bench / train &middot; Read IDX &amp; mnist_model.bin</text>

  <!-- Side: BSWAP -->
  <path d="M 535 96 L 560 96" class="ln"/>
  <rect x="560" y="74" width="128" height="44" class="asm"/>
  <text x="624" y="93" class="t-b">asm_bswap32</text>
  <text x="624" y="108" class="t-m">bswap eax</text>

  <path d="M 350 120 L 350 148" class="ln"/>

  <!-- Network Layer Loop -->
  <rect x="165" y="148" width="370" height="48" class="proc"/>
  <text x="350" y="168" class="t-b">Neural_Network::forward() / backpropagate()</text>
  <text x="350" y="184" class="t-r">MLP 784 &rarr; 128 (ReLU) &rarr; 10 (Sigmoid) &middot; Matrix ops via Neural_Matrix</text>

  <!-- Side: RDTSC -->
  <path d="M 165 172 L 140 172" class="ln"/>
  <rect x="12" y="150" width="128" height="44" class="asm"/>
  <text x="76" y="169" class="t-b">asm_rdtsc</text>
  <text x="76" y="184" class="t-m">lfence + rdtsc</text>

  <path d="M 350 196 L 350 224" class="ln"/>

  <!-- Decision -->
  <polygon points="350,224 455,258 350,292 245,258" class="dec"/>
  <text x="350" y="255" class="t-b">Backend == ASM?</text>
  <text x="350" y="270" class="t-r">(CPP / ASM)</text>

  <!-- No branch: Pure C++ -->
  <path d="M 245 258 L 118 258 L 118 328" class="ln"/>
  <text x="172" y="251" class="t-e">No (C++)</text>

  <rect x="18" y="328" width="200" height="86" class="dash"/>
  <text x="118" y="350" class="t-b">C++ Reference Loops</text>
  <text x="118" y="368" class="t-r">Scalar matrix multiply</text>
  <text x="118" y="383" class="t-r">Scalar add / sub / scale</text>
  <text x="118" y="398" class="t-r">Scalar ReLU &amp; derivative</text>

  <!-- Yes branch: x86-64 ASM -->
  <path d="M 455 258 L 482 258 L 482 312" class="ln"/>
  <text x="462" y="251" class="t-e">Yes (ASM)</text>

  <!-- ASM Group Box -->
  <rect x="255" y="312" width="433" height="156" class="asm"/>
  <text x="471" y="331" class="t-b">x86-64 AVX2/FMA3 Assembly Module (src/kernels_x86_64.S)</text>

  <!-- Sub-box 1: matmul -->
  <rect x="268" y="342" width="206" height="114" class="proc"/>
  <text x="371" y="360" class="t-b">asm_matmul_f32</text>
  <text x="371" y="378" class="t-m">N == 1 (GEMV):</text>
  <text x="371" y="392" class="t-m">4x ymm (32 floats/iter)</text>
  <text x="371" y="406" class="t-m">vfmadd231ps + hsum</text>
  <text x="371" y="424" class="t-m">N &gt; 1 (GEMM):</text>
  <text x="371" y="438" class="t-m">i-k-j vbroadcastss + FMA</text>

  <!-- Sub-box 2: ReLU -->
  <rect x="486" y="342" width="190" height="52" class="proc"/>
  <text x="581" y="360" class="t-b">asm_relu / relu_deriv</text>
  <text x="581" y="376" class="t-m">vmaxps / vcmpps + vandps</text>
  <text x="581" y="388" class="t-m">(branchless 8-wide SIMD)</text>

  <!-- Sub-box 3: Vec ops -->
  <rect x="486" y="404" width="190" height="52" class="proc"/>
  <text x="581" y="422" class="t-b">asm_vec_add / sub / scale</text>
  <text x="581" y="438" class="t-m">vaddps / vsubps / vmulps</text>
  <text x="581" y="450" class="t-m">(8-wide + tail + vzeroupper)</text>

  <!-- Rejoin -->
  <path d="M 118 414 L 118 502 L 235 502" class="ln"/>
  <path d="M 482 468 L 482 502 L 465 502" class="ln"/>

  <!-- Output -->
  <rect x="235" y="482" width="230" height="40" class="proc"/>
  <text x="350" y="499" class="t-b">Print Results &amp; Metrics</text>
  <text x="350" y="514" class="t-r">Max diff, Accuracy (%), Time, Cycles</text>

  <path d="M 350 522 L 350 548" class="ln"/>

  <!-- End -->
  <rect x="285" y="548" width="130" height="30" rx="15" class="term"/>
  <text x="350" y="567" class="t-b">End</text>
</svg>
"""

# Classic Excel-style single-color horizontal bar chart
BENCHMARK_SVG = """
<svg viewBox="0 0 680 235" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Speedup Comparison Chart">
  <style>
    .lbl   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 10px; fill: #111111; text-anchor: end; }
    .val   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 10px; font-weight: 700; fill: #111111; }
    .axis  { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9px; fill: #333333; text-anchor: middle; }
    .grid  { stroke: #d9d9d9; stroke-width: 0.9; }
    .title { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #000000; text-anchor: middle; }
  </style>

  <text x="380" y="16" class="title">Speedup Ratio (x86-64 AVX2/FMA3 Assembly vs. Pure C++ -O2)</text>

  <!-- Plot area: x=205..615 (410px for 0..11 -> 37.27 px per 1x) -->
  <line x1="205" y1="28" x2="205" y2="202" stroke="#595959" stroke-width="1"/>
  <line x1="242" y1="28" x2="242" y2="202" stroke="#888888" stroke-width="1" stroke-dasharray="3 2"/>
  <line x1="280" y1="28" x2="280" y2="202" class="grid"/>
  <line x1="354" y1="28" x2="354" y2="202" class="grid"/>
  <line x1="429" y1="28" x2="429" y2="202" class="grid"/>
  <line x1="503" y1="28" x2="503" y2="202" class="grid"/>
  <line x1="578" y1="28" x2="578" y2="202" class="grid"/>
  <line x1="205" y1="202" x2="625" y2="202" stroke="#595959" stroke-width="1"/>

  <!-- Axis ticks -->
  <text x="205" y="216" class="axis">0x</text>
  <text x="242" y="216" class="axis">1x</text>
  <text x="280" y="216" class="axis">2x</text>
  <text x="354" y="216" class="axis">4x</text>
  <text x="429" y="216" class="axis">6x</text>
  <text x="503" y="216" class="axis">8x</text>
  <text x="578" y="216" class="axis">10x</text>
  <text x="415" y="230" class="axis" style="font-style:italic;">Speedup Factor (Higher is Better)</text>

  <!-- Bars (scale = 37.27 px/x, classic Excel steel blue #4472C4) -->
  <text x="197" y="48" class="lbl">GEMM 128&times;128&times;128</text>
  <rect x="205" y="36" width="381" height="17" fill="#4472C4"/>
  <text x="592" y="48" class="val">10.21x</text>

  <text x="197" y="76" class="lbl">GEMV 128&times;784 (Layer 1)</text>
  <rect x="205" y="64" width="334" height="17" fill="#4472C4"/>
  <text x="545" y="76" class="val">8.95x</text>

  <text x="197" y="104" class="lbl">MNIST Inference (10,000 img)</text>
  <rect x="205" y="92" width="309" height="17" fill="#2F5597"/>
  <text x="520" y="104" class="val">8.28x</text>

  <text x="197" y="132" class="lbl">ReLU (100,352 floats)</text>
  <rect x="205" y="120" width="139" height="17" fill="#4472C4"/>
  <text x="350" y="132" class="val">3.72x</text>

  <text x="197" y="160" class="lbl">GEMM 128&times;1 &times; 1&times;784</text>
  <rect x="205" y="148" width="117" height="17" fill="#4472C4"/>
  <text x="328" y="160" class="val">3.15x</text>

  <text x="197" y="188" class="lbl">Train Fwd+Backprop (1k img)</text>
  <rect x="205" y="176" width="68" height="17" fill="#4472C4"/>
  <text x="279" y="188" class="val">1.82x</text>
</svg>
"""


HTML_DOC = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>COM3025 Microprocessors Term Project Report - Ibrahim Dogan (443576)</title>
<style>
  @page {{
    size: A4;
    margin: 25mm 22mm 24mm 22mm;
    @bottom-center {{
      content: counter(page);
      font-family: 'Liberation Serif', 'Times New Roman', serif;
      font-size: 10pt;
      color: #000000;
    }}
  }}
  @page :first {{
    @bottom-center {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Liberation Serif', 'Times New Roman', Times, serif;
    font-size: 11pt;
    line-height: 1.42;
    color: #000000;
    margin: 0;
  }}

  /* Classic Word Title Header */
  .title-block {{
    text-align: center;
    margin-bottom: 14px;
  }}
  .univ {{
    font-size: 12pt;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .dept {{
    font-size: 11pt;
    margin-top: 2px;
  }}
  .course {{
    font-size: 11pt;
    margin-top: 4px;
  }}
  hr.rule {{
    border: none;
    border-top: 1pt solid #000000;
    margin: 12px 0;
  }}
  h1.paper-title {{
    font-size: 15pt;
    font-weight: 700;
    line-height: 1.3;
    margin: 12px 0 10px 0;
    text-align: center;
  }}

  /* Plain Word Metadata Table (borderless) */
  table.meta {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 6px 0;
    font-size: 10.5pt;
  }}
  table.meta td {{
    border: none;
    padding: 2px 4px;
    vertical-align: top;
  }}
  table.meta td.k {{
    width: 155px;
    font-weight: 700;
  }}
  table.meta a {{
    color: #000000;
    text-decoration: underline;
  }}

  /* Section Headings (Classic Word Style) */
  h2 {{
    font-size: 12.5pt;
    font-weight: 700;
    color: #000000;
    margin: 16px 0 7px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    font-weight: 700;
    color: #000000;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul {{
    margin: 4px 0 9px 0;
    padding-left: 22px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  code {{
    font-family: 'Liberation Mono', 'Courier New', monospace;
    font-size: 9.2pt;
  }}

  /* Classic Word Grid Tables */
  table.grid {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }}
  table.grid th {{
    background: #f2f2f2;
    color: #000000;
    font-weight: 700;
    text-align: left;
    border: 0.75pt solid #444444;
    padding: 5px 7px;
  }}
  table.grid td {{
    border: 0.75pt solid #444444;
    padding: 4.5px 7px;
    vertical-align: top;
  }}
  table.grid .num {{
    text-align: right;
    white-space: nowrap;
  }}
  table.grid tr.bold-row td {{
    font-weight: 700;
    background: #f9f9f9;
  }}

  /* Figures */
  .figure {{
    margin: 10px 0 12px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure-frame {{
    border: 0.75pt solid #bfbfbf;
    padding: 8px 10px;
    background: #ffffff;
  }}
  .figcaption {{
    font-size: 9.5pt;
    margin-top: 6px;
    text-align: center;
  }}

  /* Plain Monospace Code Boxes */
  .page-break {{ page-break-before: always; }}
  pre.code-box {{
    margin: 0 0 12px 0;
    padding: 7px 9px;
    background: #fafafa;
    border: 0.75pt solid #999999;
    font-family: 'Liberation Mono', 'Courier New', monospace;
    font-size: 7.3pt;
    line-height: 1.28;
    white-space: pre-wrap;
    word-break: break-all;
    color: #000000;
  }}
  pre.code-box code {{
    font-size: inherit;
  }}
  .ln {{
    color: #666666;
    margin-right: 6px;
    user-select: none;
  }}
</style>
</head>
<body>

<div class="title-block">
  <div class="univ">KARADENIZ TECHNICAL UNIVERSITY</div>
  <div class="dept">Department of Computer Engineering</div>
  <div class="course">COM3025 &ndash; Microprocessors (2026 Fall Term Project)</div>
</div>

<hr class="rule">

<h1 class="paper-title">Hybrid Neural Network Implementation in C++ and x86-64 Assembly (AVX2/FMA)</h1>

<table class="meta">
  <tr><td class="k">Student Name:</td><td>İbrahim Doğan</td></tr>
  <tr><td class="k">Student Number:</td><td>443576</td></tr>
  <tr><td class="k">Target ISA:</td><td>x86-64 (AVX2, FMA3, System V AMD64 ABI)</td></tr>
  <tr><td class="k">Test Machine:</td><td>Intel Core i5-10300H @ 2.50 GHz, Fedora Linux (g++ -O2)</td></tr>
  <tr><td class="k">GitHub Repository:</td><td><a href="https://github.com/iibrahimddogan/Neural-Network-x86-ASM-">https://github.com/iibrahimddogan/Neural-Network-x86-ASM-</a></td></tr>
</table>

<hr class="rule">

<h2>1. Project Description</h2>
<p>
  In modern software development, writing an entire application in Assembly language is rarely practical due to portability and maintenance costs. Instead, a hybrid approach is commonly preferred: a high-level language handles program structure, file I/O, and memory management, while small, isolated Assembly routines accelerate performance-critical loops or expose hardware-specific CPU instructions.
</p>
<p>
  In this project, a Multi-Layer Perceptron (MLP) neural network written from scratch in C++17 for MNIST handwritten digit recognition (architecture: <code>784 &rarr; 128 [ReLU] &rarr; 10 [Sigmoid]</code>) is converted into a hybrid <strong>C++17 and x86-64 Assembly</strong> application. All high-level responsibilities—including the <code>Neural_Network</code> and <code>Neural_Matrix</code> classes, MNIST IDX and 28&times;28 BMP image loaders, binary weight loading/saving (<code>data/mnist_model.bin</code>), command-line modes (<code>verify</code>, <code>test</code>, <code>bmp</code>, <code>bench</code>, <code>train</code>), and accuracy evaluation—remain in C++17. The original scalar C++ loops are kept alongside the Assembly backend via a runtime switch (<code>ComputeBackend::CPP</code> / <code>ComputeBackend::ASM</code>) so both implementations can be verified and benchmarked under identical conditions.
</p>
<p>
  The computationally heavy linear algebra kernels and two hardware-specific CPU utilities are implemented in GNU Assembly (Intel syntax) in <code>src/kernels_x86_64.S</code> and called from C++ through <code>extern "C"</code> declarations in <code>src/asm_kernels.h</code>. Table 1 summarizes each Assembly routine and the x86-64 instructions used.
</p>

<table class="grid">
  <thead>
    <tr>
      <th style="width:24%;">Function</th>
      <th style="width:26%;">Instructions Used</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>asm_matmul_f32</code></td>
      <td><code>vfmadd231ps</code>, <code>vbroadcastss</code>, <code>vextractf128</code></td>
      <td>Computes <code>C = A &middot; B</code>. For matrix-vector products (<code>N == 1</code>, forward pass), uses four 256-bit YMM accumulators (32 floats per loop iteration) to hide FMA latency, followed by horizontal reduction. For general matrices (<code>N &gt; 1</code>, backprop), uses an <code>i-k-j</code> loop order with scalar broadcast and 8-wide FMA.</td>
    </tr>
    <tr>
      <td><code>asm_relu_f32</code></td>
      <td><code>vxorps</code>, <code>vmaxps</code>, <code>vmaxss</code></td>
      <td>Branchless 8-wide SIMD ReLU (<code>max(0, x)</code>) with a scalar tail loop for array lengths not divisible by 8.</td>
    </tr>
    <tr>
      <td><code>asm_relu_deriv_f32</code></td>
      <td><code>vcmpps</code>, <code>vandps</code></td>
      <td>Branchless ReLU derivative using ordered greater-than comparison mask (<code>imm8 = 14</code>) and bitwise AND.</td>
    </tr>
    <tr>
      <td><code>asm_vec_add_f32</code><br><code>asm_vec_sub_f32</code><br><code>asm_vec_scale_f32</code></td>
      <td><code>vaddps</code>, <code>vsubps</code>, <code>vbroadcastss</code>, <code>vmulps</code></td>
      <td>In-place 8-wide AVX2 vector addition, subtraction, and scalar multiplication for bias addition and SGD weight updates. All AVX2 functions end with <code>vzeroupper</code>.</td>
    </tr>
    <tr>
      <td><code>asm_bswap32</code></td>
      <td><code>bswap eax</code></td>
      <td>Single-instruction byte-order reversal for big-endian 32-bit integers in MNIST IDX headers.</td>
    </tr>
    <tr>
      <td><code>asm_rdtsc</code></td>
      <td><code>lfence</code>, <code>rdtsc</code></td>
      <td>Reads the 64-bit hardware Time Stamp Counter to measure exact CPU cycles during benchmarks.</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 1: Summary of x86-64 Assembly routines in <code>src/kernels_x86_64.S</code>.</div>

<div class="page-break"></div>
<h2>2. Flow Chart</h2>
<p>
  Figure 1 shows the overall program flow from command-line parsing and MNIST/model loading in C++ to the backend selection in <code>Neural_Matrix</code>, execution of the x86-64 AVX2/FMA3 Assembly kernels (or the C++ reference loops), and final accuracy and timing output.
</p>
<div class="figure">
  <div class="figure-frame">
    {FLOWCHART_SVG}
  </div>
  <div class="figcaption">Figure 1: Execution flow chart of the hybrid C++17 and x86-64 Assembly neural network.</div>
</div>

<div class="page-break"></div>
<h2>3. Verification and Performance Results</h2>
<p>
  The compiled binary was tested on an Intel Core i5-10300H (2.50 GHz) running Fedora Linux. The C++ files were compiled with <code>g++ -std=c++17 -O2 -Wall -Wextra</code>. Correctness was checked in two ways before measuring performance:
</p>
<ul>
  <li><strong>Unit Verification (<code>./build/nn_hybrid verify</code>):</strong> Every Assembly kernel was tested against the scalar C++ implementation on aligned and unaligned sizes (such as <code>n = 103</code>, <code>19&times;73</code>, and <code>17&times;29&times;35</code>) to verify both the SIMD loops and scalar tail loops. All 14 checks passed with maximum absolute errors between <code>0.00e+00</code> and <code>6.10e-05</code> (expected single-rounding difference of FMA on 784-term dot products).</li>
  <li><strong>MNIST Test Set Evaluation (<code>./build/nn_hybrid test</code>):</strong> Using the pre-trained model <code>data/mnist_model.bin</code> on all 10,000 unseen test images (<code>t10k-images.idx3-ubyte</code>), both Pure C++ and x86-64 Assembly produced the exact same classification accuracy of <strong>95.16%</strong> (9,516 / 10,000), with a maximum output difference of <code>2.68e-06</code>.</li>
</ul>

<table class="grid">
  <thead>
    <tr>
      <th>Benchmark Workload</th>
      <th class="num">Pure C++ (&#8209;O2)</th>
      <th class="num">x86&#8209;64 ASM</th>
      <th class="num">Speedup</th>
      <th class="num">C++ Cycles</th>
      <th class="num">ASM Cycles</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>GEMV <code>128&times;784</code> (10k iters)</td>
      <td class="num">917.47 ms</td>
      <td class="num">102.50 ms</td>
      <td class="num">8.95x</td>
      <td class="num">2,289 M</td>
      <td class="num">255 M</td>
    </tr>
    <tr>
      <td>GEMM <code>128&times;1 &times; 1&times;784</code> (10k iters)</td>
      <td class="num">951.56 ms</td>
      <td class="num">302.54 ms</td>
      <td class="num">3.15x</td>
      <td class="num">2,375 M</td>
      <td class="num">755 M</td>
    </tr>
    <tr>
      <td>GEMM <code>128&times;128&times;128</code> (200 iters)</td>
      <td class="num">366.03 ms</td>
      <td class="num">35.84 ms</td>
      <td class="num">10.21x</td>
      <td class="num">913 M</td>
      <td class="num">89 M</td>
    </tr>
    <tr>
      <td>ReLU <code>100,352</code> floats (2k iters)</td>
      <td class="num">62.63 ms</td>
      <td class="num">16.83 ms</td>
      <td class="num">3.72x</td>
      <td class="num">156 M</td>
      <td class="num">42 M</td>
    </tr>
    <tr class="bold-row">
      <td>MNIST Inference (10,000 images)</td>
      <td class="num">958.31 ms</td>
      <td class="num">115.77 ms</td>
      <td class="num">8.28x</td>
      <td class="num">2,391 M</td>
      <td class="num">288 M</td>
    </tr>
    <tr>
      <td>Training Fwd+Backprop (1k images)</td>
      <td class="num">445.41 ms</td>
      <td class="num">244.49 ms</td>
      <td class="num">1.82x</td>
      <td class="num">1,111 M</td>
      <td class="num">610 M</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 2: Execution time and CPU cycle comparison between Pure C++ (-O2) and x86-64 AVX2/FMA3 Assembly.</div>

<div class="figure" style="margin: 6px 0 8px 0;">
  <div class="figure-frame" style="padding: 5px 8px;">
    <div style="max-width: 82%; margin: 0 auto;">{BENCHMARK_SVG}</div>
  </div>
  <div class="figcaption">Figure 2: Speedup achieved by the x86-64 Assembly kernels over Pure C++ (-O2).</div>
</div>

<p>
  Compute-intensive operations such as <code>GEMV 128&times;784</code> (8.95x) and <code>GEMM 128&times;128&times;128</code> (10.21x) benefit the most because AVX2 processes 8 floats in parallel, FMA3 combines multiplication and addition in one instruction, 4-accumulator unrolling hides pipeline latency, and the <code>i-k-j</code> loop improves cache locality. Memory-bound kernels (ReLU at 3.72x and outer-product GEMM at 3.15x) are limited by cache bandwidth. End-to-end inference on 10,000 MNIST images drops from 958.31 ms to 115.77 ms (8.28x faster), while single-sample training achieves a 1.82x speedup because heap allocations and matrix transposes still execute in C++.
</p>

<div class="page-break"></div>
<h2>4. Compilation Scripts</h2>
<p>
  Three build scripts are included in the repository: a direct Bash script (<code>build.sh</code>), a GNU <code>Makefile</code>, and a <code>CMakeLists.txt</code> file. All three assemble <code>src/kernels_x86_64.S</code>, compile the C++17 source files with <code>-O2</code>, and link the final executable <code>build/nn_hybrid</code>.
</p>
{code_block_html("4.1", "build.sh")}
{code_block_html("4.2", "Makefile")}
{code_block_html("4.3", "CMakeLists.txt")}

<div class="page-break"></div>
<h2>5. Assembly Source Code</h2>
<p>
  The Assembly routines follow the Linux System V AMD64 calling convention (integer/pointer arguments in <code>rdi, rsi, rdx, rcx, r8, r9</code>; floating-point arguments in <code>xmm0&ndash;xmm7</code>; callee-saved registers <code>r12&ndash;r14</code> saved and restored) and include a non-executable stack note section.
</p>
{code_block_html("5.1", "src/asm_kernels.h")}
{code_block_html("5.2", "src/kernels_x86_64.S")}

<div class="page-break"></div>
<h2>6. High-Level C++ Source Code</h2>
{code_block_html("6.1", "src/Neural_Network.h")}
{code_block_html("6.2", "src/Neural_Network.cpp")}
{code_block_html("6.3", "src/main.cpp")}

</body>
</html>
"""

html_path = REPORT_DIR / "report.html"
html_path.write_text(HTML_DOC, encoding="utf-8")
print(f"Wrote {html_path} ({html_path.stat().st_size} bytes)")

MD_DOC = f"""# COM3025 – Microprocessors Term Project Report

**Hybrid Neural Network Implementation in C++ and x86-64 Assembly (AVX2/FMA)**

- **University:** Karadeniz Technical University – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall)
- **Student Name:** İbrahim Doğan
- **Student Number:** 443576
- **Target ISA:** x86-64 (AVX2, FMA3, System V AMD64 ABI)
- **Test Machine:** Intel Core i5-10300H @ 2.50 GHz, Fedora Linux (`g++ -O2`)
- **GitHub Repository:** https://github.com/iibrahimddogan/Neural-Network-x86-ASM-

---

## 1. Project Description

In this project, a Multi-Layer Perceptron (`784 -> 128 [ReLU] -> 10 [Sigmoid]`) for MNIST handwritten digit classification is implemented as a hybrid **C++17 and x86-64 Assembly** program:

- **High-Level Layer (C++17):** `Neural_Network` and `Neural_Matrix` classes, MNIST IDX and 28×28 BMP image loaders, binary model serialization (`data/mnist_model.bin`), CLI (`verify`, `test`, `bmp`, `bench`, `train`), and runtime backend dispatch (`ComputeBackend::CPP` / `ComputeBackend::ASM`).
- **Low-Level Module (`src/kernels_x86_64.S`):** Hand-tuned x86-64 AVX2/FMA3 routines linked via `extern "C"` (`src/asm_kernels.h`):
  - `asm_matmul_f32`: 4-accumulator unrolled AVX2/FMA3 GEMV (`N == 1`, 32 floats/iter) + cache-friendly `i-k-j` GEMM (`N > 1`).
  - `asm_relu_f32` / `asm_relu_deriv_f32`: Branchless 8-wide SIMD ReLU (`vmaxps`) and ReLU derivative (`vcmpps` + `vandps`).
  - `asm_vec_add_f32` / `asm_vec_sub_f32` / `asm_vec_scale_f32`: 8-wide AVX2 vector arithmetic (`vaddps`, `vsubps`, `vbroadcastss` + `vmulps`).
  - `asm_bswap32`: Single-instruction hardware `bswap` for big-endian IDX headers.
  - `asm_rdtsc`: Serialized hardware CPU cycle counter (`lfence + rdtsc`).

---

## 2. Flow Chart

```mermaid
flowchart TD
    S([Start: main.cpp]) --> CLI["Parse CLI Mode & Load Data (C++)<br/>IDX & mnist_model.bin"]
    CLI -->|IDX Header| BSWAP["asm_bswap32 (bswap eax)"]
    CLI --> NN["Neural_Network::forward() / backpropagate()<br/>MLP 784 -> 128 (ReLU) -> 10 (Sigmoid)"]
    NN -->|Timing| RDTSC["asm_rdtsc (lfence + rdtsc)"]
    NN --> DEC{{"Backend == ASM?"}}
    DEC -->|No - C++| CPP["C++ Reference Loops"]
    DEC -->|Yes - ASM| ASM["x86-64 Assembly Module (kernels_x86_64.S)<br/>asm_matmul_f32 · asm_relu/deriv_f32 · asm_vec_add/sub/scale_f32"]
    CPP --> OUT["Print Results & Metrics (Max diff, Accuracy, Time, Cycles)"]
    ASM --> OUT
    OUT --> E([End])
```

---

## 3. Verification and Performance Results

Tested on **Intel Core i5-10300H @ 2.50 GHz** (`g++ -std=c++17 -O2 -Wall -Wextra`):

- **Unit Verification (`./build/nn_hybrid verify`):** 14 / 14 PASS (`max_diff` between `0.00e+00` and `6.10e-05`)
- **MNIST 10,000 Unseen Test Accuracy (`t10k`):** **95.16%** (`9516/10000`) on both backends, max output difference **`2.68e-06`**

| Benchmark Workload | Pure C++ (`-O2`) | x86-64 ASM | Speedup | C++ Cycles | ASM Cycles |
|---|---:|---:|---:|---:|---:|
| GEMV `128×784` (10,000 iters) | 917.47 ms | 102.50 ms | 8.95x | 2,289 M | 255 M |
| GEMM `128×1 × 1×784` (10,000 iters) | 951.56 ms | 302.54 ms | 3.15x | 2,375 M | 755 M |
| GEMM `128×128×128` (200 iters) | 366.03 ms | 35.84 ms | 10.21x | 913 M | 89 M |
| ReLU `100,352` floats (2,000 iters) | 62.63 ms | 16.83 ms | 3.72x | 156 M | 42 M |
| **MNIST Inference (10,000 images)** | **958.31 ms** | **115.77 ms** | **8.28x** | **2,391 M** | **288 M** |
| Train Fwd+Backprop (1,000 images) | 445.41 ms | 244.49 ms | 1.82x | 1,111 M | 610 M |

---

## 4. Compilation Scripts

### 4.1 `build.sh`
```bash
{read_src("build.sh").rstrip()}
```

### 4.2 `Makefile`
```makefile
{read_src("Makefile").rstrip()}
```

### 4.3 `CMakeLists.txt`
```cmake
{read_src("CMakeLists.txt").rstrip()}
```

---

## 5. Assembly Source Code

### 5.1 `src/asm_kernels.h`
```cpp
{read_src("src/asm_kernels.h").rstrip()}
```

### 5.2 `src/kernels_x86_64.S`
```asm
{read_src("src/kernels_x86_64.S").rstrip()}
```

---

## 6. High-Level C++ Source Code

### 6.1 `src/Neural_Network.h`
```cpp
{read_src("src/Neural_Network.h").rstrip()}
```

### 6.2 `src/Neural_Network.cpp`
```cpp
{read_src("src/Neural_Network.cpp").rstrip()}
```

### 6.3 `src/main.cpp`
```cpp
{read_src("src/main.cpp").rstrip()}
```
"""

md_path = REPORT_DIR / "REPORT.md"
md_path.write_text(MD_DOC, encoding="utf-8")
print(f"Wrote {md_path} ({md_path.stat().st_size} bytes)")
