#!/usr/bin/env python3
"""
Generates COM3025 Term Project Report in a classic Microsoft Word academic layout
(Times New Roman / Liberation Serif, black-and-white grid tables, Draw.io-style
monochrome flowchart, Excel-style bar chart, and plain monospace code listings).

Covers BOTH editions in the repository:
  1. Portable Edition: C++17 + x86-64 AVX2/FMA3 (Intel Core i5-10300H & portable x86-64)
  2. Zen 5 Edition:    C++26 + Native 512-bit AVX-512/FMA3/BMI2 (AMD Ryzen 9 9950X3D)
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


# Classic Draw.io / Visio black-and-white academic flowchart (Dual-Target Hybrid Architecture)
FLOWCHART_SVG = """
<svg viewBox="0 0 720 635" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Dual-Target Hybrid Program Flow Chart">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#000000"/>
    </marker>
  </defs>
  <style>
    .term  { fill: #ffffff; stroke: #000000; stroke-width: 1.3; }
    .proc  { fill: #ffffff; stroke: #000000; stroke-width: 1.2; }
    .asm   { fill: #f2f2f2; stroke: #000000; stroke-width: 1.2; }
    .asm2  { fill: #e8e8e8; stroke: #000000; stroke-width: 1.3; }
    .dec   { fill: #ffffff; stroke: #000000; stroke-width: 1.2; }
    .dash  { fill: #ffffff; stroke: #000000; stroke-width: 1.1; stroke-dasharray: 4 2; }
    .t-b   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 10.6px; font-weight: 700; fill: #000000; text-anchor: middle; }
    .t-r   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.4px; fill: #222222; text-anchor: middle; }
    .t-m   { font-family: 'Liberation Mono', 'Courier New', monospace; font-size: 8.5px; fill: #111111; text-anchor: middle; }
    .t-e   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.2px; font-weight: 700; fill: #000000; }
    .ln    { stroke: #000000; stroke-width: 1.15; fill: none; marker-end: url(#arr); }
  </style>

  <!-- Start -->
  <rect x="265" y="10" width="190" height="30" rx="15" class="term"/>
  <text x="360" y="29" class="t-b">Start (CLI: nn_hybrid / nn_zen5)</text>
  <path d="M 360 40 L 360 64" class="ln"/>

  <!-- CLI & Load -->
  <rect x="170" y="64" width="380" height="46" class="proc"/>
  <text x="360" y="83" class="t-b">Parse CLI Mode &amp; Load Shared Dataset / Model (C++17 / C++26)</text>
  <text x="360" y="99" class="t-r">Modes: verify / test [--mt] / bmp / bench / train &middot; Shared data/mnist_model.bin</text>

  <!-- Side right: BSWAP -->
  <path d="M 550 87 L 575 87" class="ln"/>
  <rect x="575" y="66" width="134" height="42" class="asm"/>
  <text x="642" y="84" class="t-b">asm_bswap32</text>
  <text x="642" y="99" class="t-m">bswap eax (IDX)</text>

  <!-- Side left: CPUID + RDTSC/RDTSCP -->
  <path d="M 170 87 L 145 87" class="ln"/>
  <rect x="10" y="66" width="135" height="42" class="asm"/>
  <text x="77" y="84" class="t-b">CPUID &amp; RDTSCP</text>
  <text x="77" y="99" class="t-m">cpuid+xgetbv / rdtscp</text>

  <path d="M 360 110 L 360 136" class="ln"/>

  <!-- Neural Network Dispatch -->
  <rect x="160" y="136" width="400" height="46" class="proc"/>
  <text x="360" y="155" class="t-b">Neural_Network: forward() / backpropagate() / predict_batch_gemm()</text>
  <text x="360" y="171" class="t-r">MLP 784 &rarr; 128 (ReLU) &rarr; 10 (Sigmoid) &middot; 64B-Aligned Scratch Buffers &amp; std::jthread</text>

  <path d="M 360 182 L 360 208" class="ln"/>

  <!-- Decision -->
  <polygon points="360,208 478,242 360,276 242,242" class="dec"/>
  <text x="360" y="239" class="t-b">Compute Backend?</text>
  <text x="360" y="254" class="t-r">(CPP / AVX2 / AVX-512)</text>

  <!-- Left branch: C++ Reference -->
  <path d="M 242 242 L 95 242 L 95 314" class="ln"/>
  <text x="155" y="235" class="t-e">CPP Baseline</text>

  <rect x="12" y="314" width="166" height="176" class="dash"/>
  <text x="95" y="336" class="t-b">High-Level C++</text>
  <text x="95" y="352" class="t-r">Reference Loops</text>
  <text x="95" y="374" class="t-m">Edition 1: C++17 -O2</text>
  <text x="95" y="390" class="t-m">Edition 2: C++26 -O3</text>
  <text x="95" y="404" class="t-m">(-march=znver5 mdspan)</text>
  <text x="95" y="428" class="t-r">Used for golden</text>
  <text x="95" y="443" class="t-r">accuracy verification</text>
  <text x="95" y="458" class="t-r">&amp; speedup baseline</text>

  <!-- Center branch: Portable AVX2 (Edition 1) -->
  <path d="M 360 276 L 360 314" class="ln"/>
  <text x="366" y="298" class="t-e">Edition 1: AVX2</text>

  <rect x="190" y="314" width="234" height="176" class="asm"/>
  <text x="307" y="333" class="t-b">Portable x86-64 AVX2/FMA3</text>
  <text x="307" y="347" class="t-m">src/kernels_x86_64.S (256-bit)</text>

  <rect x="200" y="357" width="214" height="44" class="proc"/>
  <text x="307" y="373" class="t-b">asm_matmul_f32 (8-wide YMM)</text>
  <text x="307" y="389" class="t-m">GEMV 4x ymm (32f) &middot; GEMM i-k-j</text>

  <rect x="200" y="407" width="214" height="36" class="proc"/>
  <text x="307" y="423" class="t-b">asm_relu / relu_deriv_f32</text>
  <text x="307" y="436" class="t-m">vmaxps / vcmpps+vandps + tail</text>

  <rect x="200" y="449" width="214" height="33" class="proc"/>
  <text x="307" y="464" class="t-b">asm_vec_add / sub / scale_f32</text>
  <text x="307" y="476" class="t-m">vaddps / vsubps / vmulps</text>

  <!-- Right branch: Zen 5 AVX-512 (Edition 2) -->
  <path d="M 478 242 L 572 242 L 572 314" class="ln"/>
  <text x="530" y="235" class="t-e">Edition 2: Zen 5 AVX-512</text>

  <rect x="436" y="314" width="272" height="176" class="asm2"/>
  <text x="572" y="333" class="t-b">Zen 5 Native 512-bit AVX-512</text>
  <text x="572" y="347" class="t-m">zen5_avx512/...avx512.S (16-wide ZMM)</text>

  <rect x="446" y="357" width="252" height="44" class="proc"/>
  <text x="572" y="373" class="t-b">asm_matmul_avx512_f32</text>
  <text x="572" y="389" class="t-m">4-row GEMV &middot; K=1 Outer &middot; 4x32 GEMM</text>

  <rect x="446" y="407" width="252" height="36" class="proc"/>
  <text x="572" y="423" class="t-b">Fused Backprop &amp; Batch Kernels</text>
  <text x="572" y="436" class="t-m">gemv_t &middot; fused_sgd_outer &middot; bias_relu</text>

  <rect x="446" y="449" width="252" height="33" class="proc"/>
  <text x="572" y="464" class="t-b">Opmask (k1/k2) Vec, ReLU &amp; 8x8 Transp</text>
  <text x="572" y="476" class="t-m">bzhi+kmovw &middot; {k2}{z} zero-masking</text>

  <!-- Rejoin -->
  <path d="M 95 490 L 95 538 L 225 538" class="ln"/>
  <path d="M 307 490 L 307 518" class="ln"/>
  <path d="M 572 490 L 572 538 L 495 538" class="ln"/>

  <!-- Output -->
  <rect x="225" y="518" width="270" height="42" class="proc"/>
  <text x="360" y="536" class="t-b">Verify &amp; Print Metrics (std::println)</text>
  <text x="360" y="551" class="t-r">Max diff &le; 2.68e-6 &middot; Accuracy 95.16% &middot; ms &amp; Cycles</text>

  <path d="M 360 560 L 360 588" class="ln"/>

  <!-- End -->
  <rect x="295" y="588" width="130" height="30" rx="15" class="term"/>
  <text x="360" y="607" class="t-b">End</text>
</svg>
"""

# Classic Excel-style grouped horizontal bar chart comparing AVX2 (Edition 1) vs Zen 5 AVX-512 (Edition 2)
BENCHMARK_SVG = """
<svg viewBox="0 0 690 315" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Speedup Comparison Chart">
  <style>
    .lbl   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.8px; fill: #111111; text-anchor: end; }
    .val   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.2px; font-weight: 700; fill: #111111; }
    .axis  { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9px; fill: #333333; text-anchor: middle; }
    .grid  { stroke: #d9d9d9; stroke-width: 0.9; }
    .title { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 10.8px; font-weight: 700; fill: #000000; text-anchor: middle; }
    .leg   { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9.2px; fill: #111111; }
  </style>

  <text x="395" y="16" class="title">Single-Thread Speedup Over C++ Baseline: Portable AVX2 (i5-10300H) vs. Zen 5 AVX-512 (9950X3D)</text>

  <!-- Legend -->
  <rect x="210" y="25" width="11" height="9" fill="#8FAADC"/>
  <text x="226" y="33" class="leg">Edition 1: AVX2 vs. C++17 (-O2) on i5-10300H</text>
  <rect x="445" y="25" width="11" height="9" fill="#2F5597"/>
  <text x="461" y="33" class="leg">Edition 2: Zen 5 AVX-512 vs. C++26 (-O3 -march=znver5)</text>

  <!-- Plot area: x=210..630 (420px for 0..42x -> 10.0 px per 1x) -->
  <line x1="210" y1="45" x2="210" y2="278" stroke="#595959" stroke-width="1"/>
  <line x1="260" y1="45" x2="260" y2="278" class="grid"/>
  <line x1="310" y1="45" x2="310" y2="278" class="grid"/>
  <line x1="360" y1="45" x2="360" y2="278" class="grid"/>
  <line x1="410" y1="45" x2="410" y2="278" class="grid"/>
  <line x1="460" y1="45" x2="460" y2="278" class="grid"/>
  <line x1="510" y1="45" x2="510" y2="278" class="grid"/>
  <line x1="560" y1="45" x2="560" y2="278" class="grid"/>
  <line x1="610" y1="45" x2="610" y2="278" class="grid"/>
  <line x1="210" y1="278" x2="640" y2="278" stroke="#595959" stroke-width="1"/>

  <!-- Axis ticks -->
  <text x="210" y="292" class="axis">0x</text>
  <text x="260" y="292" class="axis">5x</text>
  <text x="310" y="292" class="axis">10x</text>
  <text x="360" y="292" class="axis">15x</text>
  <text x="410" y="292" class="axis">20x</text>
  <text x="460" y="292" class="axis">25x</text>
  <text x="510" y="292" class="axis">30x</text>
  <text x="560" y="292" class="axis">35x</text>
  <text x="610" y="292" class="axis">40x</text>
  <text x="425" y="307" class="axis" style="font-style:italic;">Single-Thread Speedup Factor (Higher is Better)</text>

  <!-- Row 1: GEMM 128x128x128 -->
  <text x="202" y="67" class="lbl">GEMM 128&times;128&times;128</text>
  <rect x="210" y="51" width="102" height="12" fill="#8FAADC"/>
  <text x="317" y="61" class="val">10.21x</text>
  <rect x="210" y="65" width="375" height="12" fill="#2F5597"/>
  <text x="590" y="75" class="val">37.53x</text>

  <!-- Row 2: MNIST Batch-32 GEMM (1T) vs Edition 1 Single-Img -->
  <text x="202" y="105" class="lbl">MNIST 10k Best (1T)*</text>
  <rect x="210" y="89" width="83" height="12" fill="#8FAADC"/>
  <text x="298" y="99" class="val">8.28x (1-img)</text>
  <rect x="210" y="103" width="370" height="12" fill="#2F5597"/>
  <text x="585" y="113" class="val">37.03x</text>

  <!-- Row 3: Outer Product 128x1 * 1x784 -->
  <text x="202" y="143" class="lbl">Outer 128&times;1 &times; 1&times;784</text>
  <rect x="210" y="127" width="32" height="12" fill="#8FAADC"/>
  <text x="247" y="137" class="val">3.15x</text>
  <rect x="210" y="141" width="187" height="12" fill="#2F5597"/>
  <text x="402" y="151" class="val">18.66x</text>

  <!-- Row 4: Train Fwd+Backprop (1k) -->
  <text x="202" y="181" class="lbl">Train Fwd+Backprop (1k)</text>
  <rect x="210" y="165" width="18" height="12" fill="#8FAADC"/>
  <text x="233" y="175" class="val">1.82x</text>
  <rect x="210" y="179" width="172" height="12" fill="#2F5597"/>
  <text x="387" y="189" class="val">17.24x</text>

  <!-- Row 5: GEMV 128x784 -->
  <text x="202" y="219" class="lbl">GEMV 128&times;784 (Layer 1)</text>
  <rect x="210" y="203" width="90" height="12" fill="#8FAADC"/>
  <text x="305" y="213" class="val">8.95x</text>
  <rect x="210" y="217" width="149" height="12" fill="#2F5597"/>
  <text x="364" y="227" class="val">14.91x</text>

  <!-- Row 6: Single-Image MNIST Inference (1T) -->
  <text x="202" y="257" class="lbl">MNIST 10k Single-Img (1T)</text>
  <rect x="210" y="241" width="83" height="12" fill="#8FAADC"/>
  <text x="298" y="251" class="val">8.28x</text>
  <rect x="210" y="255" width="137" height="12" fill="#2F5597"/>
  <text x="352" y="265" class="val">13.73x</text>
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
    margin: 24mm 20mm 23mm 20mm;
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
    font-size: 10.8pt;
    line-height: 1.40;
    color: #000000;
    margin: 0;
  }}

  /* Classic Word Title Header */
  .title-block {{
    text-align: center;
    margin-bottom: 12px;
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
    margin: 10px 0;
  }}
  h1.paper-title {{
    font-size: 14.5pt;
    font-weight: 700;
    line-height: 1.3;
    margin: 10px 0 8px 0;
    text-align: center;
  }}

  /* Plain Word Metadata Table (borderless) */
  table.meta {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 4px 0;
    font-size: 10pt;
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
    font-size: 12.2pt;
    font-weight: 700;
    color: #000000;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.8pt;
    font-weight: 700;
    color: #000000;
    margin: 11px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7px 0;
    text-align: justify;
  }}
  ul {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  code {{
    font-family: 'Liberation Mono', 'Courier New', monospace;
    font-size: 9pt;
  }}

  /* Classic Word Grid Tables */
  table.grid {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 9.1pt;
    page-break-inside: avoid;
  }}
  table.grid th {{
    background: #f2f2f2;
    color: #000000;
    font-weight: 700;
    text-align: left;
    border: 0.75pt solid #444444;
    padding: 4.5px 6px;
  }}
  table.grid td {{
    border: 0.75pt solid #444444;
    padding: 4px 6px;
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
    margin: 8px 0 10px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure-frame {{
    border: 0.75pt solid #bfbfbf;
    padding: 6px 8px;
    background: #ffffff;
  }}
  .figcaption {{
    font-size: 9.3pt;
    margin-top: 5px;
    text-align: center;
  }}

  /* Plain Monospace Code Boxes */
  .page-break {{ page-break-before: always; }}
  pre.code-box {{
    margin: 0 0 11px 0;
    padding: 6px 8px;
    background: #fafafa;
    border: 0.75pt solid #999999;
    font-family: 'Liberation Mono', 'Courier New', monospace;
    font-size: 7.1pt;
    line-height: 1.26;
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

<h1 class="paper-title">Hybrid Neural Network Implementation in C++ and x86-64 Assembly:<br>Portable AVX2/FMA3 and AMD Zen 5 AVX-512 Editions</h1>

<table class="meta">
  <tr><td class="k">Student Name:</td><td>İbrahim Doğan</td></tr>
  <tr><td class="k">Student Number:</td><td>443576</td></tr>
  <tr><td class="k">Target ISAs:</td><td>x86-64 AVX2/FMA3 (256-bit, System V ABI) &amp; x86-64 AVX-512F/DQ/BW/VL + BMI2 (512-bit, Zen 5)</td></tr>
  <tr><td class="k">Test Machine 1:</td><td>Intel Core i5-10300H @ 2.50 GHz (Comet Lake, 4C/8T, AVX2/FMA3), Fedora Linux, <code>g++ -std=c++17 -O2</code></td></tr>
  <tr><td class="k">Test Machine 2:</td><td>AMD Ryzen 9 9950X3D @ 5.75 GHz (Zen 5, 16C/32T, 128 MiB L3, Native 512-bit AVX-512), Fedora Linux, <code>g++ 16.2.1 -std=c++26 -O3 -march=znver5</code></td></tr>
  <tr><td class="k">GitHub Repository:</td><td><a href="https://github.com/iibrahimddogan/Neural-Network-x86-ASM-">https://github.com/iibrahimddogan/Neural-Network-x86-ASM-</a></td></tr>
</table>

<hr class="rule">

<h2>1. Project Description</h2>
<p>
  In modern systems engineering, writing an entire application in Assembly is impractical due to maintenance and portability costs. Real-world high-performance software—such as operating system kernels, cryptographic libraries, and deep learning inference engines—adopts a <strong>hybrid architecture</strong>: a high-level language manages program structure, memory layout, and file I/O, while hand-tuned Assembly modules accelerate isolated compute hotspots and expose hardware-specific CPU instructions.
</p>
<p>
  This project implements a Multi-Layer Perceptron (MLP) neural network from scratch for MNIST handwritten digit classification (topology: <code>784 &rarr; 128 [ReLU] &rarr; 10 [Sigmoid]</code>) in a single repository containing <strong>two complete, target-optimized hybrid editions</strong> sharing the same binary weights (<code>data/mnist_model.bin</code>) and official 10,000-image MNIST test set (<code>data/t10k-images.idx3-ubyte</code>):
</p>
<ul>
  <li><strong>Edition 1 &ndash; Portable x86-64 AVX2/FMA3 Edition (<code>src/</code>, C++17 + 256-bit AVX2):</strong> Targets broadly available x86-64 CPUs such as Intel Core i5-10300H (Comet Lake) and CI runners. Uses 16 <code>ymm</code> registers (8 single-precision floats per vector) with scalar tail loops, keeping the original C++17 reference loops alongside the Assembly backend via <code>ComputeBackend::CPP</code> / <code>ComputeBackend::ASM</code>.</li>
  <li><strong>Edition 2 &ndash; AMD Zen 5 Fully Optimized Edition (<code>zen5_avx512/</code>, C++26 + Native 512-bit AVX-512):</strong> Engineered specifically for the AMD Ryzen 9 9950X3D (Zen 5) microarchitecture. Uses the latest <strong>ISO C++26</strong> standard (<code>std::print</code>, <code>std::span</code>, <code>std::mdspan</code>, <code>std::expected</code>, <code>std::jthread</code>, 64-byte cache-line/ZMM aligned zero-allocation scratch buffers) paired with native 512-bit AVX-512 Assembly (32 <code>zmm</code> registers, 16 floats/vector, <code>k1</code>/<code>k2</code> opmask registers with BMI2 <code>bzhi</code> for branchless fault-suppressed tails), fused backpropagation kernels, a 4&times;32 register-blocked GEMM micro-kernel, and 32-thread Batched GEMM inference. It also links the Edition 1 AVX2 module to provide a direct three-way comparison (<code>C++26 -O3 -march=znver5</code> vs. <code>256-bit AVX2</code> vs. <code>512-bit Zen 5 AVX-512</code>) on the same silicon.</li>
</ul>

<table class="grid">
  <thead>
    <tr>
      <th style="width:24%;">Edition 1 Routine (AVX2)</th>
      <th style="width:27%;">Key Instructions</th>
      <th>Role &amp; Optimization Strategy (<code>src/kernels_x86_64.S</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>asm_matmul_f32</code></td>
      <td><code>vfmadd231ps</code>, <code>vbroadcastss</code>, <code>vextractf128</code></td>
      <td>Dual path: 4-accumulator unrolled GEMV (<code>N == 1</code>, 32 floats/iter) with horizontal sum; cache-friendly <code>i-k-j</code> GEMM (<code>N &gt; 1</code>) using 8-wide FMA.</td>
    </tr>
    <tr>
      <td><code>asm_relu_f32</code><br><code>asm_relu_deriv_f32</code></td>
      <td><code>vxorps</code>, <code>vmaxps</code>, <code>vcmpps</code>, <code>vandps</code></td>
      <td>Branchless 8-wide SIMD ReLU and masked ReLU derivative with scalar tail loops.</td>
    </tr>
    <tr>
      <td><code>asm_vec_add / sub / scale_f32</code></td>
      <td><code>vaddps</code>, <code>vsubps</code>, <code>vmulps</code></td>
      <td>In-place 8-wide vector arithmetic for bias addition and SGD updates; all AVX2 functions finish with <code>vzeroupper</code>.</td>
    </tr>
    <tr>
      <td><code>asm_bswap32</code>, <code>asm_rdtsc</code></td>
      <td><code>bswap eax</code>, <code>lfence</code>, <code>rdtsc</code></td>
      <td>Hardware big-endian to little-endian IDX header conversion and serialized 64-bit CPU cycle counter.</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 1: Portable Edition 1 x86-64 AVX2/FMA3 Assembly routines (<code>src/kernels_x86_64.S</code>).</div>

<table class="grid">
  <thead>
    <tr>
      <th style="width:27%;">Edition 2 Routine (Zen 5)</th>
      <th style="width:27%;">Key Instructions</th>
      <th>Role &amp; Zen 5 Strategy (<code>zen5_avx512/src/kernels_x86_64_avx512.S</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>asm_matmul_avx512_f32</code></td>
      <td><code>vfmadd231ps zmm</code>, <code>vbroadcastss</code>, <code>bzhi</code>, <code>kmovw</code></td>
      <td>Three specialized fast paths: (1) 4-row register-blocked GEMV (256 FLOPs/iter, 4-way parallel SIMD hsum), (2) single-pass 4-row Outer Product (<code>K == 1</code>, no zeroing/RMW), (3) 4&times;32 ZMM register-blocked GEMM (8 ZMM accumulators, zero pre-zeroing).</td>
    </tr>
    <tr>
      <td><code>asm_gemv_t_avx512_f32</code></td>
      <td><code>vbroadcastss</code>, <code>vfmadd231ps</code></td>
      <td>Computes <code>y = W<sup>T</sup>x</code> directly in-place with 64-wide ZMM output tiling, completely eliminating matrix transposition during backpropagation.</td>
    </tr>
    <tr>
      <td><code>asm_fused_sgd_outer_avx512_f32</code></td>
      <td><code>vmulss</code>, <code>vbroadcastss</code>, <code>vfmadd231ps</code></td>
      <td>Single-pass fused weight update <code>W += (-lr &middot; grad) &middot; act<sup>T</sup></code> across 4 rows simultaneously; removes delta allocation, scaling, and subtraction passes.</td>
    </tr>
    <tr>
      <td><code>asm_add_bias_relu_batch_avx512_f32</code></td>
      <td><code>vbroadcastss</code>, <code>vaddps</code>, <code>vmaxps</code></td>
      <td>Fused batched bias addition and branchless 16-wide ReLU for <code>B = 32</code> GEMM inference tiles with <code>k1</code> masked tail.</td>
    </tr>
    <tr>
      <td><code>asm_relu_avx512_f32</code><br><code>asm_relu_deriv_avx512_f32</code></td>
      <td><code>vmaxps</code>, <code>vcmpps k2</code>, <code>vmovups zmm{{k2}}{{z}}</code></td>
      <td>2&times;-unrolled 32-float ReLU and opmask zero-masking ReLU derivative (no bitwise AND or scalar tail loops).</td>
    </tr>
    <tr>
      <td><code>asm_vec_add / sub / scale / axpy</code></td>
      <td><code>vaddps</code>, <code>vsubps</code>, <code>vmulps</code>, <code>vfmadd231ps</code></td>
      <td>16-wide AVX-512 vector ops with BMI2 <code>bzhi</code> + <code>k1</code> masked tails; <code>axpy</code> fuses bias SGD update in one pass.</td>
    </tr>
    <tr>
      <td><code>asm_transpose_avx512_f32</code></td>
      <td><code>vunpcklps</code>, <code>vshufps</code>, <code>vperm2f128</code></td>
      <td>Cache-friendly 8&times;8 in-register SIMD block transpose used both for standalone benchmarks and batch input packing.</td>
    </tr>
    <tr>
      <td><code>asm_has_avx512</code>, <code>asm_bswap32_zen5</code>, <code>asm_rdtscp</code></td>
      <td><code>cpuid</code>, <code>xgetbv</code>, <code>bswap</code>, <code>rdtscp</code></td>
      <td>Runtime hardware verification of OSXSAVE/ZMM/AVX-512/BMI2, byte-swap, and Zen 5 hardware-serialized timestamp counter.</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 2: Zen 5 Edition 2 native 512-bit AVX-512 Assembly routines (<code>zen5_avx512/src/kernels_x86_64_avx512.S</code>).</div>

<div class="page-break"></div>
<h2>2. Flow Chart</h2>
<p>
  Figure 1 illustrates the unified dual-target execution flow across both editions in the repository: command-line parsing and shared MNIST/model loading (assisted by <code>asm_bswap32</code> and runtime <code>CPUID+XGETBV</code> feature detection), neural network execution, backend dispatch across C++, Portable AVX2 (256-bit), and Zen 5 AVX-512 (512-bit) Assembly modules, and final verification and metric reporting.
</p>
<div class="figure">
  <div class="figure-frame">
    {FLOWCHART_SVG}
  </div>
  <div class="figcaption">Figure 1: Unified execution flow chart of the Portable AVX2 (Edition 1) and AMD Zen 5 AVX-512 (Edition 2) hybrid architectures.</div>
</div>

<div class="page-break"></div>
<h2>3. Verification and Cross-Architecture Performance Results</h2>
<p>
  Both editions were rigorously verified for numerical equivalence before benchmarking:
</p>
<ul>
  <li><strong>Edition 1 Verification (<code>./build/nn_hybrid verify</code>):</strong> All <strong>14/14</strong> kernel tests passed on both Intel Core i5-10300H and AMD Ryzen 9 9950X3D with maximum absolute differences between <code>0.00e+00</code> and <code>6.10e-05</code>.</li>
  <li><strong>Edition 2 Verification (<code>./zen5_avx512/build/nn_zen5 verify</code>):</strong> All <strong>34/34</strong> tests passed—including CPUID/XGETBV detection, odd/unaligned masked tails (<code>n = 1..784</code>), zero-size early-return safety, 4-row GEMV, K=1 outer product, 4&times;32 GEMM, transposed GEMV, fused SGD update, 8&times;8 transpose (including <code>rows/cols &lt; 8</code>), batched bias+ReLU, multi-thread Batch-32 GEMM equivalence, and end-to-end fused backpropagation weight equivalence (<code>max_diff = 5.96e-08</code>).</li>
  <li><strong>MNIST 10,000 Unseen Test Accuracy:</strong> Every backend across both CPUs and both editions (single-image GEMV and Batch-32 GEMM, single-thread and 32-thread) achieved the exact same <strong>95.16%</strong> accuracy (<code>9,516 / 10,000</code>), with a maximum output activation difference of <code>2.38e-06</code> (AVX-512) and <code>2.68e-06</code> (AVX2).</li>
</ul>

<h3>3.1 Edition 1 (Portable C++17 + AVX2) Across Two x86-64 CPUs</h3>
<table class="grid">
  <thead>
    <tr>
      <th>Benchmark Workload (Edition 1, <code>-O2</code>)</th>
      <th class="num">i5-10300H C++</th>
      <th class="num">i5-10300H AVX2</th>
      <th class="num">i5 Speedup</th>
      <th class="num">9950X3D C++</th>
      <th class="num">9950X3D AVX2</th>
      <th class="num">9950X3D Spd.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>GEMV <code>128&times;784</code> (10k iters)</td>
      <td class="num">917.47 ms</td>
      <td class="num">102.50 ms</td>
      <td class="num">8.95x</td>
      <td class="num">339.36 ms</td>
      <td class="num">29.07 ms</td>
      <td class="num">11.68x</td>
    </tr>
    <tr>
      <td>GEMM <code>128&times;1 &times; 1&times;784</code> (10k iters)</td>
      <td class="num">951.56 ms</td>
      <td class="num">302.54 ms</td>
      <td class="num">3.15x</td>
      <td class="num">370.30 ms</td>
      <td class="num">77.84 ms</td>
      <td class="num">4.76x</td>
    </tr>
    <tr>
      <td>GEMM <code>128&times;128&times;128</code> (200 iters)</td>
      <td class="num">366.03 ms</td>
      <td class="num">35.84 ms</td>
      <td class="num">10.21x</td>
      <td class="num">136.15 ms</td>
      <td class="num">19.00 ms</td>
      <td class="num">7.17x</td>
    </tr>
    <tr>
      <td>ReLU <code>100,352</code> floats (2k iters)</td>
      <td class="num">62.63 ms</td>
      <td class="num">16.83 ms</td>
      <td class="num">3.72x</td>
      <td class="num">36.77 ms</td>
      <td class="num">6.17 ms</td>
      <td class="num">5.96x</td>
    </tr>
    <tr class="bold-row">
      <td>MNIST Inference (10,000 images)</td>
      <td class="num">958.31 ms</td>
      <td class="num">115.77 ms</td>
      <td class="num">8.28x</td>
      <td class="num">346.24 ms</td>
      <td class="num">36.91 ms</td>
      <td class="num">9.38x</td>
    </tr>
    <tr>
      <td>Train Fwd+Backprop (1k images)</td>
      <td class="num">445.41 ms</td>
      <td class="num">244.49 ms</td>
      <td class="num">1.82x</td>
      <td class="num">200.39 ms</td>
      <td class="num">121.83 ms</td>
      <td class="num">1.64x</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 3: Portable Edition 1 (<code>g++ -std=c++17 -O2</code> vs. 256-bit AVX2 ASM) measured on Intel Core i5-10300H and AMD Ryzen 9 9950X3D.</div>

<h3>3.2 Edition 2 (Zen 5 Three-Way Comparison on AMD Ryzen 9 9950X3D)</h3>
<p>
  In Edition 2, the C++26 baseline is compiled at full native optimization (<code>g++ 16.2.1 -std=c++26 -O3 -march=znver5 -mtune=znver5</code>) with 64-byte aligned zero-allocation buffers—giving the compiler every advantage including Zen 5 auto-vectorization—and compared directly against the 256-bit AVX2 and 512-bit Zen 5 AVX-512 Assembly modules on the exact same silicon.
</p>

<table class="grid">
  <thead>
    <tr>
      <th>Benchmark Workload (Ryzen 9 9950X3D)</th>
      <th class="num">C++26 <code>-O3</code></th>
      <th class="num">AVX2 ASM</th>
      <th class="num">Zen 5 AVX&#8209;512</th>
      <th class="num">512 / C++</th>
      <th class="num">512 / AVX2</th>
      <th class="num">512 Cycles</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>GEMV <code>128&times;784</code> (10k iters)</td>
      <td class="num">335.25 ms</td>
      <td class="num">23.13 ms</td>
      <td class="num">22.49 ms</td>
      <td class="num">14.91x</td>
      <td class="num">1.03x</td>
      <td class="num">96 M</td>
    </tr>
    <tr>
      <td>Outer <code>128&times;1 &times; 1&times;784</code> (10k iters)</td>
      <td class="num">432.66 ms</td>
      <td class="num">74.61 ms</td>
      <td class="num">23.19 ms</td>
      <td class="num">18.66x</td>
      <td class="num">3.22x</td>
      <td class="num">99 M</td>
    </tr>
    <tr>
      <td>GEMM <code>128&times;128&times;128</code> (200 iters)</td>
      <td class="num">143.08 ms</td>
      <td class="num">19.87 ms</td>
      <td class="num">3.81 ms</td>
      <td class="num">37.53x</td>
      <td class="num">5.21x</td>
      <td class="num">16 M</td>
    </tr>
    <tr>
      <td>ReLU <code>100,352</code> floats (2k iters)</td>
      <td class="num">4.02 ms</td>
      <td class="num">4.86 ms</td>
      <td class="num">3.22 ms</td>
      <td class="num">1.25x</td>
      <td class="num">1.51x</td>
      <td class="num">13 M</td>
    </tr>
    <tr>
      <td>Transpose <code>128&times;784</code> (2k iters)*</td>
      <td class="num">449.94 ms</td>
      <td class="num">459.18 ms*</td>
      <td class="num">37.02 ms</td>
      <td class="num">12.16x</td>
      <td class="num">12.40x</td>
      <td class="num">159 M</td>
    </tr>
    <tr>
      <td>MNIST Inference 10k (Single-Img, 1T)</td>
      <td class="num">339.73 ms</td>
      <td class="num">25.89 ms</td>
      <td class="num">24.75 ms</td>
      <td class="num">13.73x</td>
      <td class="num">1.05x</td>
      <td class="num">106 M</td>
    </tr>
    <tr>
      <td>Train Fwd+Backprop 1k (Fused, 1T)</td>
      <td class="num">84.31 ms</td>
      <td class="num">17.99 ms</td>
      <td class="num">4.89 ms</td>
      <td class="num">17.24x</td>
      <td class="num">3.68x</td>
      <td class="num">21 M</td>
    </tr>
    <tr class="bold-row">
      <td>MNIST Batch-32 GEMM 10k (1T)</td>
      <td class="num">374.06 ms</td>
      <td class="num">77.84 ms</td>
      <td class="num">10.10 ms</td>
      <td class="num">37.03x</td>
      <td class="num">7.71x</td>
      <td class="num">43 M</td>
    </tr>
    <tr class="bold-row">
      <td>MNIST Batch-32 GEMM 10k (32T)</td>
      <td class="num">32.76 ms</td>
      <td class="num">4.57 ms</td>
      <td class="num">0.93 ms</td>
      <td class="num">35.20x</td>
      <td class="num">4.91x</td>
      <td class="num">4 M</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 4: Zen 5 Edition 2 three-way comparison on AMD Ryzen 9 9950X3D (all backends achieve identical 95.16% accuracy; *AVX2 column uses C++26 fallback on Transpose since Edition 1 has no ASM transpose kernel).</div>

<div class="figure" style="margin: 6px 0 8px 0;">
  <div class="figure-frame" style="padding: 5px 8px;">
    <div style="max-width: 90%; margin: 0 auto;">{BENCHMARK_SVG}</div>
  </div>
  <div class="figcaption">Figure 2: Single-thread speedup comparison between Edition 1 (AVX2 on i5-10300H) and Edition 2 (Zen 5 AVX-512 on Ryzen 9 9950X3D; *Best 1T row compares Edition 1 single-image 8.28x against Edition 2 Batch-32 GEMM 37.03x).</div>
</div>

<h3>3.3 End-to-End 10,000 MNIST Inference Progression &amp; Roofline Analysis</h3>
<table class="grid">
  <thead>
    <tr>
      <th>Configuration (Identical Weights &amp; 95.16% Accuracy)</th>
      <th class="num">Time (10k img)</th>
      <th class="num">Throughput</th>
      <th class="num">Cumulative Speedup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1. Intel i5-10300H &ndash; Pure C++17 (<code>-O2</code>, 1T)</td>
      <td class="num">958.31 ms</td>
      <td class="num">10,435 img/s</td>
      <td class="num">1.00x (baseline)</td>
    </tr>
    <tr>
      <td>2. Intel i5-10300H &ndash; Edition 1 AVX2/FMA3 ASM (1T)</td>
      <td class="num">115.77 ms</td>
      <td class="num">86,378 img/s</td>
      <td class="num">8.28x</td>
    </tr>
    <tr>
      <td>3. AMD Ryzen 9 9950X3D &ndash; Edition 1 AVX2/FMA3 ASM (1T)</td>
      <td class="num">36.91 ms</td>
      <td class="num">270,929 img/s</td>
      <td class="num">25.96x</td>
    </tr>
    <tr>
      <td>4. AMD Ryzen 9 9950X3D &ndash; Edition 2 Zero-Alloc AVX-512 GEMV (1T)</td>
      <td class="num">24.75 ms</td>
      <td class="num">404,040 img/s</td>
      <td class="num">38.72x</td>
    </tr>
    <tr>
      <td>5. AMD Ryzen 9 9950X3D &ndash; Edition 2 AVX-512 Batch-32 GEMM (1T)</td>
      <td class="num">10.10 ms</td>
      <td class="num">990,099 img/s</td>
      <td class="num">94.88x</td>
    </tr>
    <tr class="bold-row">
      <td>6. AMD Ryzen 9 9950X3D &ndash; Edition 2 AVX-512 Batch-32 GEMM (32T)</td>
      <td class="num">0.93 ms</td>
      <td class="num">10,752,688 img/s</td>
      <td class="num">1,030.44x</td>
    </tr>
  </tbody>
</table>
<div class="figcaption" style="margin-top:-6px; margin-bottom:10px;">Table 5: End-to-end 10,000-image MNIST inference progression across CPUs, ISA widths, algorithmic batching, and thread parallelism.</div>

<p>
  <strong>Microarchitectural &amp; Roofline Observations:</strong>
  (1) <em>Memory-bandwidth vs. compute bound:</em> Single-image Layer 1 GEMV (<code>128&times;784</code>) streams 401 KB of weights from L2 cache per image (arithmetic intensity = 0.5 FLOP/byte), so both AVX2 (23.13 ms) and AVX-512 (22.49 ms) saturate Zen 5's L2 bandwidth wall (~14.9x faster than C++26 because IEEE-754 prevents GCC from reordering scalar dot-product reductions without <code>-ffast-math</code>). Converting inference to <strong>Batch-32 GEMM</strong> raises arithmetic intensity 32&times; to 16 FLOP/byte, allowing Zen 5's dual 512-bit FMA pipes and 4&times;32 ZMM register-blocked micro-kernel to run <strong>7.71x faster than AVX2</strong> and <strong>37.03x faster than C++26 <code>-O3 -march=znver5</code></strong> on a single core (10.10 ms), and <strong>0.93 ms</strong> (&gt;10.7M images/sec) across 32 hardware threads.
  (2) <em>Eliminating backpropagation overhead:</em> Replacing dynamic allocations, matrix transposes, and multi-pass delta updates with pre-allocated 64-byte aligned buffers and fused AVX-512 kernels (<code>asm_gemv_t_avx512_f32</code> + <code>asm_fused_sgd_outer_avx512_f32</code> + <code>asm_vec_axpy_avx512_f32</code>) reduces 1,000 training steps from 244.49 ms (i5 AVX2) and 84.31 ms (9950X3D C++26 <code>-O3</code>) down to <strong>4.89 ms</strong> (17.24x vs. C++26, 50x vs. i5 AVX2).
  (3) <em>Compiler auto-vectorization vs. hand-tuned Assembly:</em> On simple element-wise ReLU, GCC 16 with <code>-O3 -march=znver5</code> auto-vectorizes to AVX-512 (4.02 ms), beating 256-bit AVX2 (4.86 ms), while hand-tuned 2&times;-unrolled AVX-512 Assembly still edges ahead at 3.22 ms. On register-blocked GEMM, outer products, and fused backpropagation, however, hand-tuned Assembly outperforms even GCC 16 <code>-O3 -march=znver5</code> by <strong>17x to 37.5x</strong>.
</p>

<h2>4. Compilation Scripts</h2>
<p>
  Both editions provide three independent build mechanisms: a direct Bash script (<code>build.sh</code>), a GNU <code>Makefile</code>, and a <code>CMakeLists.txt</code> configuration. Edition 1 targets portable <code>C++17 -O2</code> + AVX2 (<code>build/nn_hybrid</code>); Edition 2 targets <code>C++26 -O3 -march=znver5</code> + native 512-bit AVX-512 (<code>zen5_avx512/build/nn_zen5</code>).
</p>
{code_block_html("4.1", "build.sh")}
{code_block_html("4.2", "Makefile")}
{code_block_html("4.3", "CMakeLists.txt")}
{code_block_html("4.4", "zen5_avx512/build.sh")}
{code_block_html("4.5", "zen5_avx512/Makefile")}
{code_block_html("4.6", "zen5_avx512/CMakeLists.txt")}

<div class="page-break"></div>
<h2>5. Assembly Source Code</h2>
<p>
  All Assembly routines adhere strictly to the Linux System V AMD64 ABI (integer/pointer arguments in <code>rdi, rsi, rdx, rcx, r8, r9</code>; floating-point arguments in <code>xmm0&ndash;xmm7</code>; callee-saved registers <code>rbx, rbp, r12&ndash;r15</code> preserved), terminate vector functions with <code>vzeroupper</code>, and declare a non-executable ELF stack (<code>.note.GNU-stack</code>).
</p>
{code_block_html("5.1", "src/asm_kernels.h")}
{code_block_html("5.2", "src/kernels_x86_64.S")}
{code_block_html("5.3", "zen5_avx512/src/asm_kernels_avx512.h")}
{code_block_html("5.4", "zen5_avx512/src/kernels_x86_64_avx512.S")}

<div class="page-break"></div>
<h2>6. High-Level C++ Source Code</h2>
{code_block_html("6.1", "src/Neural_Network.h")}
{code_block_html("6.2", "src/Neural_Network.cpp")}
{code_block_html("6.3", "src/main.cpp")}
{code_block_html("6.4", "zen5_avx512/src/Neural_Network.hpp")}
{code_block_html("6.5", "zen5_avx512/src/Neural_Network.cpp")}
{code_block_html("6.6", "zen5_avx512/src/main.cpp")}

</body>
</html>
"""

html_path = REPORT_DIR / "report.html"
html_path.write_text(HTML_DOC, encoding="utf-8")
print(f"Wrote {html_path} ({html_path.stat().st_size} bytes)")

MD_DOC = f"""# COM3025 – Microprocessors Term Project Report

**Hybrid Neural Network Implementation in C++ and x86-64 Assembly: Portable AVX2/FMA3 and AMD Zen 5 AVX-512 Editions**

- **University:** Karadeniz Technical University – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall)
- **Student Name:** İbrahim Doğan
- **Student Number:** 443576
- **Target ISAs:** x86-64 AVX2/FMA3 (256-bit) & x86-64 AVX-512F/DQ/BW/VL + BMI2 (512-bit, Zen 5)
- **Test Machine 1:** Intel Core i5-10300H @ 2.50 GHz (Comet Lake, 4C/8T, AVX2/FMA3), Fedora Linux (`g++ -std=c++17 -O2`)
- **Test Machine 2:** AMD Ryzen 9 9950X3D @ 5.75 GHz (Zen 5, 16C/32T, 128 MiB L3, Native 512-bit AVX-512), Fedora Linux (`g++ 16.2.1 -std=c++26 -O3 -march=znver5`)
- **GitHub Repository:** https://github.com/iibrahimddogan/Neural-Network-x86-ASM-

---

## 1. Project Description

This repository contains **two complete hybrid C++ + x86-64 Assembly editions** of a from-scratch MNIST Multi-Layer Perceptron (`784 -> 128 [ReLU] -> 10 [Sigmoid]`) sharing the same pre-trained weights (`data/mnist_model.bin`) and 10,000-image test set:

1. **Edition 1 – Portable x86-64 AVX2/FMA3 (`src/`):** C++17 (`-O2`) + 256-bit AVX2/FMA3 GNU Assembly (`src/kernels_x86_64.S`, 8 routines) targeting widely available x86-64 processors such as Intel Core i5-10300H.
2. **Edition 2 – AMD Zen 5 Fully Optimized (`zen5_avx512/`):** ISO C++26 (`-O3 -march=znver5`, `std::print`, `std::span`, `std::mdspan`, `std::expected`, `std::jthread`, 64-byte aligned zero-allocation scratch buffers) + native 512-bit AVX-512/FMA3/BMI2 GNU Assembly (`zen5_avx512/src/kernels_x86_64_avx512.S`, 14 routines) including opmask (`k1`/`k2`) tails, 4-row GEMV, single-pass `K == 1` outer product, 4×32 ZMM register-blocked GEMM, fused backpropagation (`W^T * g` without transpose & single-pass SGD outer update), 8×8 SIMD transpose, runtime `CPUID+XGETBV` probe, `RDTSCP`, and 32-thread Batch-32 GEMM inference.

---

## 2. Flow Chart

```mermaid
flowchart TD
    S([Start: nn_hybrid / nn_zen5]) --> CLI["Parse CLI & Load Shared data/ (C++17 / C++26)"]
    CLI -->|IDX Header| BSWAP["asm_bswap32 (bswap eax)"]
    CLI -->|HW Probe & Timing| HW["asm_has_avx512 (cpuid+xgetbv) & asm_rdtsc / asm_rdtscp"]
    CLI --> NN["Neural_Network: forward() / backpropagate() / predict_batch_gemm()<br/>MLP 784 -> 128 (ReLU) -> 10 (Sigmoid)"]
    NN --> DEC{{"Compute Backend?"}}
    DEC -->|CPP| CPP["C++17 -O2 / C++26 -O3 -march=znver5 Reference"]
    DEC -->|Edition 1: AVX2| AVX2["src/kernels_x86_64.S (256-bit YMM)<br/>GEMV 4x ymm · GEMM i-k-j · ReLU · Vec Ops"]
    DEC -->|Edition 2: Zen 5 AVX-512| AVX512["zen5_avx512/...avx512.S (512-bit ZMM + k1/k2)<br/>4-row GEMV · 4x32 GEMM · Fused Backprop · 8x8 Transpose"]
    CPP --> OUT["Verify & Print Metrics (95.16% Accuracy, Max diff, Time, Cycles)"]
    AVX2 --> OUT
    AVX512 --> OUT
    OUT --> E([End])
```

---

## 3. Verification and Performance Results

- **Edition 1 Verification (`./build/nn_hybrid verify`):** 14 / 14 PASS (`max_diff <= 6.10e-05`)
- **Edition 2 Verification (`./zen5_avx512/build/nn_zen5 verify`):** 34 / 34 PASS (`End-to-end Fused Backprop max_diff = 5.96e-08`)
- **MNIST 10,000 Unseen Test Accuracy (`t10k`):** **95.16%** (`9516/10000`) across all CPUs, backends, and thread counts (`max_diff = 2.38e-06`)

### 3.1 Edition 1 (Portable C++17 `-O2` vs. AVX2) Across Two CPUs

| Benchmark Workload | i5-10300H C++ | i5-10300H AVX2 | i5 Speedup | 9950X3D C++ | 9950X3D AVX2 | 9950X3D Speedup |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 917.47 ms | 102.50 ms | 8.95x | 339.36 ms | 29.07 ms | 11.68x |
| GEMM `128×1 × 1×784` (10k) | 951.56 ms | 302.54 ms | 3.15x | 370.30 ms | 77.84 ms | 4.76x |
| GEMM `128×128×128` (200) | 366.03 ms | 35.84 ms | 10.21x | 136.15 ms | 19.00 ms | 7.17x |
| ReLU `100,352` floats (2k) | 62.63 ms | 16.83 ms | 3.72x | 36.77 ms | 6.17 ms | 5.96x |
| **MNIST Inference (10,000 img)** | **958.31 ms** | **115.77 ms** | **8.28x** | **346.24 ms** | **36.91 ms** | **9.38x** |
| Train Fwd+Backprop (1k img) | 445.41 ms | 244.49 ms | 1.82x | 200.39 ms | 121.83 ms | 1.64x |

### 3.2 Edition 2 (Zen 5 Three-Way Comparison on AMD Ryzen 9 9950X3D)

| Benchmark Workload (Ryzen 9 9950X3D) | C++26 `-O3` | AVX2 ASM | Zen 5 AVX-512 | 512 / C++ | 512 / AVX2 | 512 Cycles |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 335.25 ms | 23.13 ms | 22.49 ms | 14.91x | 1.03x | 96 M |
| Outer `128×1 × 1×784` (10k) | 432.66 ms | 74.61 ms | 23.19 ms | 18.66x | 3.22x | 99 M |
| GEMM `128×128×128` (200 iters) | 143.08 ms | 19.87 ms | 3.81 ms | 37.53x | 5.21x | 16 M |
| ReLU `100,352` floats (2k) | 4.02 ms | 4.86 ms | 3.22 ms | 1.25x | 1.51x | 13 M |
| Transpose `128×784` (2k iters) | 449.94 ms | 459.18 ms | 37.02 ms | 12.16x | 12.40x | 159 M |
| MNIST Inference 10k (1T) | 339.73 ms | 25.89 ms | 24.75 ms | 13.73x | 1.05x | 106 M |
| Train Fwd+Backprop 1k (Fused, 1T) | 84.31 ms | 17.99 ms | 4.89 ms | 17.24x | 3.68x | 21 M |
| **MNIST Batch-32 GEMM 10k (1T)** | **374.06 ms** | **77.84 ms** | **10.10 ms** | **37.03x** | **7.71x** | **43 M** |
| **MNIST Batch-32 GEMM 10k (32T)** | **32.76 ms** | **4.57 ms** | **0.93 ms** | **35.20x** | **4.91x** | **4 M** |

### 3.3 End-to-End 10,000 MNIST Inference Progression

| Configuration (95.16% Accuracy) | Time | Throughput | Cumulative Speedup |
|---|---:|---:|---:|
| Intel i5-10300H – Pure C++17 (`-O2`, 1T) | 958.31 ms | 10,435 img/s | 1.00x |
| Intel i5-10300H – Edition 1 AVX2 ASM (1T) | 115.77 ms | 86,378 img/s | 8.28x |
| AMD Ryzen 9 9950X3D – Edition 1 AVX2 ASM (1T) | 36.91 ms | 270,929 img/s | 25.96x |
| AMD Ryzen 9 9950X3D – Edition 2 Zero-Alloc AVX-512 GEMV (1T) | 24.75 ms | 404,040 img/s | 38.72x |
| AMD Ryzen 9 9950X3D – Edition 2 AVX-512 Batch-32 GEMM (1T) | 10.10 ms | 990,099 img/s | 94.88x |
| **AMD Ryzen 9 9950X3D – Edition 2 AVX-512 Batch-32 GEMM (32T)** | **0.93 ms** | **10,752,688 img/s** | **1,030.44x** |

---

## 4. Compilation Scripts

### 4.1 `build.sh` (Edition 1 – Portable AVX2)
```bash
{read_src("build.sh").rstrip()}
```

### 4.2 `Makefile` (Edition 1 – Portable AVX2)
```makefile
{read_src("Makefile").rstrip()}
```

### 4.3 `CMakeLists.txt` (Edition 1 – Portable AVX2)
```cmake
{read_src("CMakeLists.txt").rstrip()}
```

### 4.4 `zen5_avx512/build.sh` (Edition 2 – Zen 5 AVX-512)
```bash
{read_src("zen5_avx512/build.sh").rstrip()}
```

### 4.5 `zen5_avx512/Makefile` (Edition 2 – Zen 5 AVX-512)
```makefile
{read_src("zen5_avx512/Makefile").rstrip()}
```

### 4.6 `zen5_avx512/CMakeLists.txt` (Edition 2 – Zen 5 AVX-512)
```cmake
{read_src("zen5_avx512/CMakeLists.txt").rstrip()}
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

### 5.3 `zen5_avx512/src/asm_kernels_avx512.h`
```cpp
{read_src("zen5_avx512/src/asm_kernels_avx512.h").rstrip()}
```

### 5.4 `zen5_avx512/src/kernels_x86_64_avx512.S`
```asm
{read_src("zen5_avx512/src/kernels_x86_64_avx512.S").rstrip()}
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

### 6.4 `zen5_avx512/src/Neural_Network.hpp`
```cpp
{read_src("zen5_avx512/src/Neural_Network.hpp").rstrip()}
```

### 6.5 `zen5_avx512/src/Neural_Network.cpp`
```cpp
{read_src("zen5_avx512/src/Neural_Network.cpp").rstrip()}
```

### 6.6 `zen5_avx512/src/main.cpp`
```cpp
{read_src("zen5_avx512/src/main.cpp").rstrip()}
```
"""

md_path = REPORT_DIR / "REPORT.md"
md_path.write_text(MD_DOC, encoding="utf-8")
print(f"Wrote {md_path} ({md_path.stat().st_size} bytes)")
