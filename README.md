# GPU Statistics

Data sourced from [Wikipedia's NVIDIA GPUs page](https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units), [Wikipedia's AMD GPUs page](https://en.wikipedia.org/wiki/List_of_AMD_graphics_processing_units), [Wikipedia's Intel Xe page](https://en.wikipedia.org/wiki/Intel_Xe), and [Wikipedia's Intel Arc page](https://en.wikipedia.org/wiki/Intel_Arc). Boards with more than one GPU (e.g., GeForce GTX 690, Radeon Pro Duo) are left out.

## Trend lines

Every plot over time has exponential trend lines fit to GPUs launched in 2008 or later. Each fit is a least-squares straight line through log(value) against launch date. Its label gives the annual growth rate and the doubling (or halving) time. There are two fits per data series:

- **All GPUs** fits every GPU, so it describes the typical part.
- **Yearly max** fits only the best GPU launched in each calendar year, so it describes the leading edge. On Processing Power this is labeled "fastest GPUs"; on Feature size the best is the smallest, so it is the yearly minimum.

In the HTML plots, click a trend's legend entry to hide or show it; hover over a line for its R² and the number of GPUs fit. Each over-time plot has two PDFs: one without trend lines and one with the All GPUs trend.

## Plots

- Memory Bandwidth over Time [[html](plots/Memory%20Bandwidth%20over%20Time.html), [pdf](plots/Memory%20Bandwidth%20over%20Time.pdf), [pdf with trend](plots/Memory%20Bandwidth%20over%20Time%20with%20trend.pdf)]
- Memory Bus Width over Time [[html](plots/Memory%20Bus%20Width%20over%20Time.html), [pdf](plots/Memory%20Bus%20Width%20over%20Time.pdf), [pdf with trend](plots/Memory%20Bus%20Width%20over%20Time%20with%20trend.pdf)]
- Memory Capacity over Time [[html](plots/Memory%20Capacity%20over%20Time.html), [pdf](plots/Memory%20Capacity%20over%20Time.pdf), [pdf with trend](plots/Memory%20Capacity%20over%20Time%20with%20trend.pdf)]
- L2 Cache Size over Time [[html](plots/L2%20Cache%20Size%20over%20Time.html), [pdf](plots/L2%20Cache%20Size%20over%20Time.pdf), [pdf with trend](plots/L2%20Cache%20Size%20over%20Time%20with%20trend.pdf)]
- L2 to DRAM Ratio [[html](plots/L2%20to%20DRAM%20Ratio.html), [pdf](plots/L2%20to%20DRAM%20Ratio.pdf), [pdf with trend](plots/L2%20to%20DRAM%20Ratio%20with%20trend.pdf)]
- Memory Bandwidth per Pin over Time [[html](plots/Memory%20Bandwidth%20per%20Pin%20over%20Time.html), [pdf](plots/Memory%20Bandwidth%20per%20Pin%20over%20Time.pdf), [pdf with trend](plots/Memory%20Bandwidth%20per%20Pin%20over%20Time%20with%20trend.pdf)]
- Processing Power over Time [[html](plots/Processing%20Power%20over%20Time.html), [pdf](plots/Processing%20Power%20over%20Time.pdf), [pdf with trend](plots/Processing%20Power%20over%20Time%20with%20trend.pdf)]
- SM count over Time [[html](plots/SM%20count%20over%20Time.html), [pdf](plots/SM%20count%20over%20Time.pdf), [pdf with trend](plots/SM%20count%20over%20Time%20with%20trend.pdf)]
- Shader count over Time [[html](plots/Shader%20count%20over%20Time.html), [pdf](plots/Shader%20count%20over%20Time.pdf), [pdf with trend](plots/Shader%20count%20over%20Time%20with%20trend.pdf)]
- Die Size over Time [[html](plots/Die%20Size%20over%20Time.html), [pdf](plots/Die%20Size%20over%20Time.pdf), [pdf with trend](plots/Die%20Size%20over%20Time%20with%20trend.pdf)]
- Transistor Count over Time [[html](plots/Transistor%20Count%20over%20Time.html), [pdf](plots/Transistor%20Count%20over%20Time.pdf), [pdf with trend](plots/Transistor%20Count%20over%20Time%20with%20trend.pdf)]
- Feature size over Time [[html](plots/Feature%20size%20over%20Time.html), [pdf](plots/Feature%20size%20over%20Time.pdf), [pdf with trend](plots/Feature%20size%20over%20Time%20with%20trend.pdf)]
- Clock rate over Time [[html](plots/Clock%20rate%20over%20Time.html), [pdf](plots/Clock%20rate%20over%20Time.pdf), [pdf with trend](plots/Clock%20rate%20over%20Time%20with%20trend.pdf)]
- Release price over Time [[html](plots/Release%20price%20over%20Time.html), [pdf](plots/Release%20price%20over%20Time.pdf), [pdf with trend](plots/Release%20price%20over%20Time%20with%20trend.pdf)]
- GFLOPS per Dollar over Time [[html](plots/GFLOPS%20per%20Dollar%20over%20Time.html), [pdf](plots/GFLOPS%20per%20Dollar%20over%20Time.pdf), [pdf with trend](plots/GFLOPS%20per%20Dollar%20over%20Time%20with%20trend.pdf)]
- GFLOPS per Watt over Time [[html](plots/GFLOPS%20per%20Watt%20over%20Time.html), [pdf](plots/GFLOPS%20per%20Watt%20over%20Time.pdf), [pdf with trend](plots/GFLOPS%20per%20Watt%20over%20Time%20with%20trend.pdf)]
- GFLOPS per Watt vs. Peak Processing Power [[html](plots/GFLOPS%20per%20Watt%20vs.%20Peak%20Processing%20Power.html), [pdf](plots/GFLOPS%20per%20Watt%20vs.%20Peak%20Processing%20Power.pdf)]
- GFLOPS per Watt vs. Memory Bandwidth [[html](plots/GFLOPS%20per%20Watt%20vs.%20Memory%20Bandwidth.html), [pdf](plots/GFLOPS%20per%20Watt%20vs.%20Memory%20Bandwidth.pdf)]
- Arithmetic Intensity over Time [[html](plots/Arithmetic%20Intensity%20over%20Time.html), [pdf](plots/Arithmetic%20Intensity%20over%20Time.pdf), [pdf with trend](plots/Arithmetic%20Intensity%20over%20Time%20with%20trend.pdf)]
- Arithmetic Intensity vs. Peak Processing Power [[html](plots/Arithmetic%20Intensity%20vs.%20Peak%20Processing%20Power.html), [pdf](plots/Arithmetic%20Intensity%20vs.%20Peak%20Processing%20Power.pdf)]
- Arithmetic Intensity vs. Memory Bandwidth [[html](plots/Arithmetic%20Intensity%20vs.%20Memory%20Bandwidth.html), [pdf](plots/Arithmetic%20Intensity%20vs.%20Memory%20Bandwidth.pdf)]
- Power over Time [[html](plots/Power%20over%20Time.html), [pdf](plots/Power%20over%20Time.pdf), [pdf with trend](plots/Power%20over%20Time%20with%20trend.pdf)]
- Power density over Time [[html](plots/Power%20density%20over%20Time.html), [pdf](plots/Power%20density%20over%20Time.pdf), [pdf with trend](plots/Power%20density%20over%20Time%20with%20trend.pdf)]
- Transistor density over Time [[html](plots/Transistor%20density%20over%20Time.html), [pdf](plots/Transistor%20density%20over%20Time.pdf), [pdf with trend](plots/Transistor%20density%20over%20Time%20with%20trend.pdf)]
- GFLOPS per Area vs. GFLOPS per Watt [[html](plots/GFLOPS%20per%20Area%20vs.%20GFLOPS%20per%20Watt.html), [pdf](plots/GFLOPS%20per%20Area%20vs.%20GFLOPS%20per%20Watt.pdf)]
