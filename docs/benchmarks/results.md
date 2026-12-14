Run on December 14, 2026, on Intel(R) Xeon(R) Processor, 4 logical cores, Linux 6.18.44-fc-v1607, with Python 3.13.18 and Vollum 0.1.0, NumPy 2.5.5, SciPy 1.18.1, vollib 1.0.11, lets_be_rational 1.1.2, QuantLib 1.44.

| Task | Library | Median time | Largest vol error |
| --- | --- | ---: | ---: |
| Implied vol, 10,000 options | Vollum | 14.3 ms | 1e-15 |
|  | vollib, one option per call | 254.0 ms | 2e-15 |
|  | QuantLib, one option per call | 20.6 ms | 5e-12 |
| Black-76 price, 10,000 options | Vollum | 3.3 ms |  |
|  | vollib, one option per call | 28.5 ms |  |
|  | QuantLib, one option per call | 6.5 ms |  |
| SVI fit, one expiry of the sample chain | Vollum | 177.4 ms |  |
| SSVI fit, all six expiries | Vollum | 10.8 ms |  |
| Sample chain to fitted surface | Vollum | 18.5 ms |  |
