Depth benchmark v1 (causal conditioning), split `val`, 60 one-second steps, seed 0. Lower is better on every column. The oracle row is a labeled diagnostic, not a gate baseline.

| Symbol | Method | Composite | Marginal | Temporal | Conditional | Validity | Windows |
|---|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | oracle_regime_chunk_copy_diagnostic | 0.0169 | 0.0421 | 0.0098 | 0.0158 | 0.0000 | 1390 |
| BTCUSDT | causal_regime_retrieval_k8 | 0.0215 | 0.0475 | 0.0250 | 0.0137 | 0.0000 | 1390 |
| BTCUSDT | causal_regime_retrieval | 0.0217 | 0.0438 | 0.0199 | 0.0230 | 0.0000 | 1390 |
| BTCUSDT | chunk_copy | 0.0292 | 0.0556 | 0.0302 | 0.0307 | 0.0000 | 1390 |
| BTCUSDT | gaussian_var | 0.1915 | 0.4829 | 0.0698 | 0.0193 | 0.1942 | 1390 |
| BTCUSDT | persistence | 1.5904 | 5.7149 | 0.4561 | 0.1906 | 0.0000 | 1390 |
| ETHUSDT | oracle_regime_chunk_copy_diagnostic | 0.0689 | 0.2214 | 0.0132 | 0.0409 | 0.0000 | 1390 |
| ETHUSDT | causal_regime_retrieval | 0.0713 | 0.2400 | 0.0069 | 0.0385 | 0.0000 | 1390 |
| ETHUSDT | causal_regime_retrieval_k8 | 0.0789 | 0.2405 | 0.0451 | 0.0299 | 0.0000 | 1390 |
| ETHUSDT | chunk_copy | 0.0833 | 0.2719 | 0.0359 | 0.0255 | 0.0000 | 1390 |
| ETHUSDT | gaussian_var | 0.1938 | 0.6195 | 0.0719 | 0.0370 | 0.0466 | 1390 |
| ETHUSDT | persistence | 1.1829 | 4.0277 | 0.4748 | 0.2292 | 0.0000 | 1390 |
