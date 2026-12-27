Depth benchmark v1 (causal conditioning, depth-metrics-v3), split `val`, 60 one-second steps, seed 0. Lower is better on every column. Rows ending in _diagnostic are labeled diagnostics, not gate baselines. Persistence is causal (last historical state).

| Symbol | Method | Composite | Marginal | Temporal | Conditional | Validity | Windows |
|---|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | oracle_regime_chunk_copy_diagnostic | 0.0159 | 0.0409 | 0.0099 | 0.0128 | 0.0000 | 1380 |
| BTCUSDT | causal_regime_retrieval_k8 | 0.0231 | 0.0474 | 0.0256 | 0.0196 | 0.0000 | 1380 |
| BTCUSDT | causal_regime_retrieval | 0.0255 | 0.0445 | 0.0228 | 0.0348 | 0.0000 | 1380 |
| BTCUSDT | chunk_copy | 0.0559 | 0.0616 | 0.0828 | 0.0792 | 0.0000 | 1380 |
| BTCUSDT | gaussian_var | 0.1934 | 0.4800 | 0.0684 | 0.0283 | 0.1970 | 1380 |
| BTCUSDT | gaussian_var_projected_diagnostic | 0.2850 | 0.4095 | 0.0642 | 0.6665 | 0.0000 | 1380 |
| BTCUSDT | persistence | 1.5899 | 5.7000 | 0.4563 | 0.2033 | 0.0000 | 1380 |
| BTCUSDT | oracle_first_target_state_persistence_diagnostic | 1.5908 | 5.7053 | 0.4563 | 0.2016 | 0.0000 | 1380 |
| ETHUSDT | oracle_regime_chunk_copy_diagnostic | 0.0677 | 0.2187 | 0.0133 | 0.0389 | 0.0000 | 1380 |
| ETHUSDT | causal_regime_retrieval | 0.0706 | 0.2367 | 0.0069 | 0.0386 | 0.0000 | 1380 |
| ETHUSDT | causal_regime_retrieval_k8 | 0.0779 | 0.2370 | 0.0455 | 0.0292 | 0.0000 | 1380 |
| ETHUSDT | chunk_copy | 0.1233 | 0.2839 | 0.1014 | 0.1080 | 0.0000 | 1380 |
| ETHUSDT | gaussian_var_projected_diagnostic | 0.1706 | 0.5775 | 0.0708 | 0.0339 | 0.0000 | 1380 |
| ETHUSDT | gaussian_var | 0.1894 | 0.6173 | 0.0717 | 0.0215 | 0.0473 | 1380 |
| ETHUSDT | persistence | 1.1819 | 4.0175 | 0.4747 | 0.2356 | 0.0000 | 1380 |
| ETHUSDT | oracle_first_target_state_persistence_diagnostic | 1.1843 | 4.0275 | 0.4747 | 0.2351 | 0.0000 | 1380 |
