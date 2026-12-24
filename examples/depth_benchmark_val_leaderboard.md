Depth benchmark v1 (causal conditioning, depth-metrics-v2), split `val`, 60 one-second steps, seed 0. Lower is better on every column. Rows ending in _diagnostic are labeled diagnostics, not gate baselines. Persistence is causal (last historical state).

| Symbol | Method | Composite | Marginal | Temporal | Conditional | Validity | Windows |
|---|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | oracle_regime_chunk_copy_diagnostic | 0.0165 | 0.0409 | 0.0099 | 0.0151 | 0.0000 | 1380 |
| BTCUSDT | causal_regime_retrieval_k8 | 0.0227 | 0.0474 | 0.0256 | 0.0178 | 0.0000 | 1380 |
| BTCUSDT | causal_regime_retrieval | 0.0232 | 0.0445 | 0.0228 | 0.0256 | 0.0000 | 1380 |
| BTCUSDT | chunk_copy | 0.0486 | 0.0616 | 0.0828 | 0.0501 | 0.0000 | 1380 |
| BTCUSDT | gaussian_var | 0.1914 | 0.4800 | 0.0684 | 0.0202 | 0.1970 | 1380 |
| BTCUSDT | gaussian_var_projected_diagnostic | 0.2316 | 0.4095 | 0.0642 | 0.4525 | 0.0000 | 1380 |
| BTCUSDT | persistence | 1.5884 | 5.7000 | 0.4563 | 0.1974 | 0.0000 | 1380 |
| BTCUSDT | oracle_first_target_state_persistence_diagnostic | 1.5903 | 5.7053 | 0.4563 | 0.1996 | 0.0000 | 1380 |
| ETHUSDT | oracle_regime_chunk_copy_diagnostic | 0.0681 | 0.2187 | 0.0133 | 0.0404 | 0.0000 | 1380 |
| ETHUSDT | causal_regime_retrieval | 0.0705 | 0.2367 | 0.0069 | 0.0383 | 0.0000 | 1380 |
| ETHUSDT | causal_regime_retrieval_k8 | 0.0766 | 0.2370 | 0.0455 | 0.0239 | 0.0000 | 1380 |
| ETHUSDT | chunk_copy | 0.1159 | 0.2839 | 0.1014 | 0.0785 | 0.0000 | 1380 |
| ETHUSDT | gaussian_var_projected_diagnostic | 0.1702 | 0.5775 | 0.0708 | 0.0323 | 0.0000 | 1380 |
| ETHUSDT | gaussian_var | 0.1900 | 0.6173 | 0.0717 | 0.0236 | 0.0473 | 1380 |
| ETHUSDT | persistence | 1.1806 | 4.0175 | 0.4747 | 0.2303 | 0.0000 | 1380 |
| ETHUSDT | oracle_first_target_state_persistence_diagnostic | 1.1831 | 4.0275 | 0.4747 | 0.2304 | 0.0000 | 1380 |
