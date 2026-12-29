# Policy Gateway Load Test Report (`ops/load_test_report.md`)

- **Target:** `http://localhost:8000/v1/query`
- **Total Requests:** 12 · **Concurrency:** 4 · **Wall Time:** 28.34s

## Summary Metrics

| Metric | Value |
| :--- | :---: |
| **HTTP 200 OK / Errors** | `9` / `3` |
| **Throughput (req/s)** | `0.42` |
| **P50 End-to-End Latency (ms)** | `7709.5` |
| **P95 End-to-End Latency (ms)** | `19388.8` |
| **Mean Latency (ms)** | `9198.6` |
| **Fallback Triggered Count** | `3` |
| **Avg Prompt Tokens / Req** | `883.2` |
| **Avg Completion Tokens / Req** | `65.3` |
| **Est. API Cost / 1k Req (local MLX)** | `$0.00` |
