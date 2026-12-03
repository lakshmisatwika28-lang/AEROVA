\# ADR 001: Overall architecture and technology choices



Status: Accepted

Date: 2026-12-03



\## Context

AEROVA detects flooding in Sentinel-1 SAR imagery, estimates infrastructure exposure, and produces validated LLM reports. It must be buildable by one developer in about 6 weeks and demonstrate ML, geospatial, LLM, agent and LLMOps skills.



\## Decisions

1\. \*\*ML detects, code measures, LLMs interpret.\*\* The LLM only reads a JSON evidence packet produced by deterministic code. It never sees pixels or computes statistics.

2\. \*\*Hybrid router:\*\* deterministic rules first, an LLM classifier only for ambiguous free-text requests. This keeps routine requests free and fast.

3\. \*\*No agent framework:\*\* agents are plain typed Python functions with Pydantic contracts, which are easier to trace, test and explain.

4\. \*\*Own lightweight tracing\*\* (trace, spans, LLM calls tables) before considering a tool like Langfuse.

5\. \*\*Recommendations are a step inside the Reporting Agent\*\* (ranking computed by code, LLM explains it). Promoted to a separate agent only if evaluations justify it.

6\. \*\*Frontend:\*\* React with Vite and JavaScript.

7\. \*\*Live Sentinel-1 ingestion is excluded from the MVP\*\* to avoid weeks of authentication and SAR preprocessing work.

8\. \*\*U-Net implemented from scratch first\*\*, then compared with a pretrained-encoder version.



\## Consequences

\- Fewer dependencies and easier debugging, at the cost of building tracing myself.

\- Reports can be fact-checked against the evidence packet.

\- The system works on curated and uploaded GeoTIFF chips, not live satellite feeds.

