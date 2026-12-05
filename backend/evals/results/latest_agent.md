# Agentic web search evaluation (2026-12-05 17:38 UTC)

LLM `openai/gpt-oss-20b` (Groq tool calling), web search `Tavily`, embeddings `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, top-K=5, passages shown to the model=3.

**Routing accuracy: 0.9167** (12 questions) · outcome accuracy: 1.0

| Group | Questions | Routing accuracy | Outcome accuracy |
|---|---|---|---|
| docs | 5 | 1.0 | 1.0 |
| neither | 2 | 0.5 | 1.0 |
| web | 5 | 1.0 | 1.0 |

- Unneeded searches on document questions: 0
- Missed searches on web questions: 0
- Mean latency with web search: 13134.1667 ms; without: 3140.0 ms; **extra latency: 9994.2 ms** (web search call itself: 1414.8333 ms)
- Web answers that cite at least one URL: 5/5
- Tokens: 18697 prompt / 2518 completion

| id | group | expected search | searched | outcome | total ms | web ms | cited URLs |
|---|---|---|---|---|---|---|---|
| a01 | docs | False | False | documents | 1771 | - | - |
| a02 | docs | False | False | documents | 2340 | - | - |
| a03 | docs | False | False | documents | 2981 | - | - |
| a04 | docs | False | False | documents | 2949 | - | - |
| a05 | docs | False | False | documents | 2953 | - | - |
| a06 | web | True | True | web | 6384 | 326 | https://www.linkedin.com/posts/hari-m-47299b54_the-latest-stable-release-of-python-is-python-activity-7495374452356988928-X5YH |
| a07 | web | True | True | web | 5738 | 1986 | https://npmscan.io/package/pypi/fastapi |
| a08 | web | True | True | web | 6078 | 1750 | https://releaserun.com/eol/react |
| a09 | web | True | True | web | 17435 | 759 | https://www.betterclaw.io/skills/research/tavily-search, https://toolvetter.com/tool/tavily |
| a10 | web | True | True | web | 20451 | 1659 | https://drydock.si/guides/how-to-use-qdrant-vector-database |
| a11 | neither | True | False | none | 5846 | - | - |
| a12 | neither | True | True | none | 22719 | 2009 | - |

## Wrong routing decisions

- `a11` (neither): searched=False, expected=True, outcome=none: What is the name of my pet cat?
