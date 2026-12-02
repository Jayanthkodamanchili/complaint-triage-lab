# Complaint Triage Lab

[![tests](https://github.com/Jayanthkodamanchili/complaint-triage-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Jayanthkodamanchili/complaint-triage-lab/actions/workflows/tests.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![API spend $0.66](https://img.shields.io/badge/API%20spend-%240.66-brightgreen) ![License MIT](https://img.shields.io/badge/license-MIT-lightgrey)

**Which AI should a bank use to sort customer complaints?**
I tested 6 approaches on 500 real US consumer complaints and measured accuracy, cost and speed. Then I built a 4-tab app to show the results.

**Short answer:** a cheap classic model handles the easy cases, and an LLM takes only the hard ones. This "smart router" scored **95.2% for about $43 per million complaints**. Calling an LLM on every complaint scores about the same and costs 2 to 5 times more.

---

## 1. The problem

Banks get thousands of complaints a day. Each one has to reach the right team: credit cards, mortgages, debt collection, and so on. Doing that by hand is slow, and sending a complaint to the wrong team makes customers wait longer.

So the real question isn't whether AI can do this. It's **which AI, and at what price**. A model that is 1% more accurate but costs 10 times more is usually the wrong choice.

**Data:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), public US government data with personal details already hidden as `XXXX`. I built a balanced test set of **500 complaints (100 each)** across 5 products: credit reporting, debt collection, checking/savings, credit card and mortgage.

## 2. Demo

![Demo of the Complaint Triage Lab app](docs/demo.gif)

The app has 4 tabs:

| Tab | What it does |
|---|---|
| 🗂️ **Classify** | Paste a complaint and get a checked JSON answer (product, issue, urgency, summary) with tokens, cost and time. |
| 📊 **Benchmark** | Leaderboard, accuracy-vs-cost chart and confusion matrices. |
| 🔍 **Label Audit** | Cases where the models and the customer disagreed, with a verdict on who was right. |
| 💬 **Ops Assistant** | A chatbot that answers **only through 4 tool calls** on a SQLite results database, so it can't make numbers up. |

**Run it yourself for $0** (Python 3.12). Demo mode is the default: paid models are switched off. Pre-built complaints replay the real answers the models gave, and your own text is answered by the free local model.

```bash
git clone https://github.com/Jayanthkodamanchili/complaint-triage-lab.git
cd complaint-triage-lab
pip install -r space/requirements.txt
python space/app.py
```

Live mode (real API calls) needs `APP_MODE=live` plus API keys in `.env`.

## 3. Architecture

```mermaid
flowchart LR
    A[CFPB complaints<br/>4M rows] --> B[Balanced sample<br/>500 test + 18K train]
    B --> C1[TF-IDF + LogReg]
    B --> C2[DistilBERT - HF]
    B --> C3[llama3.2 - Ollama]
    B --> C4[Gemini / GPT / Claude<br/>one shared prompt]
    C4 --> D[Pydantic schema<br/>+ retry]
    D --> E[(SQLite: cache +<br/>cost/latency log)]
    C1 & C2 & C3 & E --> F[evals/score.py<br/>one scorer for all]
    F --> G[Label audit<br/>LLM judge + human check]
    F --> H[Gradio app<br/>4 tabs]
```

**Engineering choices that matter:**
- **One prompt, one schema.** All 4 LLMs get the same question and must return the same Pydantic shape. Bad JSON triggers a retry. Result: 100% valid JSON from every LLM.
- **Never pay twice.** Every prompt is hashed and cached in SQLite, so re-running costs $0.
- **Every call has a receipt.** Tokens, dollars and seconds are logged per call.
- **Always test on 20 first.** Each paid run started as a 20-complaint dry run.
- **Tested.** 4 pytest checks (schema, router, $0 demo mode) run on GitHub Actions at every push.
- **Total API spend for the whole project: about $0.66** (budget was $5).

```
src/complaint_triage/   the code (providers, prompts, schemas, classify, app, ...)
evals/                  scoring scripts, results.csv, label audit, predictions
models/                 the saved TF-IDF model used by the app
tests/                  pytest checks, run by GitHub Actions
space/                  slim requirements + app launcher
```

## 4. Results

| Approach | Accuracy (customer labels) | Accuracy (corrected labels) | Macro F1 | $ per 1M complaints | Median sec |
|---|---|---|---|---|---|
| TF-IDF + LogReg (local) | **88.0** | 89.6 | 0.880 | $0 | 0.0001 |
| GPT-6 Luna | 84.8 | **95.6** | 0.849 | $96 | 1.52 |
| Claude Haiku 5.5 | 84.4 | 95.4 | 0.844 | $185 | 1.51 |
| Gemini Flash-Lite | 84.4 | 95.4 | 0.844 | $225 | 1.18 |
| DistilBERT (Hugging Face) | 79.2 | 85.8 | 0.792 | $0 | 0.23 |
| llama3.2 3B (Ollama, local) | 64.8 | 72.9 | 0.647 | $0 | 7.29 |
| **Smart router (TF-IDF + Claude)** | 88.6 | **95.2** | – | **$43** | – |

*Gemini was free on the free tier. The $225 is its paid list price, shown for a fair comparison.*

![Confusion matrices](evals/confusion_matrices.png)

**What I found:**
1. **On the customers' own labels, the simple model wins (88%).** TF-IDF was trained on 18,000 complaints labelled by customers, so it learned their labelling habits. The LLMs had zero training.
2. **Customer labels are often wrong.** People tick the box for what the account *was*, not what the problem *is*. In one example, an old debt still on a credit report was filed under "credit card". A stronger AI judge (Claude Sonnet 5.5) reviewed the 77 disputed cases: **models right 42, customer right 15, ambiguous 20**. I checked 9 by hand and agreed with all 9.
3. **On the corrected labels, the ranking flips.** The LLMs reach about 95.5% and TF-IDF reaches 89.6%.
4. **The smart router gets the best of both.** TF-IDF answers when it's at least 60% sure. Otherwise it asks Claude, which happens for only about 23% of complaints. The result is 95.2% at $43 per million.
5. **Premium isn't worth it.** GPT-6.2 Sol scored no better than the cheap models on the same 100 complaints, at about 11 times the cost.
6. **The most common mix-up for every model is debt collection vs credit reporting.** Debt complaints often mention credit reports.

## 5. Failures and limitations

- **The data source changed under me.** The live CFPB API no longer returns complaint text, so I switched to an archived copy on Hugging Face (`sovai/cfpb_complaints`, 2017 to 2024).
- **The judge is also an LLM.** It shares the same product definitions as the models it judges, so it may lean their way. That's why I checked a sample by hand. The honest gap is probably **3 to 6 points**, not exactly 6.
- **Only the disputed cases were audited.** Cases where everyone agreed with a wrong label stay hidden.
- **5 products only, English only.** Real banks have many more categories.
- **llama3.2 3B is too small** for this task on a laptop: slow, and the least accurate.
- **The DistilBERT model suggested in my plan was broken**, so I compared several Hugging Face models and used the best working one.
- **No live link (yet).** Hugging Face Spaces now needs a paid plan for Gradio apps, so the demo runs locally for free instead.

## 6. Next steps

- **Few-shot prompts:** give the LLMs a few labelled examples, a fairer match for TF-IDF's training.
- **RAG:** retrieve similar past complaints to help the model decide.
- **Two-door app:** a customer view (submit and track) and a manager view (all 4 tabs).
- **Free hosting** on Render for a live link.

---

**Built with** Python 3.12, uv, scikit-learn, Hugging Face Transformers, Ollama, OpenAI / Anthropic / Gemini APIs, Pydantic, SQLite and Gradio. Made as a portfolio project after Weeks 1 to 4 of Ed Donner's *LLM Engineering* course.

MIT License
