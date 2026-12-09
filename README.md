# Elder Trading Assistant

A final project for the GenAI class. The app combines a retrieval-augmented chatbot about Alexander Elder's trading ideas with Elder's indicator rules, position-sizing and portfolio risk tools, and a backtest of a Triple Screen system on stock and crypto prices.

> Educational use only. The app describes what Elder's rules say and what past prices show. It is not financial advice, and trading can lose money.

## Team and division of work

| Member | Responsibility |
|---|---|
| Mrudul Mettukuru | Trading logic: indicators, Triple Screen, buy-stop and trailing-stop simulation, backtest, Plotly charts |
| Jayashree | Timing topic: question and answer pairs on entry timing and the Force Index |
| Niharika | Risk management topic: question and answer pairs on the 2% Rule and money management |
| Aditya | Adaptability topic: question and answer pairs on trends, ranges, and system adaptation |
| Di | Psychology topic: question and answer pairs on discipline and emotion |
| Team | Dataset consolidation, Streamlit interface, testing, and this README |

Replace the table with your team's actual roles before submitting.

## What the app does

**1. Chatbot (retrieval-augmented generation)**
- Answers questions about Elder's methods from 675 stored question and answer pairs.
- Refuses questions outside the material instead of guessing.
- Shows the stored passage behind each reply.
- Gives a principles-based answer to trade and risk questions, plus a rule-based readout for a named ticker. It never says buy or sell.

**2. Commands**
- `help`: lists what the bot can do.
- `/check TICKER`: Elder's readout for a ticker, covering market state, Impulse bar, Elder-ray, Force Index, stochastic, channel position, divergences, the Triple Screen, and a backtest.
- `/size ACCOUNT ENTRY STOP [RISK%]`: position size under Elder's 2% Rule.

**3. Dashboard**
- A summary header with the close, the day's change, market state, Triple Screen count, and entry signal.
- **Chat:** the chatbot, with example questions and a source panel.
- **Indicators:** panels for trend, Triple Screen checklist, Elder-ray, stochastic, channel, divergences, and Force Index.
- **Position sizing:** the 2% Rule for one trade.
- **Portfolio (6%):** an editable table of open positions, with total open risk checked against Elder's 6% limit.
- **Backtest:** performance metrics and an interactive Plotly chart comparing the strategy with buy and hold.

## Elder's methods covered

| Method | How it's implemented |
|---|---|
| Triple Screen | Weekly trend (13-week EMA), daily RSI crossing above 50, and a rising MACD histogram. The entry is set by the buy-stop option, and the exit uses the 15-day EMA, a broken weekly trend, or RSI above 53. |
| Buy-stop entry | An entry signal on day t places a stop at day t's high. The trade fills on day t+1 if the price reaches that level, at the higher of the open or the stop. Togglable in the sidebar. |
| Two-bar trailing stop | While holding, the stop sits at the lower of the last two lows. A low at or below it exits at the stop, or at the open if the market gaps through. Togglable in the sidebar. |
| Impulse System | 13-day EMA and MACD histogram, giving a green, red, or blue bar with the long and short rule for each. |
| Elder-ray | Bull and bear power against the 13-day EMA, with buying and selling signals in trend. |
| Force Index | 2-day and 13-day smoothed price change times volume. Unavailable for tickers without volume data. |
| Stochastic | %K (14) and %D (3), with overbought above 80 and oversold below 20. |
| Channels | The 13-day EMA with bands at ±3%. The readout shows whether price is above, inside, or below the channel. |
| Divergences | Bullish and bearish divergence between price swing points and the MACD histogram, and the Force Index, on the last 60 bars. Swing points must be confirmed by two bars on each side. |
| 2% Rule | Maximum loss per trade and the share count that respects it. |
| 6% rule | Total open risk across the portfolio, checked against 6% of the account. |
| Trend and range | Market state from the weekly trend and the 200-day EMA. |
| Psychology, three Ms, record-keeping | Explained from the stored answers only. The app cannot apply these to charts. |

### Not implemented
- Psychology, the three Ms, and record-keeping are explained from the stored answers. The app does not apply them to data.
- Divergences are a rule-based approximation. Other chart-reading methods Elder describes are not automated.

## Models used

| Component | Model or library | Role |
|---|---|---|
| Embeddings | `sentence-transformers/paraphrase-MiniLM-L6-v2` | Turns each question and answer into a 384-number vector |
| Vector index | FAISS (`IndexFlatIP`) | Finds the closest stored pairs by cosine similarity |
| Generator | `google/flan-t5-base` | Writes the reply from the retrieved passages |
| Market data | yfinance (Yahoo Finance) | Daily prices from 2018 |
| Interface | Streamlit, Plotly | Web app and charts |

## Retrieval-augmented generation (RAG)

The chatbot answers questions about Alexander Elder's trading methods using retrieval-augmented generation. Instead of relying on what the language model happens to know, the app first finds the most relevant passages from a curated source, then has the model write an answer from those passages only. This keeps replies tied to the team's material and makes every answer traceable to a stored source.

### Why RAG

A language model on its own can produce fluent answers that are wrong or invented, and it can't cite where a claim came from. RAG addresses both problems. The model is limited to the passages we supply, so the answer's content is set by our data, and the stored source can be shown next to the reply. For a project about a specific author's ideas, that grounding matters more than general fluency.

### The knowledge base

The source is a set of 675 question and answer pairs written by the team from Elder's material. Each pair has a topic label (timing, risk management, adaptability, psychology, or strategy development) and a source column for citations.

Preparation steps:
- The team's Excel workbook was consolidated into one table. The Timing sheet had question and answer merged into one cell, so it was split at the first question mark.
- Citation tags such as bracketed page references were moved into a separate source column, so they don't appear in the answers.
- Exact duplicate pairs were removed. Questions that appeared in more than one sheet with different answers were kept, since each answer adds detail.

### Chunking

Each stored pair is one chunk: the question and its answer joined together. We chose this over splitting long text into fixed-size pieces because each pair is already a self-contained unit of knowledge. A chunk that holds only half of an answer would lose its meaning, and fixed-size splitting would cut across pairs. Keeping the question inside the chunk also means a user's question matches the chunk's wording directly.

### Embedding and indexing

Each chunk is converted into a 384-number vector by `paraphrase-MiniLM-L6-v2`, a sentence-embedding model. Vectors are normalised to unit length, so a dot product between two vectors equals their cosine similarity. This measures how close the meanings are, rather than how many words they share. The vectors are stored in a FAISS index using inner-product search (`IndexFlatIP`). A flat index compares the query against every chunk, which is exact and fast enough for 675 entries. The index is built once per app start and cached, so it isn't rebuilt on every question.

### Retrieval

When a user asks something, the question is embedded the same way and compared with all stored chunks. The five highest-scoring chunks are returned. Five gives the model enough context to cover the main points without overloading its input.

### Refusal

Retrieval always returns five results, even for unrelated questions, so the app needs a rule for when a match is too weak to use. For non-trading questions, if the best score is below 0.35, the app returns a fixed reply saying the question is outside the material. This prevents the model from answering questions about, say, the weather by stretching an unrelated passage. Trading questions skip this check, because they're handled with principles even when the wording doesn't match a stored pair closely.

### Generation

The five passages are placed in a prompt with three instructions: use only the context, answer in three to five complete sentences, and never tell the user to buy, sell, or hold anything. The generator is `google/flan-t5-base`, a text-to-text model that follows instructions well. Beam search with four beams and a repetition limit keeps the output coherent. Trade and risk questions get an added instruction to name the relevant principles and note that any trade can lose money.

### Guardrails

Two checks sit around the generator:
- **Advice filter:** a pattern match looks for phrases such as "you should buy" or "sell it now." If one appears, the reply is replaced with a fixed statement of Elder's approach.
- **Source display:** when the best match scores at least 0.6, the stored question and answer are shown beneath the reply in a source panel, so the user can check the claim against the original.

### Limits of this design

- The chatbot can only answer what the 675 pairs cover. A question about a topic outside the dataset will be refused or answered from a loosely related passage.
- A small generator can drift from the passages or repeat itself. The prompt and length limits reduce this, but they don't remove it.
- Paraphrases of the same answer add ways to phrase a question, not new knowledge, so the coverage ceiling is set by the stored answers.

## Setup

1. Clone the repository and open the folder.
2. Create a virtual environment and activate it:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
4. Run the app:
   ```
   python -m streamlit run app.py
   ```
5. Open http://localhost:8501.

The first chat question takes a minute or two while the models load. A GPU is used automatically when one is available.

## Project files

- `app.py`: the full app (chatbot, indicators, position sizing, portfolio risk, backtest)
- `qa_dataset.csv`: the question and answer pairs the chatbot searches
- `requirements.txt`: the Python packages needed
- `README.md`: this guide

## Limits

- The chatbot answers only from the stored pairs, so its coverage is limited to what the team wrote.
- The Triple Screen uses daily bars and simulated fills. Real execution can differ, especially for gaps and thin markets.
- Yahoo Finance data can change, so backtest figures may differ slightly over time. Record the run date in any report.
- Past results do not predict the future, and these rules have not reliably predicted price moves.

## Evaluation

The evaluation plan is pending and will be added once the tests are run. It will cover retrieval accuracy against a hand-built answer key, the correctness of sample replies, and the backtest comparison across the buy-stop and trailing-stop options.