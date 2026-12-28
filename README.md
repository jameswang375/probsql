# Extending SQL with Probabilistic Queries

Plain SQL can only query and perform computations on databases. Here, we extend SQL to jointly query and compute both from databases and a type of AI model called tabular foundation models.

SQL can sum, filter and join etc., but it cannot answer questions like "what is this value likely to be?". To illustrate the usefulness of such a concept, people working in medicine could query what the probability of a patient getting heart disease is based on their medical data, what their expected blood pressure would be, or the chance that their cholesterol would be above a certain number etc. You could achieve this through traditional machine learning means or using generative AI, but that involves using models outside of the SQL workflow. Additionally, you risk the possibility that generative AI will [hallucinate and not get it right](https://priorlabs.ai/blog-posts/manifesto), and dedicating traditional machine learning efforts to achieve this functionality would take a lot of effort to get right.

This project enables probabilistic querying by extending SQL with a few probabilistic keywords. A query can ask for a prediction, a range around it, or the chance that a value is above a threshold. The answers come back as ordinary columns, so filtering, sorting and grouping are all valid. This allows users to utilize these new functionalities generally only achievable through AI/Bayesian methods, purely by writing SQL. The underlying AI engine that makes this possible are tabular foundation models, which are designed for structured data. In short, think of them as LLMs designed for tables (although they aren't LLMs, but they are transfomer-based with neural nets/attention and such). 

```sql
SELECT home_id,
       PREDICTION OF cost AS estimate,
       PREDICTION LOW 0.9 OF cost AS low,
       PREDICTION HIGH 0.9 OF cost AS high
FROM homes
WHERE (PROBABILITY OF cost > 300000) > 0.8
```

A natural language layer and a chat interface sit on top (text-to-SQL), so a question like "Which homes are worth more than $300000?" is translated into SQL like the above and run. This feature opens up the project to non-technical users, or people unfamiliar with SQL, to be able to retrive queries they would like answered.

## Key Ideas

**Predictions with uncertainty.** A prediction is more useful when it says how likely different outcomes are. Instead of "$310k", a query can return a range ("probably between $260k and $370k") or a probability ("85% chance it is worth more than $300k").

**Tabular foundation model.** A model pretrained once on a very large number of synthetic tables that serves as our prior. Given a new table and performing **in-context learning**, it makes predictions without being trained on that table. This is significantly more flexible than traditional machine learning where you have to train again on datasets. Interested in learning more? Here is a nice read on [Tabular Foundation Models](https://tabularfoundationmodels.com/).

## The four constructs/new SQL syntax

Each has a keyword form and an equivalent function form. Both work.

| Keyword form | Function form | Returns |
|---|---|---|
| `PREDICTION OF price` | `PSQL_PREDICT(price)` | The median prediction |
| `PREDICTION LOW 0.9 OF price` | `PSQL_LOW(price, 0.9)` | The low end of a 90% range |
| `PREDICTION HIGH 0.9 OF price` | `PSQL_HIGH(price, 0.9)` | The high end of a 90% range |
| `(PROBABILITY OF price > 300000)` | `PSQL_PROBABILITY(price > 300000)` | The chance the value is above (or, with `<`, below) the number |

They can be used in `SELECT`, `WHERE`, `GROUP BY`, `HAVING` and `ORDER BY`. `PROBABILITY OF` must be wrapped in parentheses.


Workflow:
question in natural language that an LLM translates as SQL (optional) ->
SQL text -> parse into abstract syntax tree -> find PSQL_* calls -> plan -> run the model
         -> turn the grid into columns -> rewrite the query -> DuckDB runs plain SQL


## Design Decisions

**Functional core, imperative shell:** Decisions are made in pure functions that take plain data and return plain data. Side effects sit at the edge: reading tables from DuckDB, calling TabICL, registering tables, and calling the LLM. This keeps the logic easy to read on its own and means changes are confined to one function, an important benefit from functional programming.

**A swappable model interface:** `PredictiveModel` defines what any backend must do: take rows with known values, and return a quantile grid for new rows. The base class checks inputs and outputs (shape, finite values, sorted rows, matching columns), so every backend gets the same checks. This allows users to swap any tabular foundation model they want for the backend.

**Only a SQL interface:** By designing this project to have a purely SQL-only interface, we improve accuracy because SQL statements have exactly one meaning, whereas natural language can have a lot of room for ambguity and interpretation, for example. In addition, there are no additional layers for this workflow, which prevents the potential for meaning to be lost between layers. Another benefit from this simple design is that work stays in one place, meaning there are fewer moving parts and that there are no separate services to call, which improves performance and is easier to debug.

## Install and run

```bash
pip install -e ".[ui]"
export OPENAI_API_KEY="your-key"
streamlit run streamlit_app.py
```

The first model use downloads the TabICL checkpoint, so it needs internet access. Change MODEL in streamlit_app.py to any LLM you would like to use.

## Performance

**The demo runs on CPU, on a small table:** The streamlit app sets `device="cpu"`. It was only tested on a 10-row table on a laptop CPU, where a query took a few seconds. This project also operates under leave-one-out predictions, which fit the model once per row with a known value. Large tables on CPU are not recommended for this demo. Inference will be faster if we use a different method, or we just simply run on a GPU. To try a GPU, pass a different device to the model:

```python
# let TabICL choose automatically (CUDA, then XPU, then MPS, then CPU)
Engine(con=con, model_factory=lambda: TabICLModel(device=None))
```
```python
# or request an NVIDIA GPU explicitly
Engine(con=con, model_factory=lambda: TabICLModel(device="cuda"))
```

## Some technologies used
- sqlglot
- TabICL (tabular foundation model)
- gpt-5.4 (OpenAI API)
- Polars and Pandas (DataFrames)
- DuckDB database