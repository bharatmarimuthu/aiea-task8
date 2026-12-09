# Task 8: Logic-LM in LangChain, with RAG, on my own inference engine

This repo reimplements **Logic-LM** (Pan et al., 2023, [arXiv:2305.12295](https://arxiv.org/abs/2305.12295)) as a **LangChain** pipeline. It is the same paper I reimplemented in Task 5. Two things are new:

1. **RAG:** before the LLM writes Prolog, a retriever pulls the knowledge-base clauses most relevant to the question and puts them in the prompt.
2. **My engine as the solver:** goals are proved by `fol_bc`, the backward chainer I wrote in Task 7, instead of SWI-Prolog.

For each yes/no question the output is **a query, true or false, and a logical inference trace**:
- a proof tree (which facts and rules deduced the goal) when the answer is true,
- the CALL/EXIT/FAIL trace showing every branch failing when it is false.

```
$ python -m fol_bc kb/gym.pl --nl "Is the bicep curl an isolation exercise?"
Question: Is the bicep curl an isolation exercise?
Query: isolation_exercise(bicep_curl)
Answer: true
Trace:
isolation_exercise(bicep_curl)   [rule: isolation_exercise(E) :- exercise(E), \+compound_exercise(E).]
  exercise(bicep_curl)   [rule: exercise(E) :- requires_equipment(E,_G1_122).]
    requires_equipment(bicep_curl,dumbbell)   [fact]
  \+compound_exercise(bicep_curl)   [negation as failure: no proof found]
```

## Tutorial

### 1. Set up

You need [Ollama](https://ollama.com) running locally, and SWI-Prolog if you want the cross-check test.

```bash
conda create -n task8 python=3.12 -y && conda activate task8
pip install -r requirements.txt
ollama pull llama3.2           # chat model (formulates the Prolog goal)
ollama pull nomic-embed-text   # embedding model (RAG retriever)
```

### 2. The knowledge base: `kb/gym.pl`

This is my gym KB from Tasks 4-7, cut down to fit the task's size limits: **17 facts and 10 rules**.
- **Facts:** `requires_equipment/2`, `targets/2`, and the base case of `member/2`.
- **Rules:** `exercise`, `compound_exercise`, `isolation_exercise` (uses negation as failure), `muscle_workout`, `possible_exercises`, `bodyweight_exercise`, `upper_body_exercise`, `home_workout` (3 hops), `push_pull_pair`, and the recursive `member` clause.

Each rule has a `%% gloss` comment in plain English. The retriever indexes that gloss together with the clause.

### 3. How the chain works (`logic_lm_lc/`)

| Logic-LM stage | LangChain piece | File |
|---|---|---|
| (new) RAG context | `InMemoryVectorStore` + `OllamaEmbeddings(nomic-embed-text)`; `as_retriever(k=8)`; one `Document` per clause | `retriever.py`, `kb.py` |
| Problem formulation | `ChatPromptTemplate` (predicate list + retrieved clauses + few-shot examples) `| ChatOllama(llama3.2) | StrOutputParser | clean_goal` | `prompts.py`, `chain.py` |
| Symbolic reasoner | `fol_bc.KB.ask(goal)`, wrapped as a `RunnableLambda` and as a LangChain `@tool` (`prove_goal`) | `solver.py` |
| Self-refinement | if the goal does not parse, or calls an unknown predicate, the error message goes back to a refine prompt; up to 3 rounds | `chain.py` |
| Result interpreter | Pydantic `InferenceResult(goal, answer, trace, rounds, ...)` | `chain.py` |

The composed chain (`build_chain`) reads almost exactly like the paper's figure:

```python
retrieve  = RunnableParallel(question=RunnablePassthrough(), context=retriever | format_docs)
formulate = formulate_prompt() | llm | StrOutputParser() | RunnableLambda(clean_goal)
chain     = retrieve | RunnablePassthrough.assign(goal=formulate) | RunnableLambda(solve_and_self_refine)
```

The solver raises the same kinds of errors SWI-Prolog does, for example `procedure upper_body/1 does not exist` or `syntax error: expected ')'`. That matters because Logic-LM's self-refinement step learns from those messages.

### 4. Run it

```bash
# through the engine's own CLI (the LangChain integration)
python -m fol_bc kb/gym.pl --nl "Is the plank a good home workout?"
# the engine on a plain Prolog goal, as in Task 7
python -m fol_bc kb/gym.pl "home_workout(X)" --proof
# the chain directly, showing what the retriever found
python -m logic_lm_lc "Do the bench press and the pull up make a push-pull pair?" --show-context
# ablations: whole KB in the prompt, or only the predicate list
python -m logic_lm_lc "Is the pull up an upper body exercise?" --context full
```

Use it from Python:

```python
from logic_lm_lc import build_chain, prove_goal
result = build_chain().invoke("Is the push up an isolation exercise?")
print(result.answer, result.goal)
print(result.trace)
prove_goal.invoke({"goal": "muscle_workout(glutes, barbell, E)"})   # the engine as a LangChain tool
```

### 5. Test and evaluate

```bash
pytest -q              # 37 offline tests (fake LLM and fake embeddings; no Ollama needed)
python eval.py --mode all
```

**`pytest`** covers:
- the KB size limits,
- the clause-to-Document split,
- all 16 gold goals proved by `fol_bc`, with the gold labels cross-checked against SWI-Prolog,
- proof and FAIL traces,
- SWI-style error messages,
- the whole chain with LangChain's `FakeListChatModel`, including a self-refinement fix and giving up after 3 rounds,
- the retriever plumbing.

**`eval.py`** runs `data/gym_test.json` (16 yes/no questions, 1-3 hops, 9 true and 7 false) in four modes:
- `logic-lm-rag`
- `logic-lm-full`
- `logic-lm-none`
- `direct`

It saves per-question goals and traces to `outputs/`.

### Results (llama3.2, 16 questions)

| Mode | Accuracy |
|---|---|
| Logic-LM + RAG | 88% |
| Logic-LM, predicate list only | 88% |
| Logic-LM, whole KB in prompt | 62% |
| Direct LLM answer | 75% |

## Layout

```
fol_bc/        Task 7 backward chainer (copied), plus the --nl flag in __main__.py
logic_lm_lc/   the LangChain Logic-LM pipeline: kb, retriever, prompts, solver, chain
kb/gym.pl      knowledge base (17 facts, 10 rules)
data/          test questions with gold goals and labels
eval.py        live evaluation
tests/         offline pytest suite
outputs/       eval results (JSON)
```
