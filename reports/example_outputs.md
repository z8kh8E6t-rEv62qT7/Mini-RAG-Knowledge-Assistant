# Example Outputs

The snippets below were captured from the implemented CLI on the default configuration.

## Successful Grounded Answer

Command:

```bash
.venv/bin/python -m src.main --question "Which NFL team won Super Bowl 50?"
```

Output excerpt:

```text
Question: Which NFL team won Super Bowl 50?

Top Retrieved Evidence:
[1] Super_Bowl_50 | chunk 0 | score=0.7325
[2] Super_Bowl_50 | chunk 10 | score=0.6094
[3] Super_Bowl_50 | chunk 30 | score=0.6071

Answer:
Super Bowl 50 was an American football game to determine the champion of the National Football League (NFL) for the 2015 season. The American Football Conference (AFC) champion Denver Broncos defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title.
Citations: Super_Bowl_50 | chunk 0
```

## Evidence-Insufficient Abstention

Command:

```bash
.venv/bin/python -m src.main --question "What is the capital of France?"
```

Output excerpt:

```text
Question: What is the capital of France?

Top Retrieved Evidence:
[1] Warsaw | chunk 12 | score=0.3062
[2] Warsaw | chunk 16 | score=0.2862
[3] Warsaw | chunk 11 | score=0.2831

Answer:
I cannot answer confidently from the retrieved material because the available evidence is too weak or not specific enough.
Citations: Warsaw | chunk 12, Warsaw | chunk 16, Warsaw | chunk 11
```

## Recall@3 Evaluation

Command:

```bash
.venv/bin/python -m src.main --evaluate
```

Output excerpt:

```text
Evaluation Summary:
Total questions: 1000
Hits@3: 816
Recall@3: 0.8160

Representative Hits:
- Which NFL team represented the AFC at Super Bowl 50?
  Retrieved: Super_Bowl_50 | chunk 0, Super_Bowl_50 | chunk 1, Super_Bowl_50 | chunk 10
- Which NFL team represented the NFC at Super Bowl 50?
  Retrieved: Super_Bowl_50 | chunk 0, Super_Bowl_50 | chunk 10, Super_Bowl_50 | chunk 3
- Where did Super Bowl 50 take place?
  Retrieved: Super_Bowl_50 | chunk 0, Super_Bowl_50 | chunk 2, Super_Bowl_50 | chunk 1

Representative Misses:
- What day was the game played on?
  Retrieved: Super_Bowl_50 | chunk 22, Super_Bowl_50 | chunk 24, Super_Bowl_50 | chunk 19
- Which Carolina Panthers player was named Most Valuable Player?
  Retrieved: Super_Bowl_50 | chunk 5, Super_Bowl_50 | chunk 4, Super_Bowl_50 | chunk 26
- What year was the Carolina Panthers franchise founded?
  Retrieved: Super_Bowl_50 | chunk 3, Super_Bowl_50 | chunk 4, Super_Bowl_50 | chunk 5
```
