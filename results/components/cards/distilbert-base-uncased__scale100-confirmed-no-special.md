# distilbert-base-uncased: scale100-confirmed

| card | verdict | rule | share of tokens | AUC when chosen | held-out AUC | held-out variance explained | mean z where true | mean z where false | columns at least as strong |
|---|---|---|---|---|---|---|---|---|---|
| [col179-no-special](distilbert-base-uncased__col179-no-special.md) | partial | `entity & punctuation` | 1.1% | 0.215 | 0.219 | 1.5% | -1.24 | -0.02 | 1.3% |
| [col545-no-special](distilbert-base-uncased__col545-no-special.md) | clear | `pos:PUNCT & last third of the question` | 6.1% | 0.864 | 0.864 | 9.2% | +1.18 | -0.12 | 3.6% |
| [classifier-direction-no-special](distilbert-base-uncased__classifier-direction-no-special.md) | clear | `entity:PERSON & rare word piece` | 9.9% | 0.905 | 0.907 | 20.8% | +1.38 | -0.18 | 0.0% |
| [difference-pattern-no-special](distilbert-base-uncased__difference-pattern-no-special.md) | clear | `entity:PERSON & capitalised` | 10.0% | 0.904 | 0.905 | 19.2% | +1.30 | -0.17 | 0.0% |
