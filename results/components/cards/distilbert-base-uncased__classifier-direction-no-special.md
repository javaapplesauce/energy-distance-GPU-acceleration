# distilbert-base-uncased, direction `classifier-direction-no-special`

**Verdict: clear.** Rule chosen on half of the questions: `entity:PERSON & rare word piece`, true for 9.9% of tokens. On the other half the value separates the tokens where the rule holds from the rest with AUC 0.907, and the rule explains 20.8% of the value's variance (mean z +1.38 where it holds, -0.18 elsewhere). Of all 768 columns, 0.0% separate this rule at least as well; their own verdicts are 339 clear, 427 partial and 2 no clear meaning.

Values are z-scores: mean and standard deviation of every column over the tokens of the test questions. Questions: 7,405 test, 4,358 dev, 85,000 train; 2,150,742 tokens, [CLS] and [SEP] left out; token limit 128. Over all tokens the value has mean -0.03, standard deviation 1.02, range -4.50 to +4.33.

Largest weights (column: weight, after scaling the value to unit variance): 163: -0.055, 539: -0.051, 179: +0.050, 180: +0.048, 151: +0.044, 285: -0.043, 149: +0.043, 123: -0.042, 87: +0.041, 308: -0.041

## 1. Tokens that set it off

### Highest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| +4.330 | `gu` | test | What is the full name of the viral respiratory disease in which Yi [[Gu]]an's research helped to prevent the outbreak of? |
| +4.326 | `##shu` | train | What do Larry Cohen and Wang Xiao[[shu]]ai have in common? |
| +4.312 | `shu` | train | Who is older, Wang [[Shu]]ang or Lionel Messi? |
| +4.289 | `##shu` | train | Who has more scope of profession, Gordon Wiles or Wang Xiao[[shu]]ai? |
| +4.269 | `##ju` | dev | What country of origin does Angel Ce[[ju]]do and Dave Schultz have in common? |
| +4.222 | `##shu` | train | Are Patrick Tam and Wang Xiao[[shu]]ai both film directors? |
| +4.165 | `##shu` | train | Pupi Avati and Wang Xiao[[shu]]ai, have which occupations in common? |
| +4.150 | `gu` | dev | Yi [[Gu]]an's research on the viral respiratory disease allowed the Chinese government to successfully avert which outbreak? |
| +4.100 | `##you` | train | Between Dennis De[[You]]ng and Justin Hayward who has more diverse job experience? |
| +4.082 | `##shu` | train | Which film director is younger, Del Lord or Wang Xiao[[shu]]ai? |
| +4.066 | `xiao` | train | What do Larry Cohen and Wang [[Xiao]]shuai have in common? |
| +4.040 | `yi` | train | What profession is practiced by both Craig Serling and Zhang [[Yi]]mou? |
| +4.037 | `shu` | train | Who was born first, Chanda Rubin or Peng [[Shu]]ai? |
| +4.017 | `lou` | train | Who is older, Claudie Haigneré or Jean-[[Lou]]p Chrétien? |
| +4.014 | `yi` | train | Do Mrinal Sen and Zhang [[Yi]]mou share the same nationality? |
| +4.011 | `##shu` | train | Were both Wang Xiao[[shu]]ai and Justin Reardon producers? |
| +4.007 | `##shu` | train | Was Erich von Stroheim or Wang Xiao[[shu]]ai born first? |
| +3.993 | `##shu` | dev | Are Guang[[shu]]i and Yixing in the same country? |
| +3.960 | `kai` | train | Donald Crisp and Chen [[Kai]]ge, are in which shared professional industry? |
| +3.950 | `chi` | train | Raymond [[Chi]]ao is a faculty member in the physics department of the college that is located in what California county? |
| +3.930 | `##ies` | train | Matt Th[[ies]]sen and Lowell George, both are Americans of which common occupation? |
| +3.926 | `##shu` | train | Between Wang Xiao[[shu]]ai and John English, who co-directed "Drums of Fu Machu"? |
| +3.924 | `##zh` | train | Who was born first out of Tian Zhuang[[zh]]uang and Anthony Mann? |
| +3.913 | `##ig` | train | Dr[[ig]]gers is a surname, it arrives from Celtic descent, and is thought to be a name given to "Dredge Diggers", Driggers can be found in descendants of tri-racial isolate groups such as the Brass Ankles, Lumbee, and which term traditionally applied to one of numerous "tri-racial isolate" groups of the Southeastern United States? |
| +3.896 | `##shu` | train | Are both Wang Xiao[[shu]]ai and Jean-Luc Godard a film director? |
| +3.893 | `fang` | train | Li [[Fang]]hua is an editor of what peer reviewed journal of physics? |
| +3.893 | `jo` | train | Who was born first, Antonius Divitis or [[Jo]]squin des Prez? |
| +3.874 | `##ig` | train | Driggers is a surname, it arrives from Celtic descent, and is thought to be a name given to "Dredge Diggers", Dr[[ig]]gers can be found in descendants of tri-racial isolate groups such as the Brass Ankles, Lumbee, and which term traditionally applied to one of numerous "tri-racial isolate" groups of the Southeastern United States? |
| +3.859 | `##ich` | train | Billy on the Street with Billy E[[ich]]ner is an American comedy game show hosted by Billy Eichner, is an American comedian, actor, writer, and television personality, he's known for playing Craig Middlebrooks, on which comedy sitcom? |
| +3.848 | `xiao` | train | Who has more scope of profession, Gordon Wiles or Wang [[Xiao]]shuai? |

### Lowest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| -4.497 | `the` | train | The 26th Battalion was an infantry battalion of [[the]] Australian Army, the battalion fought at Gallipoli in the latter stages of that campaign, what is the title of the campaign of the First World War that took place on the Gallipoli peninsula (Gelibolu in modern Turkey) in the Ottoman Empire between 25 April 1915 and 9 January 1916? |
| -4.405 | `the` | train | Paulo Sevciuc, is a Brazilian former volleyball player who competed in [[the]] 1972 Summer Olympics, and played on the team which won a silver medal at which event, were held in Winnipeg, Manitoba, Canada, from July 23 to August 6, 1967? |
| -4.314 | `the` | train | Which of the following tennis players captured the singles title at [[the]] 2003 French Open: Mary Joe Fernández or Juan Carlos Ferrero? |
| -4.216 | `the` | train | At [[the]] 2008 french open Katarina Srebotnik defeated an American professional tennis player who was born on what date? |
| -4.165 | `the` | train | Vivian Anderson was an infielder who played in which women's professional baseball league, during [[the]] 1944 season? |
| -4.165 | `the` | train | How many Grand Slam singles titles did the tennis player, who defeated Hana Mandlíková, during [[the]] 1988 Australian Open – Women's Singles, win? |
| -4.164 | `world` | train | The 26th Battalion was an infantry battalion of the Australian Army, the battalion fought at Gallipoli in the latter stages of that campaign, what is the title of the campaign of the First [[World]] War that took place on the Gallipoli peninsula (Gelibolu in modern Turkey) in the Ottoman Empire between 25 April 1915 and 9 January 1916? |
| -4.139 | `the` | train | Ray Shaw (born 27 April 1954) is a former Australian rules footballer who played for Collingwood in [[the]] Victorian Football League (VFL), his two sons also played for Collingwood, one son is Heath Shaw,   a professional Australian rules footballer playing for the Greater Western Sydney Giants in which organization? |
| -4.136 | `the` | train | How many Grand Slam titles were won by the defending champion of [[the]] 1981 US Open - Women's Doubles? |
| -4.133 | `the` | train | The 26th Battalion was an infantry battalion of the Australian Army, the battalion fought at Gallipoli in the latter stages of that campaign, what is the title of the campaign of the First World War that took place on the Gallipoli peninsula (Gelibolu in modern Turkey) in [[the]] Ottoman Empire between 25 April 1915 and 9 January 1916? |
| -4.122 | `tournament` | train | The 2012 Aircel Chennai Open was a 2012 ATP World Tour tennis [[tournament]], played on outdoor hard courts, doubles title went to the Indo-Serb pair of Janko Tipsarević, and which Indian professional tennis player, born on 17 June 1973? |
| -4.110 | `the` | train | Who did Dimitri Lauwers play for in [[the]] 37th men's European Basketball Championship, held by FIBA Europe? |
| -4.100 | `the` | dev | Alan Rait (9 November 1908 – 24 March 1965) was an Australian rules footballer who played for Footscray in [[the]] Victorian Football League (VFL), and also played with which Australian rules football club which last played in the Tasmanian State League, nicknamed "The Demons"? |
| -4.099 | `the` | train | Which team that participated in [[the]] 1922 SAFL Grand Final has the home base located in an inner-western suburb of Adelaide? |
| -4.076 | `war` | train | Josef "Pips" Priller, was a German military aviator in the Luftwaffe during World [[War]] II, a fighter ace credited with 101 enemy aircraft shot down in 307 combat missions, all of his victories were claimed over which location, including 11 four-engine bombers and at least 68 Supermarine Spitfire fighters, a British single-seat fighter aircraft that was used by the Royal Air Force and many other Allied countries before, during and after World War II? |
| -4.053 | `the` | train | What was the nationality of the defending champion at [[the]] Men's Singles tournament of the 2013 BWF World Championships? |
| -4.052 | `tournament` | train | The 1994 US Open was a tennis [[tournament]] played at the USTA National Tennis Center in a city that is the most populous city in the United States, that had a 2016 population of 8,537,673, that was distributed over a land area of what size? |
| -4.046 | `tennis` | train | The 2012 Aircel Chennai Open was a 2012 ATP World Tour [[tennis]] tournament, played on outdoor hard courts, doubles title went to the Indo-Serb pair of Janko Tipsarević, and which Indian professional tennis player, born on 17 June 1973? |
| -4.021 | `in` | train | Paulo Sevciuc, is a Brazilian former volleyball player who competed [[in]] the 1972 Summer Olympics, and played on the team which won a silver medal at which event, were held in Winnipeg, Manitoba, Canada, from July 23 to August 6, 1967? |
| -4.009 | `the` | train | Which round spectacle wearing basketball player played with the Lakers during [[the]] 1947-48 National Basketball League championship ? |
| -4.003 | `the` | train | What professional road bicycle racer from the country known informally as Holland, won one stage in [[the]] 1954 Tour de France? |
| -4.002 | `the` | train | What is the full name for the team that won [[the]] 1990/1991 Eredivisie football championship? |
| -4.002 | `beauty` | train | Leighton Jordan is an American [[beauty]] pageant titleholder from a city located in this county in Georgia? |
| -3.990 | `the` | train | What team is nicknamed El Alma Argentina and was one of three teams to compete in [[the]] 1935 South American Basketball Championship? |
| -3.989 | `miss` | train | In what city was the Miss Universe pageant that [[Miss]] Ecuador 1969 competed in? |
| -3.986 | `miss` | train | What is the 2010 census population of the town at which  [[Miss]] America 2007 was held? |
| -3.983 | `open` | train | Which of the following tennis players captured the singles title at the 2003 French [[Open]]: Mary Joe Fernández or Juan Carlos Ferrero? |
| -3.982 | `the` | train | What nationality was the woman who was first-seeded and won the singles title in [[The]] 1997 Porsche Tennis Grand Prix? |
| -3.972 | `the` | train | The athlete that defeated Martina Hingis in the [[The]] 1999 Italian Open current holds what WTA singles rating? |
| -3.970 | `open` | train | Who won one women's grand slam singles title at the US [[Open]] in 1990, Brian Gottfried or Gabriela Sabatini? |

## 2. Word pieces

Mean z of the 8,573 word pieces that occur at least 20 times.

| highest | mean z | count | lowest | mean z | count |
|---|---|---|---|---|---|
| `##zh` | +2.965 | 59 | `)` | -3.045 | 2860 |
| `yue` | +2.914 | 28 | `ufc` | -2.687 | 93 |
| `##shu` | +2.851 | 43 | `pageant` | -2.660 | 79 |
| `##eis` | +2.644 | 33 | `slam` | -2.359 | 74 |
| `yi` | +2.641 | 60 | `tennis` | -2.264 | 351 |
| `##lick` | +2.591 | 22 | `middleweight` | -2.233 | 45 |
| `ping` | +2.566 | 26 | `mma` | -2.182 | 37 |
| `gel` | +2.542 | 44 | `draft` | -2.167 | 288 |
| `sis` | +2.504 | 32 | `champion` | -2.145 | 279 |
| `hug` | +2.498 | 21 | `boxing` | -2.134 | 127 |
| `liu` | +2.497 | 24 | `welterweight` | -2.122 | 28 |
| `xu` | +2.480 | 21 | `register` | -2.038 | 34 |
| `##aud` | +2.437 | 37 | `heavyweight` | -2.033 | 89 |
| `wen` | +2.436 | 42 | `uefa` | -2.029 | 67 |
| `##cks` | +2.427 | 24 | `tournament` | -1.994 | 205 |
| `mei` | +2.423 | 49 | `eurovision` | -1.980 | 31 |
| `jing` | +2.420 | 24 | `confederate` | -1.952 | 39 |
| `zhu` | +2.413 | 30 | `nba` | -1.938 | 470 |
| `shen` | +2.392 | 20 | `archaeological` | -1.903 | 26 |
| `##cker` | +2.389 | 39 | `afl` | -1.894 | 49 |
| `tian` | +2.388 | 21 | `snooker` | -1.871 | 22 |
| `gui` | +2.379 | 68 | `finals` | -1.867 | 60 |
| `dug` | +2.378 | 31 | `fighter` | -1.862 | 198 |
| `wei` | +2.376 | 122 | `vfl` | -1.848 | 26 |
| `hs` | +2.375 | 28 | `championship` | -1.846 | 467 |
| `##chua` | +2.372 | 21 | `contest` | -1.824 | 73 |
| `##lho` | +2.369 | 20 | `boxer` | -1.820 | 297 |
| `##els` | +2.365 | 43 | `wales` | -1.786 | 230 |
| `jo` | +2.347 | 275 | `historic` | -1.781 | 334 |
| `##uil` | +2.332 | 38 | `australia` | -1.763 | 525 |

## 3. What it detects in a token

AUC: the chance that a token with the property has a higher z than one without. 0.5 is no relation.

| property | share of tokens | AUC | columns at least as strong |
|---|---|---|---|
| pos:ADJ | 5.05% | 0.450 | 45.6% |
| pos:ADP | 10.10% | 0.393 | 25.1% |
| pos:ADV | 1.16% | 0.574 | 35.4% |
| pos:AUX | 4.53% | 0.391 | 38.4% |
| pos:CCONJ | 2.47% | 0.711 | 20.3% |
| pos:DET | 9.44% | 0.228 | 0.8% |
| pos:INTJ | 0.02% | 0.799 | 0.1% |
| pos:NOUN | 16.20% | 0.449 | 47.4% |
| pos:NUM | 2.12% | 0.434 | 47.3% |
| pos:PART | 1.04% | 0.521 | 86.1% |
| pos:PRON | 4.89% | 0.508 | 93.8% |
| pos:PROPN | 25.10% | 0.758 | 0.3% |
| pos:PUNCT | 9.86% | 0.457 | 82.3% |
| pos:SCONJ | 0.65% | 0.647 | 33.2% |
| pos:SYM | 0.07% | 0.398 | 51.7% |
| pos:VERB | 7.27% | 0.443 | 44.3% |
| pos:X | 0.03% | 0.605 | 33.3% |
| entity | 29.35% | 0.679 | 1.4% |
| entity:CARDINAL | 0.56% | 0.541 | 61.6% |
| entity:DATE | 2.65% | 0.370 | 13.4% |
| entity:EVENT | 0.40% | 0.235 | 0.3% |
| entity:FAC | 0.61% | 0.502 | 98.6% |
| entity:GPE | 2.68% | 0.497 | 96.9% |
| entity:LANGUAGE | 0.06% | 0.519 | 93.5% |
| entity:LAW | 0.09% | 0.420 | 18.2% |
| entity:LOC | 0.49% | 0.468 | 68.0% |
| entity:MONEY | 0.03% | 0.498 | 98.4% |
| entity:NORP | 1.51% | 0.403 | 45.7% |
| entity:ORDINAL | 0.43% | 0.423 | 59.1% |
| entity:ORG | 6.91% | 0.548 | 41.3% |
| entity:PERCENT | 0.01% | 0.543 | 76.6% |
| entity:PERSON | 10.60% | 0.893 | 0.0% |
| entity:PRODUCT | 0.22% | 0.605 | 10.9% |
| entity:QUANTITY | 0.10% | 0.533 | 79.2% |
| entity:TIME | 0.04% | 0.572 | 48.4% |
| entity:WORK_OF_ART | 1.97% | 0.644 | 6.0% |
| capitalised | 30.76% | 0.734 | 0.7% |
| function word | 35.39% | 0.372 | 14.7% |
| punctuation | 11.14% | 0.446 | 74.0% |
| number | 2.79% | 0.432 | 41.3% |
| question word | 5.23% | 0.457 | 82.7% |
| continuation piece | 8.13% | 0.833 | 0.0% |

| property | Spearman correlation |
|---|---|
| relative position | -0.003 |
| rarity | +0.371 |

## 4. Properties of the whole question

Each question is summarised by the mean, standard deviation, maximum and minimum of z over its tokens and by the share of its tokens beyond +-2 (tail). Level is tied to the question set (see the last table), so read it within one set.

### all (96,763 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.3% | 0.426 | 0.466 | 0.435 | 0.497 | 0.452 |
| question word: which | 28.4% | 0.464 | 0.567 | 0.500 | 0.411 | 0.528 |
| question word: who | 15.2% | 0.545 | 0.551 | 0.570 | 0.488 | 0.547 |
| question word: whom | 0.7% | 0.514 | 0.621 | 0.557 | 0.475 | 0.495 |
| question word: whose | 0.7% | 0.525 | 0.492 | 0.534 | 0.505 | 0.480 |
| question word: when | 2.9% | 0.417 | 0.470 | 0.410 | 0.472 | 0.449 |
| question word: where | 2.6% | 0.453 | 0.462 | 0.436 | 0.512 | 0.445 |
| question word: why | 0.1% | 0.581 | 0.390 | 0.436 | 0.602 | 0.497 |
| question word: how | 2.7% | 0.509 | 0.502 | 0.480 | 0.509 | 0.449 |
| question word: none | 7.3% | 0.829 | 0.335 | 0.654 | 0.806 | 0.561 |
| type: comparison | 19.4% | 0.852 | 0.400 | 0.671 | 0.790 | 0.569 |
| level: easy | 18.4% | 0.498 | 0.600 | 0.573 | 0.366 | 0.597 |
| level: medium | 58.0% | 0.495 | 0.464 | 0.471 | 0.553 | 0.458 |
| level: hard | 23.6% | 0.508 | 0.465 | 0.478 | 0.540 | 0.476 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.231 | +0.350 | +0.095 | -0.542 | +0.198 |
| n_words | -0.346 | +0.252 | -0.036 | -0.547 | +0.113 |
| n_entities | -0.151 | +0.329 | +0.129 | -0.404 | +0.273 |
| n_PERSON | +0.374 | +0.350 | +0.538 | +0.080 | +0.296 |
| n_ORG | -0.157 | +0.010 | -0.096 | -0.169 | +0.006 |
| n_GPE | -0.156 | +0.082 | -0.056 | -0.210 | +0.078 |
| n_DATE | -0.288 | +0.148 | -0.095 | -0.326 | +0.087 |
| n_NORP | -0.126 | +0.128 | +0.022 | -0.229 | +0.064 |
| n_WORK_OF_ART | -0.005 | +0.014 | -0.007 | -0.063 | -0.043 |
| n_ORDINAL | -0.067 | -0.005 | -0.044 | -0.063 | +0.029 |
| n_CARDINAL | -0.088 | +0.020 | -0.050 | -0.128 | +0.011 |

### test (7,405 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 41.8% | 0.413 | 0.485 | 0.442 | 0.466 | 0.471 |
| question word: which | 25.3% | 0.463 | 0.554 | 0.480 | 0.427 | 0.503 |
| question word: who | 13.9% | 0.583 | 0.521 | 0.581 | 0.536 | 0.561 |
| question word: whom | 0.6% | 0.469 | 0.626 | 0.585 | 0.460 | 0.535 |
| question word: whose | 0.8% | 0.515 | 0.443 | 0.487 | 0.525 | 0.461 |
| question word: when | 2.8% | 0.406 | 0.525 | 0.447 | 0.416 | 0.467 |
| question word: where | 3.2% | 0.448 | 0.496 | 0.451 | 0.493 | 0.448 |
| question word: why | 0.1% | 0.496 | 0.389 | 0.353 | 0.567 | 0.479 |
| question word: how | 3.7% | 0.536 | 0.528 | 0.525 | 0.514 | 0.456 |
| question word: none | 7.7% | 0.798 | 0.347 | 0.640 | 0.776 | 0.545 |
| type: comparison | 20.1% | 0.833 | 0.409 | 0.669 | 0.769 | 0.579 |
| level: easy | 0.0% |  |  |  |  |  |
| level: medium | 0.0% |  |  |  |  |  |
| level: hard | 100.0% |  |  |  |  |  |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.212 | +0.292 | +0.047 | -0.456 | +0.143 |
| n_words | -0.347 | +0.178 | -0.110 | -0.470 | +0.045 |
| n_entities | -0.118 | +0.236 | +0.072 | -0.286 | +0.226 |
| n_PERSON | +0.399 | +0.318 | +0.530 | +0.145 | +0.291 |
| n_ORG | -0.147 | -0.046 | -0.145 | -0.109 | -0.040 |
| n_GPE | -0.157 | +0.037 | -0.088 | -0.163 | +0.028 |
| n_DATE | -0.278 | +0.084 | -0.155 | -0.277 | +0.045 |
| n_NORP | -0.105 | +0.048 | -0.029 | -0.132 | +0.001 |
| n_WORK_OF_ART | -0.003 | +0.003 | -0.019 | -0.043 | -0.062 |
| n_ORDINAL | -0.024 | -0.053 | -0.046 | +0.011 | +0.011 |
| n_CARDINAL | -0.090 | -0.024 | -0.083 | -0.088 | -0.024 |

### dev (4,358 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.4% | 0.423 | 0.458 | 0.433 | 0.503 | 0.456 |
| question word: which | 27.9% | 0.464 | 0.558 | 0.490 | 0.415 | 0.518 |
| question word: who | 15.4% | 0.553 | 0.581 | 0.597 | 0.473 | 0.562 |
| question word: whom | 0.8% | 0.510 | 0.525 | 0.525 | 0.539 | 0.440 |
| question word: whose | 0.5% | 0.573 | 0.569 | 0.652 | 0.494 | 0.585 |
| question word: when | 2.9% | 0.404 | 0.444 | 0.389 | 0.484 | 0.443 |
| question word: where | 2.5% | 0.453 | 0.453 | 0.429 | 0.522 | 0.447 |
| question word: why | 0.0% | 0.595 | 0.188 | 0.246 | 0.693 | 0.244 |
| question word: how | 3.0% | 0.483 | 0.523 | 0.483 | 0.495 | 0.483 |
| question word: none | 7.6% | 0.821 | 0.351 | 0.641 | 0.778 | 0.534 |
| type: comparison | 19.7% | 0.849 | 0.385 | 0.656 | 0.798 | 0.539 |
| level: easy | 19.9% | 0.502 | 0.599 | 0.580 | 0.373 | 0.587 |
| level: medium | 63.2% | 0.497 | 0.456 | 0.462 | 0.567 | 0.455 |
| level: hard | 16.9% | 0.503 | 0.461 | 0.473 | 0.534 | 0.476 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.239 | +0.381 | +0.109 | -0.563 | +0.222 |
| n_words | -0.350 | +0.292 | -0.013 | -0.573 | +0.146 |
| n_entities | -0.153 | +0.361 | +0.146 | -0.420 | +0.300 |
| n_PERSON | +0.367 | +0.353 | +0.534 | +0.067 | +0.289 |
| n_ORG | -0.161 | +0.025 | -0.087 | -0.180 | +0.018 |
| n_GPE | -0.161 | +0.065 | -0.074 | -0.205 | +0.069 |
| n_DATE | -0.284 | +0.185 | -0.065 | -0.344 | +0.124 |
| n_NORP | -0.110 | +0.156 | +0.046 | -0.229 | +0.080 |
| n_WORK_OF_ART | +0.001 | +0.014 | -0.006 | -0.055 | -0.039 |
| n_ORDINAL | -0.074 | +0.020 | -0.037 | -0.075 | +0.055 |
| n_CARDINAL | -0.106 | +0.045 | -0.045 | -0.163 | +0.043 |

### train (85,000 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.1% | 0.427 | 0.465 | 0.435 | 0.500 | 0.450 |
| question word: which | 28.7% | 0.464 | 0.568 | 0.502 | 0.409 | 0.530 |
| question word: who | 15.3% | 0.541 | 0.552 | 0.567 | 0.486 | 0.544 |
| question word: whom | 0.7% | 0.519 | 0.626 | 0.557 | 0.472 | 0.495 |
| question word: whose | 0.7% | 0.524 | 0.495 | 0.534 | 0.503 | 0.478 |
| question word: when | 3.0% | 0.419 | 0.467 | 0.408 | 0.477 | 0.448 |
| question word: where | 2.6% | 0.453 | 0.459 | 0.436 | 0.512 | 0.445 |
| question word: why | 0.0% | 0.601 | 0.407 | 0.471 | 0.602 | 0.518 |
| question word: how | 2.6% | 0.507 | 0.499 | 0.475 | 0.508 | 0.447 |
| question word: none | 7.2% | 0.832 | 0.334 | 0.657 | 0.810 | 0.564 |
| type: comparison | 19.3% | 0.854 | 0.400 | 0.672 | 0.792 | 0.570 |
| level: easy | 19.9% | 0.498 | 0.599 | 0.572 | 0.366 | 0.598 |
| level: medium | 62.8% | 0.496 | 0.453 | 0.464 | 0.568 | 0.448 |
| level: hard | 17.3% | 0.509 | 0.467 | 0.479 | 0.538 | 0.476 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.232 | +0.352 | +0.098 | -0.547 | +0.200 |
| n_words | -0.346 | +0.255 | -0.032 | -0.551 | +0.116 |
| n_entities | -0.154 | +0.334 | +0.132 | -0.412 | +0.275 |
| n_PERSON | +0.372 | +0.353 | +0.539 | +0.076 | +0.297 |
| n_ORG | -0.158 | +0.014 | -0.093 | -0.173 | +0.008 |
| n_GPE | -0.156 | +0.086 | -0.053 | -0.214 | +0.082 |
| n_DATE | -0.289 | +0.150 | -0.092 | -0.328 | +0.087 |
| n_NORP | -0.129 | +0.132 | +0.024 | -0.235 | +0.067 |
| n_WORK_OF_ART | -0.005 | +0.015 | -0.006 | -0.065 | -0.042 |
| n_ORDINAL | -0.070 | -0.003 | -0.044 | -0.068 | +0.029 |
| n_CARDINAL | -0.087 | +0.022 | -0.048 | -0.129 | +0.012 |

### Type and level of the questions in each set

| set | questions | type | level |
|---|---|---|---|
| test | 7,405 | bridge 5,918, comparison 1,487 | hard 7,405 |
| dev | 4,358 | bridge 3,501, comparison 857 | easy 867, hard 735, medium 2,756 |
| train | 85,000 | bridge 68,603, comparison 16,397 | easy 16,899, hard 14,743, medium 53,358 |

## 5. Tested description

123 candidate rules, each holding and failing for at least 1% of the tokens in each half. The rule with the AUC furthest from 0.5 on 1,077,368 tokens (first row) was scored on the other 1,073,374. Verdict: clear if the held-out AUC is at least 0.8 or at most 0.20, partial from 0.65 or down to 0.35, otherwise no clear meaning. The runners-up and the rule that explains most variance are context; they do not enter the verdict.

|  | rule | share of tokens | AUC when chosen | held-out AUC | held-out variance explained | mean z where true | mean z where false |
|---|---|---|---|---|---|---|---|
| chosen | `entity:PERSON & rare word piece` | 9.9% | 0.905 | 0.907 | 20.8% | +1.38 | -0.18 |
| runner-up | `entity:PERSON & capitalised` | 10.0% | 0.905 | 0.907 | 21.0% | +1.38 | -0.19 |
| runner-up | `pos:PROPN & entity:PERSON` | 10.1% | 0.897 | 0.899 | 20.4% | +1.35 | -0.19 |
| runner-up | `entity:PERSON & continuation piece` | 3.4% | 0.893 | 0.894 | 7.5% | +1.45 | -0.08 |
| runner-up | `entity:PERSON` | 10.6% | 0.891 | 0.894 | 20.5% | +1.32 | -0.19 |
| most variance | `entity:PERSON & capitalised` | 10.0% | 0.905 | 0.907 | 21.0% | +1.38 | -0.19 |
