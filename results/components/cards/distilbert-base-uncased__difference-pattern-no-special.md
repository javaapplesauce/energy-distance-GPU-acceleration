# distilbert-base-uncased, direction `difference-pattern-no-special`

**Verdict: clear.** Rule chosen on half of the questions: `entity:PERSON & capitalised`, true for 10.0% of tokens. On the other half the value separates the tokens where the rule holds from the rest with AUC 0.905, and the rule explains 19.2% of the value's variance (mean z +1.30 where it holds, -0.17 elsewhere). Of all 768 columns, 0.0% separate this rule at least as well; their own verdicts are 339 clear, 427 partial and 2 no clear meaning.

Values are z-scores: mean and standard deviation of every column over the tokens of the test questions. Questions: 7,405 test, 4,358 dev, 85,000 train; 2,150,742 tokens, [CLS] and [SEP] left out; token limit 128. Over all tokens the value has mean -0.02, standard deviation 1.01, range -4.78 to +3.26.

Largest weights (column: weight, after scaling the value to unit variance): 545: +0.044, 237: -0.036, 196: +0.035, 179: +0.034, 608: +0.033, 87: +0.032, 251: +0.032, 733: +0.032, 681: +0.030, 369: +0.030

## 1. Tokens that set it off

### Highest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| +3.258 | `hey` | train | Who has more letters in their middle name out of Margaret Laurence and Paul [[Hey]]se? |
| +3.218 | `hey` | train | Who has received more critical acclaim, Conrad Aiken or Paul [[Hey]]se? |
| +3.217 | `wei` | train | "You Wanted More" is a 1999 song by the Los Angeles band Tonic that originally appeared in which 1999 teen sex comedy film written by Adam Herz and directed by brothers Paul and Chris [[Wei]]tz, in their directorial film debut? |
| +3.208 | `hey` | train | Were both Paul [[Hey]]se and James Baldwin writers? |
| +3.193 | `lei` | train | What profession do Claude Lelouch and Danny [[Lei]]ner have in common? |
| +3.192 | `wei` | train | What  teen sex comedy film written by Adam Herz and directed by brothers Paul and Chris [[Wei]]tz, starred an actor best known for her role as Jessica ? |
| +3.186 | `hey` | train | Among two literary figures, Robert Stone and Paul [[Hey]]se, who was born earlier? |
| +3.172 | `##shu` | train | What do Larry Cohen and Wang Xiao[[shu]]ai have in common? |
| +3.138 | `##ibe` | train | Which director is best known for their non-fiction films, Len Wiseman or Lil[[ibe]]t Foster? |
| +3.134 | `##ibe` | train | Who has won more awards for their work, Darren Benjamin Shepherd or Lil[[ibe]]t Foster? |
| +3.131 | `mei` | train | Dieter [[Mei]]er and Boris Blank, along side those artists and bands such as Tuxedomoon and snalefinder, have had videos directed by what Ameircan screenwriter and Director? |
| +3.128 | `hey` | train | Did Paul [[Hey]]se and Joyce Carol Oates live during the same time? |
| +3.127 | `eds` | dev | are  Gay Talese and Russell [[Eds]]on known for working on the same magizines? |
| +3.119 | `paul` | train | Who was born first, Harvey Itano or Linus [[Paul]]ing? |
| +3.117 | `jun` | train | R. G. Springsteen and Zheng [[Jun]]li were both what? |
| +3.114 | `lu` | train | Who had more pseudonyms, Robert [[Lu]]dlum or Clement Greenberg? |
| +3.109 | `##aus` | train | Who has served as Acting United States Attorney for the District of Arizona and as United States Secretary of Homeland Security in their lifetime, Daniel G. Kn[[aus]]s or Janet Napolitano? |
| +3.106 | `sis` | train | Which artist was born first, Herbert Selpin or Andrea [[Sis]]son? |
| +3.099 | `##hu` | train | Is Ye[[hu]]da Amichai or Heinrich Mann from further north? |
| +3.084 | `##shu` | train | Who has more scope of profession, Gordon Wiles or Wang Xiao[[shu]]ai? |
| +3.084 | `ami` | train | Jon [[Ami]]el and Kurt Gerron have what in common? |
| +3.083 | `eds` | train | Are both Russell [[Eds]]on and Jonathan Lethem American? |
| +3.081 | `##ding` | train | Who was born first, Charles Palliser or David Ed[[ding]]s? |
| +3.074 | `xiao` | train | What do Larry Cohen and Wang [[Xiao]]shuai have in common? |
| +3.071 | `##eis` | train | Do writers Gillian Bradshaw and Theodore Dr[[eis]]er share the same nationality? |
| +3.069 | `wei` | train | what does Chuck [[Wei]]n and Edie Sedgwick have in common? |
| +3.064 | `shu` | train | Who is older, Wang [[Shu]]ang or Lionel Messi? |
| +3.059 | `##lei` | train | Randal K[[lei]]ser and Ken Kwapis, are American, and have which common occupation? |
| +3.058 | `##ibe` | train | What do Lil[[ibe]]t Foster and Baltasar Kormákur have in common? |
| +3.051 | `hey` | train | Who was a German writer and translator, Paul [[Hey]]se or Bob Woodward? |

### Lowest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| -4.779 | `the` | train | The 26th Battalion was an infantry battalion of [[the]] Australian Army, the battalion fought at Gallipoli in the latter stages of that campaign, what is the title of the campaign of the First World War that took place on the Gallipoli peninsula (Gelibolu in modern Turkey) in the Ottoman Empire between 25 April 1915 and 9 January 1916? |
| -4.712 | `the` | train | The 1992–93 NBA season was the Bullets' 32nd season in [[the]] National Basketball Association, following the season, which now retired American National Basketball Association basketball player, is the identical twin brother of Horace Grant? |
| -4.703 | `the` | train | The 1996–97 NBA season was the 51st season of [[the]] National Basketball Association (NBA), this season featured the debut of Allen Ezail Iverson, an American former professional basketball player, who played for 14 seasons, in which organization? |
| -4.699 | `the` | train | The 2001–02 NBA season was the Hawks' 53rd season in [[the]] National Basketball Association, and 34th season in Atlanta, in the 2001 NBA draft, the Hawks selected Spain basketball star, Pau Gasol Sáez, a Spanish professional basketball player for the San Antonio Spurs of which organization? |
| -4.667 | `the` | test | The 1966–67 NHL season ended with a win in [[the]] Stanley Cup by the team from which division of the Eastern Conference? |
| -4.631 | `the` | train | The 2006-07 New Orleans/Oklahoma City Hornets season was the team's 5th in [[the]] NBA, the Hornets split their games between the New Orleans Arena and the Ford Center, which multi-purpose indoor arena, located in the city's Central Business District, in New Orleans, Louisiana? |
| -4.628 | `the` | train | The 1996–97 NBA season was the Magic's which ordinal number season, in [[the]] National Basketball Association, after losing Shaquille O'Neal via free agency to the Los Angeles Lakers in the offseason, the Magic signed free agent Gerald Bernard Wilkins, a retired American professional basketball player? |
| -4.621 | `the` | train | The 1991–92 NBA season was the Nets' 25th season in [[the]] National Basketball Association, and 16th season in East Rutherford, New Jersey, following the season, Mookie Blaylock,an American, was traded to the Atlanta Hawks, for which second-year forward? |
| -4.621 | `the` | train | The 1991–92 NBA season was the Hawks' 43rd season in [[the]] National Basketball Association, and 24th season in Atlanta, with a 22–20 record in late January, which American retired professional basketball player who primarily played for the Atlanta Hawks, ruptured his achilles tendon and was out for the remainder of the season? |
| -4.562 | `the` | train | The 1995–96 NBA season was the eighth season for the Miami Heat in [[the]] National Basketball Association, with the addition of who, along with the offseason acquisition of Rex Chapman, a now retired American professional basketball player? |
| -4.546 | `the` | train | Who did Dimitri Lauwers play for in [[the]] 37th men's European Basketball Championship, held by FIBA Europe? |
| -4.535 | `the` | train | The 1992–93 NBA season was the Magic's fourth season in [[the]] National Basketball Association, in December, the team acquired Steve Kerr, an American former professional basketball player and the current head coach, of the which organization? |
| -4.533 | `the` | train | The 2002–03 NBA season was the Wizards' 42nd season in [[the]] National Basketball Association, During the offseason, the Wizards signed which free agent, an American former professional basketball player who played for eight different teams during a 14-year career in the National Basketball Association (NBA)? |
| -4.521 | `the` | train | What Eastern Conference NBA team won the championship round of the 58th season of [[the]] National Basketball Association? |
| -4.514 | `the` | train | Paulo Sevciuc, is a Brazilian former volleyball player who competed in [[the]] 1972 Summer Olympics, and played on the team which won a silver medal at which event, were held in Winnipeg, Manitoba, Canada, from July 23 to August 6, 1967? |
| -4.512 | `the` | train | Which team that participated in [[the]] 1922 SAFL Grand Final has the home base located in an inner-western suburb of Adelaide? |
| -4.511 | `the` | train | The 1989–90 NBA season was the Bulls' 24th season in [[the]] National Basketball Association, despite their solid playoff run last year, the Bulls fired head coach Doug Collins and replaced him with who, a former American professional basketball player, coach and executive in the National Basketball Association (NBA)? |
| -4.509 | `the` | train | The 2000–01 NBA season was the Jazz's 27th season in [[the]] National Basketball Association, and 22nd season in Salt Lake City, Utah, after the retirement of Jeff Hornacek, the Jazz signed free agents John Starks, and who? |
| -4.491 | `the` | train | The 1998–99 NBA season was the Mavericks' 19th season in [[the]] NBA, in the offseason, the Mavericks traded their top draft pick Robert Traylor to the Milwaukee Bucks for which rookie, a German professional basketball player for the Dallas Mavericks of the National Basketball Association (NBA), and considered to be one of the greatest power forwards of all time? |
| -4.477 | `the` | train | Bulla and Dalhousie (also referred to as Bulla-Dalhousie) was an electoral district of [[the]] Victorian Legislative Assembly, it was a rural electorate on the outskirts of Melbourne, and at its abolition included Sunbury, a town located 42.4 km north-west of Melbourne's central business district, in the state of Victoria, in which country? |
| -4.476 | `the` | train | The 1990–91 NBA season was the Rockets' 24th season in [[the]] National Basketball Association, and 20th season in the city of Houston, the Rockets continued to play .500 basketball during the first half of the season as which Nigerian-American former professional basketball player, formerly known as Akeem Olajuwon? |
| -4.463 | `the` | train | The 2013–14 Toronto Raptors season is the 19th season of the franchise, in [[the]] National Basketball Association (NBA), on December 9, 2013 the Raptors traded which American professional basketball player for the San Antonio Spurs of the National Basketball Association (NBA), and drafted eighth overall in the 2006 NBA draft by the Houston Rockets? |
| -4.456 | `the` | train | Osie Leon Wood III (born March 25, 1962), is an American former professional basketball player, was a first round NBA draft pick, during the 1984 NBA draft was the 37th annual draft of [[the]] National Basketball Association (NBA), held in which city? |
| -4.448 | `the` | train | The 2004–05 NBA season season was the 17th season for the Miami Heat in [[the]] National Basketball Association, it signed which free agent, a retired American basketball player whose Hall of Fame career for the Duke Blue Devils is widely regarded as one of the best in National Collegiate Athletic Association (NCAA) history? |
| -4.441 | `the` | train | What was the nationality of the defending champion at [[the]] Men's Singles tournament of the 2013 BWF World Championships? |
| -4.437 | `the` | train | The 1939 Brownlow Medal was the 16th year the award was presented to the player adjudged the fairest and best player during [[the]] Victorian Football League (VFL) home and away season, which Australian rules footballer who played for Collingwood Football Club won the medal by polling how many votes during the 1939 VFL season? |
| -4.436 | `the` | train | The North Melbourne Football Club, nicknamed the Kangaroos, is the fourth oldest Australian rules football club in [[the]] Australian Football League (AFL), it is based at the Arden Street Oval, is a sports oval in North Melbourne, Victoria, in which country? |
| -4.435 | `the` | train | The Louisville Brecks left which city after finishing 19th in [[the]] National Football League in 1923? |
| -4.432 | `the` | train | The Big Three were a trio of basketball players for the San Antonio Spurs of [[the]] National Basketball Association (NBA) from 2002–2016, it consisted of Tim Duncan, Tony Parker, and Manu Ginóbili, an Argentine professional basketball player for the San Antonio Spurs, of which organization? |
| -4.429 | `the` | train | What is the nationality of the player who the Chicago Bulls received in a trade from the Timberwolves in [[the]] 1993-94 NBA season. |

## 2. Word pieces

Mean z of the 8,573 word pieces that occur at least 20 times.

| highest | mean z | count | lowest | mean z | count |
|---|---|---|---|---|---|
| `wei` | +2.263 | 122 | `draft` | -2.444 | 288 |
| `gel` | +2.239 | 44 | `uefa` | -2.374 | 67 |
| `##lick` | +2.219 | 22 | `ufc` | -2.251 | 93 |
| `sis` | +2.191 | 32 | `ncaa` | -2.204 | 199 |
| `schwarz` | +2.159 | 31 | `playoffs` | -2.187 | 20 |
| `##ege` | +2.131 | 32 | `season` | -2.159 | 1831 |
| `katz` | +2.114 | 23 | `valuable` | -2.155 | 33 |
| `eh` | +2.114 | 31 | `afl` | -2.124 | 49 |
| `##kel` | +2.106 | 28 | `championship` | -2.121 | 467 |
| `mei` | +2.091 | 49 | `pageant` | -2.121 | 79 |
| `##eis` | +2.086 | 33 | `fifa` | -2.080 | 96 |
| `##cke` | +2.064 | 32 | `)` | -2.066 | 2860 |
| `herman` | +2.046 | 35 | `bowl` | -2.039 | 337 |
| `loren` | +2.039 | 20 | `nba` | -2.008 | 470 |
| `dunn` | +2.035 | 34 | `cup` | -2.003 | 487 |
| `##tz` | +2.030 | 135 | `tournament` | -1.992 | 205 |
| `gil` | +2.028 | 74 | `nhl` | -1.977 | 123 |
| `rei` | +2.015 | 85 | `finals` | -1.976 | 60 |
| `##zh` | +2.006 | 59 | `overall` | -1.915 | 146 |
| `wen` | +2.001 | 42 | `champion` | -1.913 | 279 |
| `dug` | +2.001 | 31 | `slam` | -1.901 | 74 |
| `##aud` | +2.000 | 37 | `football` | -1.901 | 2859 |
| `##shu` | +1.993 | 43 | `afc` | -1.888 | 20 |
| `##yck` | +1.993 | 20 | `electoral` | -1.882 | 70 |
| `klaus` | +1.987 | 28 | `professional` | -1.878 | 1604 |
| `hug` | +1.984 | 21 | `nfl` | -1.872 | 368 |
| `ami` | +1.982 | 65 | `rugby` | -1.864 | 68 |
| `thom` | +1.981 | 30 | `confederate` | -1.824 | 39 |
| `##ibe` | +1.971 | 50 | `prix` | -1.822 | 181 |
| `##uh` | +1.970 | 34 | `vfl` | -1.797 | 26 |

## 3. What it detects in a token

AUC: the chance that a token with the property has a higher z than one without. 0.5 is no relation.

| property | share of tokens | AUC | columns at least as strong |
|---|---|---|---|
| pos:ADJ | 5.05% | 0.464 | 59.8% |
| pos:ADP | 10.10% | 0.349 | 9.4% |
| pos:ADV | 1.16% | 0.542 | 59.8% |
| pos:AUX | 4.53% | 0.388 | 37.8% |
| pos:CCONJ | 2.47% | 0.763 | 8.9% |
| pos:DET | 9.44% | 0.221 | 0.5% |
| pos:INTJ | 0.02% | 0.809 | 0.1% |
| pos:NOUN | 16.20% | 0.471 | 67.1% |
| pos:NUM | 2.12% | 0.441 | 52.5% |
| pos:PART | 1.04% | 0.398 | 44.3% |
| pos:PRON | 4.89% | 0.498 | 99.5% |
| pos:PROPN | 25.10% | 0.736 | 0.4% |
| pos:PUNCT | 9.86% | 0.508 | 97.0% |
| pos:SCONJ | 0.65% | 0.549 | 77.1% |
| pos:SYM | 0.07% | 0.395 | 49.7% |
| pos:VERB | 7.27% | 0.472 | 69.8% |
| pos:X | 0.03% | 0.608 | 32.7% |
| entity | 29.35% | 0.657 | 3.0% |
| entity:CARDINAL | 0.56% | 0.520 | 79.7% |
| entity:DATE | 2.65% | 0.364 | 11.7% |
| entity:EVENT | 0.40% | 0.203 | 0.0% |
| entity:FAC | 0.61% | 0.442 | 43.8% |
| entity:GPE | 2.68% | 0.460 | 68.4% |
| entity:LANGUAGE | 0.06% | 0.606 | 64.1% |
| entity:LAW | 0.09% | 0.381 | 4.8% |
| entity:LOC | 0.49% | 0.431 | 41.5% |
| entity:MONEY | 0.03% | 0.376 | 25.8% |
| entity:NORP | 1.51% | 0.469 | 84.2% |
| entity:ORDINAL | 0.43% | 0.399 | 45.7% |
| entity:ORG | 6.91% | 0.506 | 90.0% |
| entity:PERCENT | 0.01% | 0.464 | 79.4% |
| entity:PERSON | 10.60% | 0.887 | 0.0% |
| entity:PRODUCT | 0.22% | 0.589 | 16.9% |
| entity:QUANTITY | 0.10% | 0.430 | 58.1% |
| entity:TIME | 0.04% | 0.454 | 63.9% |
| entity:WORK_OF_ART | 1.97% | 0.637 | 7.8% |
| capitalised | 30.76% | 0.726 | 0.8% |
| function word | 35.39% | 0.347 | 8.1% |
| punctuation | 11.14% | 0.483 | 92.4% |
| number | 2.79% | 0.433 | 41.4% |
| question word | 5.23% | 0.486 | 94.8% |
| continuation piece | 8.13% | 0.812 | 0.0% |

| property | Spearman correlation |
|---|---|
| relative position | +0.012 |
| rarity | +0.363 |

## 4. Properties of the whole question

Each question is summarised by the mean, standard deviation, maximum and minimum of z over its tokens and by the share of its tokens beyond +-2 (tail). Level is tied to the question set (see the last table), so read it within one set.

### all (96,763 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.3% | 0.415 | 0.497 | 0.422 | 0.462 | 0.479 |
| question word: which | 28.4% | 0.493 | 0.539 | 0.510 | 0.466 | 0.504 |
| question word: who | 15.2% | 0.548 | 0.546 | 0.579 | 0.503 | 0.532 |
| question word: whom | 0.7% | 0.524 | 0.625 | 0.560 | 0.487 | 0.447 |
| question word: whose | 0.7% | 0.525 | 0.478 | 0.549 | 0.521 | 0.460 |
| question word: when | 2.9% | 0.425 | 0.497 | 0.411 | 0.458 | 0.465 |
| question word: where | 2.6% | 0.405 | 0.516 | 0.411 | 0.447 | 0.474 |
| question word: why | 0.1% | 0.578 | 0.398 | 0.452 | 0.574 | 0.474 |
| question word: how | 2.7% | 0.414 | 0.504 | 0.403 | 0.434 | 0.483 |
| question word: none | 7.3% | 0.826 | 0.290 | 0.694 | 0.794 | 0.540 |
| type: comparison | 19.4% | 0.868 | 0.330 | 0.728 | 0.826 | 0.539 |
| level: easy | 18.4% | 0.496 | 0.570 | 0.564 | 0.415 | 0.558 |
| level: medium | 58.0% | 0.501 | 0.477 | 0.478 | 0.536 | 0.473 |
| level: hard | 23.6% | 0.502 | 0.473 | 0.476 | 0.522 | 0.489 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.272 | +0.352 | +0.010 | -0.493 | +0.139 |
| n_words | -0.392 | +0.319 | -0.113 | -0.544 | +0.119 |
| n_entities | -0.155 | +0.315 | +0.089 | -0.340 | +0.224 |
| n_PERSON | +0.392 | +0.250 | +0.576 | +0.185 | +0.159 |
| n_ORG | -0.205 | +0.062 | -0.145 | -0.209 | +0.049 |
| n_GPE | -0.205 | +0.096 | -0.116 | -0.231 | +0.086 |
| n_DATE | -0.268 | +0.187 | -0.120 | -0.314 | +0.113 |
| n_NORP | -0.063 | +0.091 | +0.034 | -0.145 | +0.006 |
| n_WORK_OF_ART | +0.028 | -0.004 | +0.014 | -0.015 | -0.079 |
| n_ORDINAL | -0.072 | +0.032 | -0.042 | -0.078 | +0.059 |
| n_CARDINAL | -0.103 | +0.035 | -0.066 | -0.125 | +0.021 |

### test (7,405 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 41.8% | 0.408 | 0.512 | 0.429 | 0.441 | 0.496 |
| question word: which | 25.3% | 0.495 | 0.534 | 0.497 | 0.477 | 0.494 |
| question word: who | 13.9% | 0.580 | 0.514 | 0.594 | 0.542 | 0.544 |
| question word: whom | 0.6% | 0.475 | 0.633 | 0.566 | 0.472 | 0.413 |
| question word: whose | 0.8% | 0.531 | 0.420 | 0.511 | 0.552 | 0.479 |
| question word: when | 2.8% | 0.420 | 0.544 | 0.436 | 0.430 | 0.482 |
| question word: where | 3.2% | 0.403 | 0.546 | 0.431 | 0.433 | 0.460 |
| question word: why | 0.1% | 0.502 | 0.411 | 0.366 | 0.538 | 0.465 |
| question word: how | 3.7% | 0.450 | 0.514 | 0.453 | 0.456 | 0.465 |
| question word: none | 7.7% | 0.791 | 0.300 | 0.665 | 0.764 | 0.509 |
| type: comparison | 20.1% | 0.852 | 0.338 | 0.724 | 0.808 | 0.532 |
| level: easy | 0.0% |  |  |  |  |  |
| level: medium | 0.0% |  |  |  |  |  |
| level: hard | 100.0% |  |  |  |  |  |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.253 | +0.304 | -0.031 | -0.432 | +0.116 |
| n_words | -0.395 | +0.263 | -0.181 | -0.498 | +0.093 |
| n_entities | -0.116 | +0.228 | +0.048 | -0.249 | +0.211 |
| n_PERSON | +0.414 | +0.215 | +0.569 | +0.237 | +0.151 |
| n_ORG | -0.190 | +0.016 | -0.179 | -0.167 | +0.021 |
| n_GPE | -0.200 | +0.070 | -0.139 | -0.198 | +0.062 |
| n_DATE | -0.257 | +0.129 | -0.167 | -0.274 | +0.103 |
| n_NORP | -0.034 | +0.013 | -0.007 | -0.069 | -0.028 |
| n_WORK_OF_ART | +0.039 | -0.022 | +0.005 | +0.005 | -0.093 |
| n_ORDINAL | -0.021 | -0.024 | -0.030 | -0.011 | +0.046 |
| n_CARDINAL | -0.103 | -0.005 | -0.101 | -0.098 | -0.001 |

### dev (4,358 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.4% | 0.412 | 0.483 | 0.418 | 0.467 | 0.477 |
| question word: which | 27.9% | 0.495 | 0.529 | 0.501 | 0.468 | 0.501 |
| question word: who | 15.4% | 0.550 | 0.574 | 0.600 | 0.497 | 0.543 |
| question word: whom | 0.8% | 0.510 | 0.534 | 0.536 | 0.529 | 0.445 |
| question word: whose | 0.5% | 0.579 | 0.503 | 0.631 | 0.538 | 0.473 |
| question word: when | 2.9% | 0.416 | 0.489 | 0.396 | 0.464 | 0.452 |
| question word: where | 2.5% | 0.397 | 0.531 | 0.404 | 0.436 | 0.476 |
| question word: why | 0.0% | 0.534 | 0.105 | 0.280 | 0.686 | 0.293 |
| question word: how | 3.0% | 0.398 | 0.525 | 0.406 | 0.412 | 0.519 |
| question word: none | 7.6% | 0.826 | 0.318 | 0.693 | 0.774 | 0.524 |
| type: comparison | 19.7% | 0.868 | 0.325 | 0.720 | 0.828 | 0.522 |
| level: easy | 19.9% | 0.501 | 0.569 | 0.576 | 0.425 | 0.548 |
| level: medium | 63.2% | 0.503 | 0.469 | 0.465 | 0.543 | 0.466 |
| level: hard | 16.9% | 0.494 | 0.473 | 0.472 | 0.514 | 0.501 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.284 | +0.377 | +0.010 | -0.508 | +0.138 |
| n_words | -0.400 | +0.345 | -0.108 | -0.559 | +0.122 |
| n_entities | -0.156 | +0.339 | +0.098 | -0.348 | +0.231 |
| n_PERSON | +0.380 | +0.254 | +0.572 | +0.175 | +0.150 |
| n_ORG | -0.212 | +0.089 | -0.137 | -0.219 | +0.048 |
| n_GPE | -0.202 | +0.080 | -0.133 | -0.232 | +0.087 |
| n_DATE | -0.266 | +0.209 | -0.104 | -0.320 | +0.123 |
| n_NORP | -0.048 | +0.113 | +0.062 | -0.136 | +0.023 |
| n_WORK_OF_ART | +0.027 | -0.005 | +0.009 | -0.010 | -0.068 |
| n_ORDINAL | -0.085 | +0.062 | -0.036 | -0.101 | +0.072 |
| n_CARDINAL | -0.120 | +0.055 | -0.063 | -0.149 | +0.037 |

### train (85,000 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.1% | 0.416 | 0.497 | 0.422 | 0.463 | 0.478 |
| question word: which | 28.7% | 0.493 | 0.539 | 0.512 | 0.466 | 0.505 |
| question word: who | 15.3% | 0.546 | 0.547 | 0.576 | 0.500 | 0.531 |
| question word: whom | 0.7% | 0.529 | 0.629 | 0.561 | 0.486 | 0.451 |
| question word: whose | 0.7% | 0.523 | 0.483 | 0.550 | 0.517 | 0.458 |
| question word: when | 3.0% | 0.426 | 0.493 | 0.409 | 0.460 | 0.464 |
| question word: where | 2.6% | 0.405 | 0.513 | 0.410 | 0.448 | 0.476 |
| question word: why | 0.0% | 0.599 | 0.414 | 0.487 | 0.576 | 0.487 |
| question word: how | 2.6% | 0.410 | 0.502 | 0.398 | 0.432 | 0.484 |
| question word: none | 7.2% | 0.829 | 0.287 | 0.697 | 0.797 | 0.544 |
| type: comparison | 19.3% | 0.869 | 0.329 | 0.729 | 0.827 | 0.540 |
| level: easy | 19.9% | 0.496 | 0.568 | 0.563 | 0.415 | 0.558 |
| level: medium | 62.8% | 0.501 | 0.469 | 0.472 | 0.545 | 0.467 |
| level: hard | 17.3% | 0.503 | 0.475 | 0.476 | 0.521 | 0.488 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.273 | +0.354 | +0.013 | -0.497 | +0.141 |
| n_words | -0.391 | +0.321 | -0.108 | -0.547 | +0.121 |
| n_entities | -0.158 | +0.321 | +0.091 | -0.347 | +0.224 |
| n_PERSON | +0.391 | +0.252 | +0.576 | +0.182 | +0.160 |
| n_ORG | -0.206 | +0.064 | -0.143 | -0.212 | +0.051 |
| n_GPE | -0.206 | +0.099 | -0.114 | -0.234 | +0.088 |
| n_DATE | -0.269 | +0.190 | -0.118 | -0.317 | +0.113 |
| n_NORP | -0.066 | +0.095 | +0.035 | -0.150 | +0.007 |
| n_WORK_OF_ART | +0.027 | -0.003 | +0.015 | -0.017 | -0.079 |
| n_ORDINAL | -0.076 | +0.035 | -0.043 | -0.082 | +0.060 |
| n_CARDINAL | -0.102 | +0.037 | -0.064 | -0.126 | +0.021 |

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
| chosen | `entity:PERSON & capitalised` | 10.0% | 0.904 | 0.905 | 19.2% | +1.30 | -0.17 |
| runner-up | `entity:PERSON & rare word piece` | 9.9% | 0.903 | 0.905 | 19.0% | +1.31 | -0.17 |
| runner-up | `pos:PROPN & entity:PERSON` | 10.1% | 0.895 | 0.897 | 18.6% | +1.27 | -0.17 |
| runner-up | `entity:PERSON & continuation piece` | 3.4% | 0.888 | 0.888 | 6.5% | +1.34 | -0.07 |
| runner-up | `entity:PERSON` | 10.6% | 0.886 | 0.888 | 18.4% | +1.24 | -0.17 |
| most variance | `entity:PERSON & capitalised` | 10.0% | 0.904 | 0.905 | 19.2% | +1.30 | -0.17 |
