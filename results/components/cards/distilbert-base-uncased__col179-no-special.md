# distilbert-base-uncased, column 179

**Verdict: partial.** Rule chosen on half of the questions: `entity & punctuation`, true for 1.1% of tokens. On the other half the value separates the tokens where the rule holds from the rest with AUC 0.219, and the rule explains 1.5% of the value's variance (mean z -1.24 where it holds, -0.02 elsewhere). Of all 768 columns, 1.3% separate this rule at least as well; their own verdicts are 339 clear, 427 partial and 2 no clear meaning.

Values are z-scores: mean and standard deviation of every column over the tokens of the test questions. Questions: 7,405 test, 4,358 dev, 85,000 train; 2,150,742 tokens, [CLS] and [SEP] left out; token limit 128. Over all tokens the value has mean -0.04, standard deviation 1.05, range -6.71 to +5.79.

## 1. Tokens that set it off

### Highest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| +5.785 | `organization` | train | Mark Henry Belanger, nicknamed "The Blade", was an American professional baseball shortstop, he set franchise records for career games, assists and double plays as a shortstop, all of which were later broken by Cal Ripken Jr., nicknamed "The Iron Man", is an American former baseball shortstop and third baseman who played 21 seasons, (1981–2001), in Major League Baseball (MLB), for which [[organization]]? |
| +5.149 | `ye` | train | Which of the people which Jonathan [[Ye]]o was responsible for their painting signed with Storm Model Management after leaving school in 2009? |
| +5.067 | `team` | train | During the 2007 Oakland Athletics season, Ken Macha was replaced by a manager who now is the bench coach of what [[team]]? |
| +4.853 | `ts` | train | In what year was the Hong Kong singer and actress that starred with Nicholas [[Ts]]e, Edison Chen, and Simon Yam in the film "Moving Targets" born? |
| +4.717 | `ku` | train | The New Macau Association (AMN) is a major pro-democratic political party in the Chinese Special Administrative Region of Macau, the party was established in 1992 and the founding chairman was Antonio Ng [[Ku]]ok Cheong, a current member in which organization, returned by direct election? |
| +4.703 | `team` | train | The Brewers traded Lorenzo Cain to Kansas City for a pitcher who currently plays for what [[team]]? |
| +4.700 | `ye` | train | What type of industry does Patty Jenkins and Derek [[Ye]]e and have in common? |
| +4.623 | `##mo` | train | Jing Tian, is a Chinese actress, she is part of the cast for three Legendary Pictures films, including a prominent role in "The Great Wall", released in which year, a monster film directed by Zhang Yi[[mo]]u and written by Tony Gilroy, Doug Miro and Carlo Bernard? |
| +4.589 | `organization` | train | The 2010 Indianapolis Colts season was the franchise's 58th season in the National Football League, the 27th in Indianapolis, and the second under head coach Jim Caldwell, is an American football coach, who is the head coach of the Detroit Lions, of which [[organization]]? |
| +4.579 | `f` | train | Fong Sai-yuk, is a Hong Kong action and comedy film directed by Corey Yuen starring actor Jet Li as Chinese folk hero [[F]]ong Sai-yuk, released in which year? |
| +4.578 | `che` | train | The New Macau Association (AMN) is a major pro-democratic political party in the Chinese Special Administrative Region of Macau, the party was established in 1992 and the founding chairman was Antonio Ng Kuok [[Che]]ong, a current member in which organization, returned by direct election? |
| +4.572 | `organization` | train | Scott Dean Boras, is an American sports agent, specializing in baseball, Boras has brokered many record-setting contracts since 1982, and many of his clients, including Jacoby McCabe Ellsbury, an American professional baseball center fielder for the New York Yankees, of which [[organization]]? |
| +4.553 | `di` | train | When was the Mexican singer who performed "Lo Juro Por [[Di]]os" born? |
| +4.535 | `organization` | train | Matt Hannaford is an MLBPA certified sports agent and partner at MVP Sports Group, along with partner Dan Lozano, he represents some of the games biggest names in baseball, including Joshua Adam Donaldson, an American professional baseball third baseman for the Toronto Blue Jays of which [[organization]]? |
| +4.520 | `och` | train | Which 2008 French comedy film is directed, co-written by and starring Dany Boon and is compared to successful film "[[Och]]o apellidos vascos?" |
| +4.511 | `##ba` | train | Hot Summer Days is a 2010 Hong Kong romantic comedy film, featuring an ensemble cast including Angelababy, Angela Yeung Wing (born 28 February 1989), better known by her stage name Angela[[ba]]by, is a Chinese model, actress, and singer based in where? |
| +4.506 | `team` | train | Ian Clarkin (born February 14, 1995) is a pitcher drafted by the New York Yankees at number 33 overall in the first round of the 2013 Major League Baseball Draft, he was traded on July 18, 2017 along with Tyler Clippard and Blake Rutherford in exchange for Todd Brian Frazier (born February 12, 1986) is an American professional baseball third baseman for which [[team]] of the MLB? |
| +4.502 | `general` | train | In 2005 the [[General]] Manager for the Los Angeles Dodgers was a man born in what year? |
| +4.478 | `la` | train | Osvaldo de León, is an American actor and model, since its inception with Televisa has participated in several soap operas such as Lo que [[la]] vida me robó, a Mexican telenovela produced by who for Televisa? |
| +4.461 | `west` | train | What song did Fonzworth Bentley co-produce with Kanye [[West]]? |
| +4.434 | `ye` | train | Which film director and screenwriter, André Berthomieu or Derek [[Ye]]e, was formally an actor? |
| +4.382 | `league` | dev | Jim Horner has served stints as manager of minor [[league]] clubs in which Washington farm team system? |
| +4.373 | `ye` | train | Hot Summer Days is a 2010 Hong Kong romantic comedy film, featuring an ensemble cast including Angelababy, Angela [[Ye]]ung Wing (born 28 February 1989), better known by her stage name Angelababy, is a Chinese model, actress, and singer based in where? |
| +4.370 | `la` | train | The Mexican pop song "La De [[La]] Mala Suerte" was written by a pop duo who formed in what year? |
| +4.357 | `organization` | train | The 2010 Tampa Bay Buccaneers season was the club's 35th season as a franchise in the NFL, in the 2010 NFL Draft, the Buccaneers had the third overall pick in which they selected Gerald Keith McCoy Jr. (born February 25, 1988) is an American football defensive tackle for the Tampa Bay Buccaneers of which [[organization]]? |
| +4.344 | `athletics` | train | During the 2007 Oakland [[Athletics]] season, Ken Macha was replaced by a manager who now is the bench coach of what team? |
| +4.336 | `player` | train | In what year was the 2007 National League Championship Series Most Valuable [[Player]]'s agent born? |
| +4.328 | `country` | train | Ning Zetao, is a Chinese competitive swimmer, at the 2014 Asian Games, held in which [[country]], he won multiple gold medals? |
| +4.320 | `organization` | train | The 1996 Detroit Tigers included the batter who is now current executive director of what [[organization]]? |
| +4.300 | `league` | train | Ed Romero is currently the manager for the minor [[league]] team based in what New York city? |

### Lowest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| -6.706 | `##jn` | dev | Sōryū (蒼龍 , Sōryū , meaning "Blue (or Green) Dragon") was an aircraft carrier built for the Imperial Japanese Navy (I[[JN]]) during the mid-1930s, During the first months of the Pacific War, supported the conquest of the Dutch East Indies, by forces from the Empire of Japan in the early days of the Pacific Campaign of World War II, this titled event is ? |
| -5.909 | `1958` | train | Tony Longo (August 20, [[1958]] – June 21, 2015) was an American actor, his film credits include which 2001 neo-noir mystery film written and directed by David Lynch and starring Naomi Watts, Laura Harring, Justin Theroux, Ann Miller, and Robert Forster? |
| -5.870 | `tennis` | train | Victoria Azarenka and Caroline Wozniacki, were the defending champions, but they chose to compete in 2010 Dubai [[Tennis]] Championships instead, Vania King and Michaëlla Krajicek won in the final against Meghann Shaughnessy, and which U.S. professional tennis player who is presently ranked No. 2, in the women's doubles rankings? |
| -5.810 | `##ady` | train | Brandywine Avenue School was a historic school located at Schenectady in Schenect[[ady]] County, New York, from 1975 to 1996, it housed Schenectady City School District administrative offices and records storage, the Schenectady City School District is a public city school district in the city of Schenectady in central Schenectady County, in which state? |
| -5.795 | `##lai` | train | Is the company that owns K[[lai]]pėda railway station private or state-owned? |
| -5.722 | `##jn` | train | The second USS Henry W. Tucker was a "Gearing"-class destroyer of the United States Navy, named for Pharmacist’s Mate Third Class, Henry W. Tucker (1919–1942) who was killed in action, during which major naval battle between the Imperial Japanese Navy (I[[JN]]), and naval and air forces from the United States and Australia? |
| -5.661 | `##ady` | train | New York State Route 406 (NY 406) is a state highway in Schenect[[ady]] County, New York, the western terminus of the route is at an intersection with U.S. Route 20 (US 20) in which town in Schenectady County, New York? |
| -5.630 | `singles` | train | Who is best remembered for reaching the ladies' [[singles]] final at Wimbledon in 1977, Rod Laver or Betty Stöve ? |
| -5.606 | `1958` | train | Wong Kar-wai, BBS (born 17 July [[1958]]) is a Hong Kong Second Wave filmmaker, internationally renowned as an auteur for his visually unique, highly stylized work, including Chungking Express, a Hong Kong drama film, written and directed by Wong Kar-wai, in which year? |
| -5.564 | `1959` | train | Deborah "Debbie" Lee Carrington (born December 14, [[1959]]) is an American actress and stuntwoman known for her diminutive size due to dwarfism, she has appeared in many films and TV shows, including which 1986 American science-fiction comedy film directed by Willard Huyck> |
| -5.561 | `1958` | train | Angela Evelyn Bassett (born August 16, [[1958]]) is an American actress and activist, Bassett has additionally portrayed Betty Shabazz, born Betty Dean Sanders and also known as Betty X, was an American educator and civil rights advocate,and the wife of who? |
| -5.496 | `##lai` | train | The Parliament of the K[[lai]]pėda Region was disbanded after an ultimated was issued just five days after what? |
| -5.490 | `##ady` | train | Brandywine Avenue School was a historic school located at Schenectady in Schenectady County, New York, from 1975 to 1996, it housed Schenectady City School District administrative offices and records storage, the Schenectady City School District is a public city school district in the city of Schenectady in central Schenect[[ady]] County, in which state? |
| -5.484 | `1959` | train | Carole Emily Barrowman (born 20 April [[1959]] in Glasgow, Scotland) is a Scottish-American Professor of English and Director of Creative Studies in Writing at Alverno College, Milwaukee, Wisconsin, and a reviewer and crime fiction columnist for the "Milwaukee Sentinel", also known for her writing contributions with which younger brother, who's a Scottish-American actor, singer, dancer, presenter and writer, who holds both British and American citizenship? |
| -5.480 | `class` | train | HMS "Royal Oak" was one of how many, "Revenge"-[[class]] battleships, built for the Royal Navy during the First World War? |
| -5.470 | `##jn` | train | What is the name of suicide attacks by military aviators that the ace fighter pilot in the Imperial Japanese Navy (I[[JN]]) during World War II Yoshimi Minami participated in? |
| -5.460 | `singles` | train | Which tennis player, Betty Stöve or Jonathan Erlich, is best remembered for reaching the ladies' [[singles]] final at Wimbledon in 1977? |
| -5.445 | `the` | train | Otterøy Church, is a parish church in [[the]] municipality of Namsos in Nord-Trøndelag county, Norway, and was built in which medieval wooden Christian church building once common in north-western Europe? |
| -5.421 | `naval` | dev | The 21 cm Schnelladekanone Länge 45, abbreviated as 21 cm SK L/45 was a German [[naval]] gun developed in the years before World War I that armed the armored cruiser SMS Blücher of the Imperial German Navy, during World War I spare guns were converted to railway guns, a railway gun, also called a railroad gun, is a large artillery piece, often surplus naval artillery, mounted on, transported by, and fired from a specially designed railway vehicle, called what? |
| -5.368 | `japanese` | train | The Nakajima B6N "Tenzan", was the Imperial [[Japanese]] Navy's standard carrier-borne torpedo bomber during the final years of which event, an aircraft carrier is a warship that serves as a seagoing airbase, equipped with a full-length flight deck and facilities for carrying, arming, deploying, and recovering aircraft? |
| -5.318 | `in` | train | Romanogobio elimeius is a species of ray-finned fish [[in]] the Cyprinidae family found in Greece and the Republic of Macedonia, became a member of the United Nations in what year? |
| -5.311 | `national` | train | Keith David Primeau, is a Canadian former professional ice hockey centre who played 15 seasons in the [[National]] Hockey League (NHL),  he is currently the special assistant to the general manager and director of player development of which sports team, of the ECHL? |
| -5.299 | `destroyer` | train | The second USS Henry W. Tucker was a "Gearing"-class [[destroyer]] of the United States Navy, named for Pharmacist’s Mate Third Class, Henry W. Tucker (1919–1942) who was killed in action, during which major naval battle between the Imperial Japanese Navy (IJN), and naval and air forces from the United States and Australia? |
| -5.298 | `##ped` | train | Is the company that owns Klai[[pėd]]a railway station private or state-owned? |
| -5.281 | `'` | dev | What is the name of this act of sabotage in July 1916 by German agents that destroyed the stain glass windows of St. Patrick[[']]s Parish and Buildings? |
| -5.257 | `tamil` | train | Thulli Thirintha Kaalam, is a 1998 [[Tamil]] language film, directed by Balasekaran, the film had music composed by Evangelos Odysseas Papathanassiou, known professionally as Vangelis, of which nationality, a composer of electronic, progressive, ambient, jazz, and orchestral music? |
| -5.254 | `japanese` | train | What is the name of suicide attacks by military aviators that the ace fighter pilot in the Imperial [[Japanese]] Navy (IJN) during World War II Yoshimi Minami participated in? |
| -5.244 | `'` | train | The stained glass windows in St. Patrick[[']]s Parish and Buildings were destroyed in what explosion that was an act of sabotage by German agents? |
| -5.243 | `##ped` | train | The Parliament of the Klai[[pėd]]a Region was disbanded after an ultimated was issued just five days after what? |
| -5.217 | `destroyer` | train | USS "Halloran" is a [[destroyer]] escort, of the United States Navy, named for William Ignatius Halloran, who died where, on 7 December 1941? |

## 2. Word pieces

Mean z of the 8,573 word pieces that occur at least 20 times.

| highest | mean z | count | lowest | mean z | count |
|---|---|---|---|---|---|
| `dogg` | +2.980 | 26 | `##ady` | -3.785 | 26 |
| `rapper` | +2.741 | 492 | `tamil` | -3.395 | 60 |
| `dj` | +2.597 | 186 | `slam` | -3.382 | 74 |
| `hip` | +2.435 | 275 | `destroyer` | -3.169 | 25 |
| `kendrick` | +2.310 | 24 | `tennis` | -3.068 | 351 |
| `chapman` | +2.267 | 39 | `lithuania` | -2.978 | 61 |
| `economics` | +2.261 | 25 | `naval` | -2.903 | 140 |
| `ft` | +2.106 | 48 | `##lana` | -2.874 | 29 |
| `mixtape` | +2.103 | 53 | `maine` | -2.862 | 290 |
| `lamar` | +2.102 | 36 | `03` | -2.855 | 29 |
| `hong` | +2.052 | 307 | `)` | -2.815 | 2860 |
| `##chua` | +2.038 | 21 | `lithuanian` | -2.645 | 88 |
| `hop` | +2.038 | 274 | `marine` | -2.592 | 88 |
| `rap` | +2.029 | 116 | `finland` | -2.569 | 27 |
| `olympics` | +2.026 | 190 | `suffolk` | -2.529 | 38 |
| `sox` | +1.997 | 21 | `battleship` | -2.528 | 42 |
| `collaborated` | +1.984 | 148 | `submarine` | -2.506 | 34 |
| `bonn` | +1.961 | 24 | `finnish` | -2.400 | 71 |
| `inventor` | +1.953 | 108 | `nassau` | -2.368 | 37 |
| `comedian` | +1.949 | 518 | `1951` | -2.362 | 82 |
| `entrepreneur` | +1.939 | 124 | `liner` | -2.353 | 20 |
| `2017` | +1.932 | 691 | `register` | -2.338 | 34 |
| `kong` | +1.928 | 310 | `1958` | -2.330 | 99 |
| `investor` | +1.922 | 34 | `navy` | -2.320 | 208 |
| `economic` | +1.908 | 59 | `sergei` | -2.309 | 36 |
| `ranch` | +1.902 | 48 | `##lai` | -2.302 | 29 |
| `collaborate` | +1.897 | 20 | `1946` | -2.274 | 94 |
| `outfielder` | +1.893 | 32 | `hockey` | -2.261 | 382 |
| `gong` | +1.883 | 21 | `titles` | -2.260 | 137 |
| `ping` | +1.876 | 26 | `doubles` | -2.245 | 80 |

## 3. What it detects in a token

AUC: the chance that a token with the property has a higher z than one without. 0.5 is no relation.

| property | share of tokens | AUC | columns at least as strong |
|---|---|---|---|
| pos:ADJ | 5.05% | 0.475 | 71.1% |
| pos:ADP | 10.10% | 0.390 | 23.8% |
| pos:ADV | 1.16% | 0.522 | 78.5% |
| pos:AUX | 4.53% | 0.567 | 59.5% |
| pos:CCONJ | 2.47% | 0.556 | 76.6% |
| pos:DET | 9.44% | 0.492 | 95.6% |
| pos:INTJ | 0.02% | 0.573 | 54.3% |
| pos:NOUN | 16.20% | 0.572 | 29.8% |
| pos:NUM | 2.12% | 0.481 | 83.9% |
| pos:PART | 1.04% | 0.470 | 81.4% |
| pos:PRON | 4.89% | 0.604 | 36.2% |
| pos:PROPN | 25.10% | 0.487 | 88.2% |
| pos:PUNCT | 9.86% | 0.378 | 47.9% |
| pos:SCONJ | 0.65% | 0.506 | 97.5% |
| pos:SYM | 0.07% | 0.225 | 6.1% |
| pos:VERB | 7.27% | 0.601 | 14.6% |
| pos:X | 0.03% | 0.617 | 29.0% |
| entity | 29.35% | 0.469 | 68.5% |
| entity:CARDINAL | 0.56% | 0.470 | 70.1% |
| entity:DATE | 2.65% | 0.475 | 77.7% |
| entity:EVENT | 0.40% | 0.464 | 69.4% |
| entity:FAC | 0.61% | 0.439 | 40.4% |
| entity:GPE | 2.68% | 0.431 | 47.5% |
| entity:LANGUAGE | 0.06% | 0.715 | 31.8% |
| entity:LAW | 0.09% | 0.452 | 42.4% |
| entity:LOC | 0.49% | 0.388 | 16.8% |
| entity:MONEY | 0.03% | 0.581 | 46.1% |
| entity:NORP | 1.51% | 0.409 | 49.3% |
| entity:ORDINAL | 0.43% | 0.556 | 69.0% |
| entity:ORG | 6.91% | 0.450 | 39.7% |
| entity:PERCENT | 0.01% | 0.429 | 60.7% |
| entity:PERSON | 10.60% | 0.540 | 67.7% |
| entity:PRODUCT | 0.22% | 0.452 | 44.9% |
| entity:QUANTITY | 0.10% | 0.469 | 81.1% |
| entity:TIME | 0.04% | 0.321 | 8.6% |
| entity:WORK_OF_ART | 1.97% | 0.391 | 16.0% |
| capitalised | 30.76% | 0.497 | 96.5% |
| function word | 35.39% | 0.506 | 94.8% |
| punctuation | 11.14% | 0.356 | 37.0% |
| number | 2.79% | 0.489 | 89.6% |
| question word | 5.23% | 0.680 | 29.9% |
| continuation piece | 8.13% | 0.492 | 93.0% |

| property | Spearman correlation |
|---|---|
| relative position | +0.003 |
| rarity | +0.064 |

## 4. Properties of the whole question

Each question is summarised by the mean, standard deviation, maximum and minimum of z over its tokens and by the share of its tokens beyond +-2 (tail). Level is tied to the question set (see the last table), so read it within one set.

### all (96,763 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.3% | 0.487 | 0.477 | 0.476 | 0.508 | 0.485 |
| question word: which | 28.4% | 0.494 | 0.574 | 0.538 | 0.444 | 0.550 |
| question word: who | 15.2% | 0.544 | 0.525 | 0.551 | 0.498 | 0.505 |
| question word: whom | 0.7% | 0.548 | 0.555 | 0.654 | 0.571 | 0.532 |
| question word: whose | 0.7% | 0.513 | 0.567 | 0.560 | 0.440 | 0.535 |
| question word: when | 2.9% | 0.384 | 0.428 | 0.383 | 0.479 | 0.475 |
| question word: where | 2.6% | 0.451 | 0.460 | 0.446 | 0.509 | 0.482 |
| question word: why | 0.1% | 0.652 | 0.503 | 0.631 | 0.618 | 0.576 |
| question word: how | 2.7% | 0.468 | 0.478 | 0.478 | 0.489 | 0.482 |
| question word: none | 7.3% | 0.552 | 0.353 | 0.428 | 0.651 | 0.407 |
| type: comparison | 19.4% | 0.624 | 0.369 | 0.488 | 0.677 | 0.402 |
| level: easy | 18.4% | 0.463 | 0.645 | 0.581 | 0.353 | 0.617 |
| level: medium | 58.0% | 0.515 | 0.439 | 0.465 | 0.563 | 0.449 |
| level: hard | 23.6% | 0.510 | 0.462 | 0.479 | 0.537 | 0.471 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.211 | +0.435 | +0.178 | -0.541 | +0.343 |
| n_words | -0.213 | +0.384 | +0.152 | -0.500 | +0.308 |
| n_entities | -0.107 | +0.312 | +0.140 | -0.346 | +0.260 |
| n_PERSON | +0.098 | +0.027 | +0.099 | +0.012 | +0.028 |
| n_ORG | -0.085 | +0.096 | +0.011 | -0.145 | +0.087 |
| n_GPE | -0.129 | +0.157 | +0.002 | -0.191 | +0.154 |
| n_DATE | -0.084 | +0.185 | +0.081 | -0.204 | +0.145 |
| n_NORP | -0.046 | +0.170 | +0.097 | -0.194 | +0.132 |
| n_WORK_OF_ART | -0.005 | +0.071 | +0.065 | -0.060 | +0.025 |
| n_ORDINAL | +0.008 | +0.047 | +0.042 | -0.037 | +0.032 |
| n_CARDINAL | -0.081 | +0.088 | +0.005 | -0.132 | +0.080 |

### test (7,405 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 41.8% | 0.466 | 0.507 | 0.476 | 0.470 | 0.510 |
| question word: which | 25.3% | 0.516 | 0.540 | 0.527 | 0.483 | 0.516 |
| question word: who | 13.9% | 0.553 | 0.495 | 0.540 | 0.530 | 0.495 |
| question word: whom | 0.6% | 0.534 | 0.566 | 0.646 | 0.541 | 0.577 |
| question word: whose | 0.8% | 0.495 | 0.571 | 0.579 | 0.438 | 0.528 |
| question word: when | 2.8% | 0.381 | 0.456 | 0.415 | 0.447 | 0.496 |
| question word: where | 3.2% | 0.472 | 0.467 | 0.464 | 0.513 | 0.497 |
| question word: why | 0.1% | 0.617 | 0.655 | 0.709 | 0.543 | 0.649 |
| question word: how | 3.7% | 0.490 | 0.496 | 0.516 | 0.487 | 0.481 |
| question word: none | 7.7% | 0.542 | 0.394 | 0.454 | 0.621 | 0.431 |
| type: comparison | 20.1% | 0.607 | 0.396 | 0.504 | 0.650 | 0.421 |
| level: easy | 0.0% |  |  |  |  |  |
| level: medium | 0.0% |  |  |  |  |  |
| level: hard | 100.0% |  |  |  |  |  |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.185 | +0.337 | +0.107 | -0.457 | +0.262 |
| n_words | -0.185 | +0.283 | +0.079 | -0.411 | +0.221 |
| n_entities | -0.059 | +0.193 | +0.075 | -0.223 | +0.169 |
| n_PERSON | +0.115 | -0.016 | +0.071 | +0.058 | +0.008 |
| n_ORG | -0.039 | +0.026 | -0.011 | -0.062 | +0.026 |
| n_GPE | -0.106 | +0.101 | -0.028 | -0.129 | +0.101 |
| n_DATE | -0.064 | +0.127 | +0.045 | -0.145 | +0.092 |
| n_NORP | -0.023 | +0.067 | +0.028 | -0.094 | +0.053 |
| n_WORK_OF_ART | -0.007 | +0.061 | +0.057 | -0.037 | -0.000 |
| n_ORDINAL | +0.030 | +0.002 | +0.025 | +0.009 | +0.008 |
| n_CARDINAL | -0.080 | +0.045 | -0.027 | -0.097 | +0.039 |

### dev (4,358 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.4% | 0.485 | 0.486 | 0.472 | 0.502 | 0.487 |
| question word: which | 27.9% | 0.507 | 0.568 | 0.541 | 0.451 | 0.549 |
| question word: who | 15.4% | 0.527 | 0.532 | 0.544 | 0.482 | 0.512 |
| question word: whom | 0.8% | 0.507 | 0.622 | 0.689 | 0.538 | 0.586 |
| question word: whose | 0.5% | 0.537 | 0.576 | 0.614 | 0.446 | 0.548 |
| question word: when | 2.9% | 0.403 | 0.383 | 0.384 | 0.526 | 0.431 |
| question word: where | 2.5% | 0.467 | 0.429 | 0.456 | 0.544 | 0.489 |
| question word: why | 0.0% | 0.565 | 0.643 | 0.708 | 0.585 | 0.712 |
| question word: how | 3.0% | 0.444 | 0.449 | 0.442 | 0.497 | 0.461 |
| question word: none | 7.6% | 0.549 | 0.367 | 0.448 | 0.643 | 0.412 |
| type: comparison | 19.7% | 0.616 | 0.366 | 0.485 | 0.684 | 0.392 |
| level: easy | 19.9% | 0.477 | 0.643 | 0.599 | 0.360 | 0.608 |
| level: medium | 63.2% | 0.524 | 0.420 | 0.459 | 0.589 | 0.439 |
| level: hard | 16.9% | 0.485 | 0.470 | 0.456 | 0.511 | 0.479 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.215 | +0.445 | +0.180 | -0.549 | +0.357 |
| n_words | -0.225 | +0.399 | +0.145 | -0.523 | +0.331 |
| n_entities | -0.115 | +0.307 | +0.143 | -0.349 | +0.249 |
| n_PERSON | +0.108 | +0.027 | +0.113 | +0.012 | +0.018 |
| n_ORG | -0.096 | +0.097 | +0.008 | -0.158 | +0.091 |
| n_GPE | -0.160 | +0.154 | -0.005 | -0.198 | +0.153 |
| n_DATE | -0.088 | +0.187 | +0.079 | -0.208 | +0.147 |
| n_NORP | -0.038 | +0.160 | +0.090 | -0.187 | +0.113 |
| n_WORK_OF_ART | -0.009 | +0.069 | +0.066 | -0.058 | +0.027 |
| n_ORDINAL | +0.003 | +0.042 | +0.040 | -0.040 | +0.036 |
| n_CARDINAL | -0.085 | +0.096 | +0.013 | -0.154 | +0.098 |

### train (85,000 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.1% | 0.489 | 0.474 | 0.477 | 0.512 | 0.483 |
| question word: which | 28.7% | 0.492 | 0.577 | 0.538 | 0.441 | 0.553 |
| question word: who | 15.3% | 0.544 | 0.527 | 0.552 | 0.497 | 0.505 |
| question word: whom | 0.7% | 0.551 | 0.550 | 0.652 | 0.576 | 0.524 |
| question word: whose | 0.7% | 0.513 | 0.566 | 0.557 | 0.440 | 0.536 |
| question word: when | 3.0% | 0.383 | 0.428 | 0.381 | 0.479 | 0.475 |
| question word: where | 2.6% | 0.448 | 0.462 | 0.445 | 0.506 | 0.481 |
| question word: why | 0.0% | 0.665 | 0.460 | 0.611 | 0.635 | 0.553 |
| question word: how | 2.6% | 0.467 | 0.479 | 0.476 | 0.488 | 0.485 |
| question word: none | 7.2% | 0.553 | 0.349 | 0.424 | 0.654 | 0.404 |
| type: comparison | 19.3% | 0.626 | 0.367 | 0.487 | 0.679 | 0.401 |
| level: easy | 19.9% | 0.462 | 0.644 | 0.580 | 0.353 | 0.617 |
| level: medium | 62.8% | 0.517 | 0.425 | 0.456 | 0.577 | 0.437 |
| level: hard | 17.3% | 0.514 | 0.463 | 0.482 | 0.538 | 0.472 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.213 | +0.442 | +0.183 | -0.548 | +0.348 |
| n_words | -0.215 | +0.391 | +0.157 | -0.506 | +0.313 |
| n_entities | -0.110 | +0.321 | +0.145 | -0.356 | +0.267 |
| n_PERSON | +0.096 | +0.030 | +0.100 | +0.008 | +0.030 |
| n_ORG | -0.089 | +0.102 | +0.013 | -0.151 | +0.091 |
| n_GPE | -0.130 | +0.161 | +0.004 | -0.195 | +0.158 |
| n_DATE | -0.086 | +0.188 | +0.084 | -0.208 | +0.148 |
| n_NORP | -0.048 | +0.177 | +0.102 | -0.201 | +0.138 |
| n_WORK_OF_ART | -0.004 | +0.072 | +0.065 | -0.062 | +0.027 |
| n_ORDINAL | +0.006 | +0.051 | +0.044 | -0.041 | +0.034 |
| n_CARDINAL | -0.081 | +0.090 | +0.008 | -0.133 | +0.082 |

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
| chosen | `entity & punctuation` | 1.1% | 0.215 | 0.219 | 1.5% | -1.24 | -0.02 |
| runner-up | `pos:DET & question word` | 1.5% | 0.742 | 0.741 | 0.8% | +0.74 | -0.04 |
| runner-up | `punctuation & first third of the question` | 1.8% | 0.259 | 0.262 | 1.6% | -1.00 | -0.01 |
| runner-up | `pos:PUNCT & first third of the question` | 1.4% | 0.263 | 0.268 | 1.1% | -0.96 | -0.02 |
| runner-up | `question word & last third of the question` | 1.4% | 0.717 | 0.718 | 0.7% | +0.70 | -0.04 |
| most variance | `punctuation` | 11.1% | 0.355 | 0.356 | 3.7% | -0.60 | +0.04 |
