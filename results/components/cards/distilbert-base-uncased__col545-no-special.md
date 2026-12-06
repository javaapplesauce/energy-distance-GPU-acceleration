# distilbert-base-uncased, column 545

**Verdict: clear.** Rule chosen on half of the questions: `pos:PUNCT & last third of the question`, true for 6.1% of tokens. On the other half the value separates the tokens where the rule holds from the rest with AUC 0.864, and the rule explains 9.2% of the value's variance (mean z +1.18 where it holds, -0.12 elsewhere). Of all 768 columns, 3.6% separate this rule at least as well; their own verdicts are 339 clear, 427 partial and 2 no clear meaning.

Values are z-scores: mean and standard deviation of every column over the tokens of the test questions. Questions: 7,405 test, 4,358 dev, 85,000 train; 2,150,742 tokens, [CLS] and [SEP] left out; token limit 128. Over all tokens the value has mean -0.04, standard deviation 1.03, range -5.71 to +4.70.

## 1. Tokens that set it off

### Highest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| +4.696 | `dr` | train | Which American rapper worked with Dr. [[Dr]]e on a song with a similar theme to "Forgot About Dre?" |
| +4.649 | `##rh` | test | Who is older, James Kerwin or Paul Ve[[rh]]oeven? |
| +4.612 | `##eve` | train | Which film was directed by Vincent Mc[[Eve]]ety, Charley and the Angel orThe Haunted Mansion? |
| +4.608 | `##ke` | test | How many times has the team Jack Mc[[Ke]]on managed won the World Series? |
| +4.603 | `dr` | train | This album by American hip hop recording artist Dr. [[Dr]]e won an award at the 2016 Guild of Music Supervisors Awards? |
| +4.588 | `##eve` | train | Who is older Frances-Anne Solomon or Vincent Mc[[Eve]]ety? |
| +4.548 | `dr` | train | Dr. [[Dr]]e's album Music & Me features a collaboration with what artist whom he has also produced? |
| +4.539 | `##rh` | train | Jan Wolkers wrote which film that was directed by Paul Ve[[rh]]oeven? |
| +4.480 | `##eve` | train | Were Khady Sylla and Bernard Mc[[Eve]]ety of the same nationality? |
| +4.407 | `##rh` | train | What is Rob Houwer and Paul Ve[[rh]]oeven's nationality? |
| +4.405 | `##rdi` | train | While Gordon Robert "Go[[rdi]]e" Tapp was known as as a  radio and television presenter, comedian and a CBS broadcaster, the actress who played his wife on the show "Hee Haw" was also a? |
| +4.371 | `dr` | train | What is the release date of this third studio album by American hip hop artist Dr. [[Dr]]e, which featured King Mez? |
| +4.356 | `##ke` | test | Who is older, Simon Neil or Michael Mc[[Ke]]an? |
| +4.353 | `dr` | train | Which American rapper worked with Dr. Dre on a song with a similar theme to "Forgot About [[Dr]]e?" |
| +4.281 | `##ke` | train | Who has more job titles, Marilyn Manson or Michael Mc[[Ke]]an? |
| +4.268 | `##eve` | train | What were Vincent Mc[[Eve]]ety and Peer Raben known for? |
| +4.267 | `bro` | dev | Jacques van den [[Bro]]ek is the CEO of a firm headquartered in what country? |
| +4.258 | `du` | train | Jan Julius Lodewijk [[Du]]yvendak translated The Book of Lord Shang which is attributed to which major Qin reformer? |
| +4.247 | `di` | train | Edsger Wybe [[Di]]jkstra (] ; 11 May 1930 – 6 August 2002) was a Dutch computer scientist and an early pioneer in many research areas of computing science who held the Schlumberger Centennial Chair in Computer Sciences at the University of Texas at Austin from 1984 until his retirement in 1999, he was a professor of mathematics (1962–1984), at which university of technology located in Eindhoven, Netherlands? |
| +4.245 | `dr` | train | The producer of the single by American rappers Dr. [[Dr]]e and Eminem is from where? |
| +4.240 | `can` | train | [[Can]] you name the second studio album by the contemporary American singer-songwriter Taylor Swift, which include a promotional track about an ex-boyfriend who was the opposite of what he appeared to be? |
| +4.228 | `##eve` | train | Both Jack Hill and Bernard Mc[[Eve]]ety are involved in what occupation? |
| +4.220 | `##ld` | train | The aviation accident that Jacob Ve[[ld]]huyzen van Zanten was involved in killed how many people? |
| +4.168 | `##eve` | train | Were Bernard Mc[[Eve]]ety and Jean-Jacques Beineix both film directors? |
| +4.138 | `ronnie` | train | Ronald Joseph "[[Ronnie]]" McFall, is a former football player and manager, at the time of his resignation he was the longest-serving manager in European club football, having held the record ever since Alex Ferguson stood down as Manchester United manager in 2013, Ferguson is a Scottish former football manager and player who managed which organization, from 1986 to 2013? |
| +4.130 | `##ren` | train | Anton Janssen, is a retired Dutch footballer who played for PSV Eindhoven, the Philips Sport Ve[[ren]]iging, abbreviated as PSV and internationally known as PSV Eindhoven ] is a sports club from Eindhoven, in which country? |
| +4.091 | `dr` | train | In regards to the record label founded by Eazy-E and Dr. [[Dr]]e in 1986, what is their most recent release, as of 2017? |
| +4.077 | `,` | test | What is the name of the basketball team that trained under assistant coach[[,]] Steven Michael Henson at the University of Oklahoma ? |
| +4.069 | `##hu` | train | The aviation accident that Jacob Veld[[hu]]yzen van Zanten was involved in killed how many people? |
| +4.056 | `##rke` | train | Weer en Ve[[rke]]er is a channel that provided weather forecasts from a town in what province? |

### Lowest z

| z | word piece | set | question, with the token in [[ ]] |
|---|---|---|---|
| -5.710 | `american` | train | Roger Calvin Ellis, was an American football linebacker and center who played four seasons with the New York Titans of the [[American]] Football League, he played college football at the University of Maine, a public research university, for which football team? |
| -5.296 | `angeles` | train | William Frederick Truax, is a former professional American football tight end in the National Football League (NFL) from 1964 to 1973 for the Los [[Angeles]] Rams and the Dallas Cowboys, following the 1970 NFL season, Truax was traded by the Rams to the Cowboys for wide receiver Lance Rentzel, a former American football flanker, in which organization? |
| -5.179 | `francisco` | train | Which American football quarterback has played for Detroit Lions, Oakland Raiders, Miami Dolphins, Carolina Panthers, Hartford Colonials, San [[Francisco]] 49ers, Chicago Bears, Tampa Bay Buccaneers, Cleveland Browns and New York Jets, and has and is the younger brother of a former quarterback for Texas A&M and the Houston Marshals of the Spring Football League? |
| -5.133 | `american` | train | Daniel Hubert Federkeil (born November 9, 1983) is a professional Canadian football offensive tackle for the Calgary Stampeders of the Canadian Football League (CFL), he would later assist the Colts in winning over the Chicago Bears, in Super Bowl XLI, an [[American]] football game between the American Football Conference (AFC) champion Indianapolis Colts and the National Football Conference (NFC) champion Chicago Bears to decide the National Football League (NFL) champion for which season? |
| -5.067 | `-` | train | Fox is a brevity code used by NATO pilots to signal the simulated or actual release of an air-to[[-]]air munition or other combat function,  'Fox' is short for 'foxtrot', the phonetic designation for the letter 'F', which is short for 'fire', the International Radiotelephony Spelling Alphabet, commonly known as the ICAO phonetic alphabet, sometimes called ? |
| -5.037 | `england` | train | Reginald Dewayne Grimes (born November 7, 1976) is a former American football defensive lineman, he briefly played for the New [[England]] Patriots during the 2000 New England Patriots season was during which season for the team in the National Football League? |
| -5.019 | `supporting` | train | The actor who won the awards for Best Danish Film and Best Actor in a [[Supporting]] Role for "King's Game" was born in what city? |
| -5.012 | `american` | train | Marques E. Colston, is a former American football wide receiver, he helped the Saints achieve victory in which American football game between the National Football Conference (NFC) champion New Orleans Saints and the [[American]] Football Conference (AFC) champion Indianapolis Colts to decide the National Football League (NFL) champion for the 2009 season? |
| -5.001 | `australian` | train | Craig Bolton, is an Australian rules footballer who has played with the Brisbane Lions and the Sydney Swans in the [[Australian]] Football League (AFL), he is unrelated to former Swans teammate Jude Bolton, a retired Australian rules football player who represented the Sydney Swans in the AFL, between which time span? |
| -5.000 | `supporting` | test | Annette Crosbie was nominated for the BAFTA Award for Best Actress in a [[Supporting]] Role for a 1976 film that is a retelling of what classic fairy tale? |
| -4.999 | `supporting` | test | What actor appeared in "Evening in Byzantium" and was nominated for the Academy Award for Best [[Supporting]] Actor in 1973 for "The Heartbreak Kid"? |
| -4.980 | `major` | train | James M. Long, was an American baseball player who played outfielder in the [[Major]] Leagues from 1891 to 1893, and was born in which city in Kentucky? |
| -4.978 | `american` | train | In what city was an American football game between the National Football Conference (NFC) champion team with defensive captain John Gary Fencik and the [[American]] Football Conference (AFC) champion New England Patriots to decide the National Football League (NFL) champion for the 1985 season played? |
| -4.942 | `los` | train | William Frederick Truax, is a former professional American football tight end in the National Football League (NFL) from 1964 to 1973 for the [[Los]] Angeles Rams and the Dallas Cowboys, following the 1970 NFL season, Truax was traded by the Rams to the Cowboys for wide receiver Lance Rentzel, a former American football flanker, in which organization? |
| -4.931 | `supporting` | test | Name the actor who has acted in the film Arrival and who has been nominated for the Academy Award for Best [[Supporting]] Actor for the film `The Town' ? |
| -4.924 | `los` | train | What did a broadcast reporter, and eventual 10,000-hour commercial pilot create that noteworthy reporting included finding the crashsite of a British Aerospace 146-200A, registration N350PS, on a scheduled flight from [[Los]] Angeles, California to San Francisco ? |
| -4.921 | `american` | train | Kenneth Maurice Clarke, is a former professional American football defensive tackle who played fourteen seasons in the National Football League, he played in which American football game between the [[American]] Football Conference (AFC) champion Oakland Raiders and the National Football Conference (NFC) champion Philadelphia Eagles to decide the National Football League (NFL) champion for the 1980 season, for the Philadelphia Eagles? |
| -4.913 | `york` | train | Ronald Jerry Blye, former American football running back in the National Football League for the New [[York]] Giants and the Philadelphia Eagles, was born in what Florida county? |
| -4.909 | `american` | train | Marques E. Colston, is a former American football wide receiver, he helped the Saints achieve victory in which [[American]] football game between the National Football Conference (NFC) champion New Orleans Saints and the American Football Conference (AFC) champion Indianapolis Colts to decide the National Football League (NFL) champion for the 2009 season? |
| -4.880 | `bay` | train | David Afrasiab Assad Bakhtiari, is an American football offensive tackle for the Green [[Bay]] Packers of the National Football League (NFL), and he played college football at Colorado, for which sports team? |
| -4.871 | `american` | train | Kenneth Maurice Clarke, is a former professional American football defensive tackle who played fourteen seasons in the National Football League, he played in which [[American]] football game between the American Football Conference (AFC) champion Oakland Raiders and the National Football Conference (NFC) champion Philadelphia Eagles to decide the National Football League (NFL) champion for the 1980 season, for the Philadelphia Eagles? |
| -4.864 | `to` | train | Name the term used to describe military aircraft designed primarily for air-[[to]]-air combat against other aircraft, an example being the Albatros Dr.II, a German prototype single-seat triplane, fitted with twin machine guns? |
| -4.845 | `arab` | train | Grosvenor House is a twin tower complex in Dubai Marina in Dubai, United [[Arab]] Emirates, the complex, which is owned by Sheikh Ahmed bin Saeed Al Maktoum,   is president of the Dubai Civil Aviation Authority, CEO and chairman of which organization, chairman of Dubai World, and Noor Takaful insurance company? |
| -4.838 | `motion` | train | David G. Arnold, is a British film composer, he received a Grammy Award for Best Instrumental Composition Written for a [[Motion]] Picture or for Television and for "Sherlock", a a crime drama television series based on who's author? |
| -4.812 | `brooklyn` | train | Adolph Louis Camilli, was an American first baseman in Major League Baseball who spent most of his career with the Philadelphia Phillies and [[Brooklyn]] Dodgers, his brother, who boxed under which name, was an Italian-American boxer who fought professionally as a heavyweight, died of cerebral hemorrhaging following a 1930 match with Max Baer? |
| -4.810 | `angeles` | train | Kenneth Moore Whisenhunt, is an American football coach who is the offensive coordinator for the Los [[Angeles]] Chargers of the National Football League (NFL), previously, he was known for his offensive background, including the success he had with the Pittsburgh Steelers in his three years as their offensive coordinator under which former professional American football coach and player in the National Football League (NFL), and in  15 seasons as head coach of the Pittsburgh Steelers, the team won eight division titles and made 10 playoff appearances? |
| -4.805 | `supporting` | train | What year featured a romantic comedy film that had a supporting performance from a 1977 Primetime Emmy Award winner for Outstanding [[Supporting]] Actress - Comedy Series? |
| -4.804 | `american` | train | What was the first name of the manager of the sixth-place team in the 1891 season of the [[American]] Association baseball league? |
| -4.803 | `diego` | train | Don Orsillo is the sports commentator play-by-play announcer for the San [[Diego]] Padres on Fox Sports San Diego, Orsillo was the television voice of the Boston Red Sox  from 2001 to 2015, on the NESN (New England Sports Network) is an American regional sports cable and satellite television network, that is owned by a joint venture of which organization? |
| -4.802 | `los` | train | What is the birthday of the left-handed hitter who hit 28 home runs for the [[Los]] Angeles Dodgers in 1991? |

## 2. Word pieces

Mean z of the 8,573 word pieces that occur at least 20 times.

| highest | mean z | count | lowest | mean z | count |
|---|---|---|---|---|---|
| `##ij` | +2.095 | 46 | `hampshire` | -3.083 | 216 |
| `##rdi` | +2.042 | 39 | `los` | -2.989 | 252 |
| `mc` | +1.999 | 452 | `angeles` | -2.877 | 224 |
| `mcc` | +1.977 | 218 | `hong` | -2.798 | 307 |
| `##dr` | +1.937 | 28 | `kong` | -2.729 | 310 |
| `ronnie` | +1.926 | 26 | `newark` | -2.707 | 25 |
| `dug` | +1.902 | 31 | `vietnam` | -2.697 | 45 |
| `der` | +1.884 | 172 | `cavaliers` | -2.697 | 29 |
| `##rma` | +1.877 | 47 | `portsmouth` | -2.542 | 27 |
| `##jk` | +1.871 | 27 | `nassau` | -2.530 | 37 |
| `##trom` | +1.831 | 30 | `staten` | -2.478 | 21 |
| `##rh` | +1.818 | 46 | `wales` | -2.467 | 230 |
| `remix` | +1.813 | 60 | `newcastle` | -2.465 | 33 |
| `##yd` | +1.788 | 26 | `infantry` | -2.457 | 65 |
| `rid` | +1.784 | 21 | `diego` | -2.451 | 95 |
| `lass` | +1.770 | 24 | `connecticut` | -2.407 | 39 |
| `dem` | +1.765 | 43 | `virginia` | -2.378 | 250 |
| `##hri` | +1.754 | 38 | `francisco` | -2.351 | 127 |
| `dogg` | +1.750 | 26 | `jets` | -2.336 | 30 |
| `rig` | +1.745 | 32 | `afl` | -2.334 | 49 |
| `##ych` | +1.734 | 20 | `handed` | -2.331 | 41 |
| `##hli` | +1.710 | 26 | `adelaide` | -2.329 | 193 |
| `ron` | +1.707 | 155 | `berkeley` | -2.316 | 37 |
| `dr` | +1.674 | 377 | `patriots` | -2.276 | 29 |
| `ramon` | +1.645 | 48 | `dodgers` | -2.271 | 23 |
| `##tl` | +1.644 | 43 | `denver` | -2.263 | 68 |
| `lynn` | +1.644 | 42 | `buccaneers` | -2.254 | 27 |
| `kn` | +1.624 | 88 | `dolphins` | -2.252 | 28 |
| `remixed` | +1.621 | 34 | `nets` | -2.249 | 20 |
| `dee` | +1.616 | 59 | `2017` | -2.246 | 691 |

## 3. What it detects in a token

AUC: the chance that a token with the property has a higher z than one without. 0.5 is no relation.

| property | share of tokens | AUC | columns at least as strong |
|---|---|---|---|
| pos:ADJ | 5.05% | 0.326 | 0.1% |
| pos:ADP | 10.10% | 0.536 | 72.5% |
| pos:ADV | 1.16% | 0.484 | 84.9% |
| pos:AUX | 4.53% | 0.555 | 66.3% |
| pos:CCONJ | 2.47% | 0.527 | 89.8% |
| pos:DET | 9.44% | 0.362 | 25.9% |
| pos:INTJ | 0.02% | 0.639 | 24.5% |
| pos:NOUN | 16.20% | 0.400 | 13.2% |
| pos:NUM | 2.12% | 0.336 | 7.3% |
| pos:PART | 1.04% | 0.506 | 96.5% |
| pos:PRON | 4.89% | 0.477 | 84.6% |
| pos:PROPN | 25.10% | 0.537 | 67.7% |
| pos:PUNCT | 9.86% | 0.824 | 1.6% |
| pos:SCONJ | 0.65% | 0.627 | 42.4% |
| pos:SYM | 0.07% | 0.303 | 20.3% |
| pos:VERB | 7.27% | 0.431 | 33.9% |
| pos:X | 0.03% | 0.633 | 22.1% |
| entity | 29.35% | 0.483 | 82.6% |
| entity:CARDINAL | 0.56% | 0.448 | 52.0% |
| entity:DATE | 2.65% | 0.307 | 1.6% |
| entity:EVENT | 0.40% | 0.244 | 0.3% |
| entity:FAC | 0.61% | 0.347 | 3.3% |
| entity:GPE | 2.68% | 0.313 | 2.5% |
| entity:LANGUAGE | 0.06% | 0.295 | 34.9% |
| entity:LAW | 0.09% | 0.423 | 20.6% |
| entity:LOC | 0.49% | 0.305 | 2.1% |
| entity:MONEY | 0.03% | 0.475 | 82.2% |
| entity:NORP | 1.51% | 0.274 | 3.9% |
| entity:ORDINAL | 0.43% | 0.347 | 25.5% |
| entity:ORG | 6.91% | 0.419 | 16.3% |
| entity:PERCENT | 0.01% | 0.634 | 32.2% |
| entity:PERSON | 10.60% | 0.698 | 2.5% |
| entity:PRODUCT | 0.22% | 0.507 | 89.8% |
| entity:QUANTITY | 0.10% | 0.532 | 80.5% |
| entity:TIME | 0.04% | 0.475 | 79.7% |
| entity:WORK_OF_ART | 1.97% | 0.508 | 92.1% |
| capitalised | 30.76% | 0.550 | 53.3% |
| function word | 35.39% | 0.465 | 72.1% |
| punctuation | 11.14% | 0.807 | 1.8% |
| number | 2.79% | 0.326 | 4.8% |
| question word | 5.23% | 0.517 | 93.2% |
| continuation piece | 8.13% | 0.640 | 12.5% |

| property | Spearman correlation |
|---|---|
| relative position | +0.008 |
| rarity | -0.077 |

## 4. Properties of the whole question

Each question is summarised by the mean, standard deviation, maximum and minimum of z over its tokens and by the share of its tokens beyond +-2 (tail). Level is tied to the question set (see the last table), so read it within one set.

### all (96,763 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.3% | 0.473 | 0.497 | 0.487 | 0.492 | 0.480 |
| question word: which | 28.4% | 0.464 | 0.537 | 0.493 | 0.449 | 0.515 |
| question word: who | 15.2% | 0.516 | 0.501 | 0.507 | 0.489 | 0.511 |
| question word: whom | 0.7% | 0.438 | 0.502 | 0.407 | 0.470 | 0.467 |
| question word: whose | 0.7% | 0.429 | 0.541 | 0.497 | 0.411 | 0.533 |
| question word: when | 2.9% | 0.534 | 0.424 | 0.419 | 0.550 | 0.441 |
| question word: where | 2.6% | 0.499 | 0.467 | 0.434 | 0.520 | 0.465 |
| question word: why | 0.1% | 0.718 | 0.695 | 0.846 | 0.631 | 0.786 |
| question word: how | 2.7% | 0.492 | 0.583 | 0.574 | 0.478 | 0.531 |
| question word: none | 7.3% | 0.676 | 0.403 | 0.592 | 0.692 | 0.531 |
| type: comparison | 19.4% | 0.699 | 0.381 | 0.567 | 0.710 | 0.488 |
| level: easy | 18.4% | 0.470 | 0.623 | 0.609 | 0.389 | 0.597 |
| level: medium | 58.0% | 0.507 | 0.447 | 0.446 | 0.544 | 0.455 |
| level: hard | 23.6% | 0.515 | 0.469 | 0.483 | 0.533 | 0.480 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.248 | +0.298 | +0.113 | -0.442 | +0.212 |
| n_words | -0.326 | +0.308 | +0.054 | -0.486 | +0.202 |
| n_entities | -0.186 | +0.308 | +0.103 | -0.360 | +0.222 |
| n_PERSON | +0.251 | +0.034 | +0.240 | +0.110 | +0.060 |
| n_ORG | -0.133 | +0.152 | +0.018 | -0.192 | +0.128 |
| n_GPE | -0.172 | +0.170 | -0.035 | -0.228 | +0.115 |
| n_DATE | -0.213 | +0.193 | -0.018 | -0.274 | +0.097 |
| n_NORP | -0.117 | +0.150 | +0.056 | -0.197 | +0.088 |
| n_WORK_OF_ART | -0.002 | -0.039 | +0.036 | -0.005 | -0.022 |
| n_ORDINAL | -0.010 | +0.060 | +0.039 | -0.047 | +0.035 |
| n_CARDINAL | -0.102 | +0.073 | +0.005 | -0.123 | +0.053 |

### test (7,405 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 41.8% | 0.468 | 0.531 | 0.514 | 0.465 | 0.496 |
| question word: which | 25.3% | 0.462 | 0.504 | 0.452 | 0.468 | 0.487 |
| question word: who | 13.9% | 0.546 | 0.460 | 0.498 | 0.529 | 0.505 |
| question word: whom | 0.6% | 0.385 | 0.470 | 0.345 | 0.429 | 0.465 |
| question word: whose | 0.8% | 0.474 | 0.498 | 0.494 | 0.474 | 0.527 |
| question word: when | 2.8% | 0.507 | 0.459 | 0.431 | 0.507 | 0.451 |
| question word: where | 3.2% | 0.503 | 0.457 | 0.427 | 0.526 | 0.457 |
| question word: why | 0.1% | 0.756 | 0.790 | 0.892 | 0.641 | 0.859 |
| question word: how | 3.7% | 0.508 | 0.597 | 0.627 | 0.490 | 0.556 |
| question word: none | 7.7% | 0.630 | 0.435 | 0.584 | 0.653 | 0.546 |
| type: comparison | 20.1% | 0.690 | 0.400 | 0.586 | 0.699 | 0.511 |
| level: easy | 0.0% |  |  |  |  |  |
| level: medium | 0.0% |  |  |  |  |  |
| level: hard | 100.0% |  |  |  |  |  |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.217 | +0.191 | +0.025 | -0.360 | +0.132 |
| n_words | -0.311 | +0.208 | -0.041 | -0.418 | +0.120 |
| n_entities | -0.121 | +0.193 | +0.026 | -0.241 | +0.154 |
| n_PERSON | +0.301 | -0.030 | +0.233 | +0.189 | +0.043 |
| n_ORG | -0.120 | +0.102 | -0.038 | -0.140 | +0.072 |
| n_GPE | -0.172 | +0.135 | -0.096 | -0.193 | +0.080 |
| n_DATE | -0.175 | +0.122 | -0.064 | -0.213 | +0.038 |
| n_NORP | -0.090 | +0.028 | -0.039 | -0.108 | +0.003 |
| n_WORK_OF_ART | +0.008 | -0.065 | +0.017 | +0.020 | -0.035 |
| n_ORDINAL | +0.014 | +0.039 | +0.017 | -0.017 | +0.016 |
| n_CARDINAL | -0.081 | +0.043 | -0.014 | -0.090 | +0.030 |

### dev (4,358 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.4% | 0.465 | 0.491 | 0.476 | 0.490 | 0.484 |
| question word: which | 27.9% | 0.469 | 0.534 | 0.499 | 0.451 | 0.505 |
| question word: who | 15.4% | 0.523 | 0.506 | 0.529 | 0.491 | 0.529 |
| question word: whom | 0.8% | 0.429 | 0.447 | 0.370 | 0.486 | 0.496 |
| question word: whose | 0.5% | 0.426 | 0.604 | 0.560 | 0.384 | 0.532 |
| question word: when | 2.9% | 0.547 | 0.432 | 0.433 | 0.582 | 0.433 |
| question word: where | 2.5% | 0.469 | 0.466 | 0.408 | 0.510 | 0.466 |
| question word: why | 0.0% | 0.621 | 0.847 | 0.886 | 0.697 | 0.909 |
| question word: how | 3.0% | 0.508 | 0.577 | 0.564 | 0.486 | 0.494 |
| question word: none | 7.6% | 0.666 | 0.423 | 0.569 | 0.668 | 0.522 |
| type: comparison | 19.7% | 0.702 | 0.375 | 0.557 | 0.712 | 0.475 |
| level: easy | 19.9% | 0.463 | 0.622 | 0.601 | 0.382 | 0.597 |
| level: medium | 63.2% | 0.510 | 0.436 | 0.437 | 0.559 | 0.454 |
| level: hard | 16.9% | 0.526 | 0.468 | 0.489 | 0.537 | 0.466 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.258 | +0.325 | +0.130 | -0.462 | +0.234 |
| n_words | -0.333 | +0.335 | +0.077 | -0.503 | +0.222 |
| n_entities | -0.176 | +0.327 | +0.133 | -0.367 | +0.237 |
| n_PERSON | +0.261 | +0.041 | +0.247 | +0.098 | +0.069 |
| n_ORG | -0.136 | +0.173 | +0.031 | -0.206 | +0.145 |
| n_GPE | -0.165 | +0.162 | -0.034 | -0.227 | +0.107 |
| n_DATE | -0.202 | +0.188 | +0.012 | -0.260 | +0.099 |
| n_NORP | -0.117 | +0.176 | +0.077 | -0.199 | +0.111 |
| n_WORK_OF_ART | +0.004 | -0.046 | +0.029 | -0.002 | -0.033 |
| n_ORDINAL | -0.034 | +0.078 | +0.025 | -0.077 | +0.051 |
| n_CARDINAL | -0.114 | +0.082 | +0.024 | -0.137 | +0.049 |

### train (85,000 questions)

| property | share of questions | AUC mean | AUC std | AUC max | AUC min | AUC tail |
|---|---|---|---|---|---|---|
| question word: what | 39.1% | 0.473 | 0.495 | 0.485 | 0.494 | 0.478 |
| question word: which | 28.7% | 0.464 | 0.540 | 0.495 | 0.448 | 0.517 |
| question word: who | 15.3% | 0.513 | 0.503 | 0.507 | 0.486 | 0.510 |
| question word: whom | 0.7% | 0.443 | 0.508 | 0.415 | 0.473 | 0.465 |
| question word: whose | 0.7% | 0.425 | 0.543 | 0.495 | 0.406 | 0.534 |
| question word: when | 3.0% | 0.536 | 0.421 | 0.418 | 0.552 | 0.440 |
| question word: where | 2.6% | 0.500 | 0.469 | 0.437 | 0.520 | 0.466 |
| question word: why | 0.0% | 0.711 | 0.666 | 0.833 | 0.620 | 0.760 |
| question word: how | 2.6% | 0.489 | 0.583 | 0.568 | 0.475 | 0.531 |
| question word: none | 7.2% | 0.680 | 0.399 | 0.594 | 0.697 | 0.530 |
| type: comparison | 19.3% | 0.700 | 0.379 | 0.566 | 0.711 | 0.487 |
| level: easy | 19.9% | 0.471 | 0.623 | 0.610 | 0.390 | 0.597 |
| level: medium | 62.8% | 0.510 | 0.434 | 0.435 | 0.555 | 0.445 |
| level: hard | 17.3% | 0.515 | 0.471 | 0.484 | 0.532 | 0.482 |

| property | Spearman mean | Spearman std | Spearman max | Spearman min | Spearman tail |
|---|---|---|---|---|---|
| n_tokens | -0.250 | +0.305 | +0.119 | -0.448 | +0.216 |
| n_words | -0.327 | +0.314 | +0.061 | -0.490 | +0.208 |
| n_entities | -0.192 | +0.315 | +0.108 | -0.368 | +0.226 |
| n_PERSON | +0.246 | +0.039 | +0.240 | +0.105 | +0.060 |
| n_ORG | -0.134 | +0.155 | +0.022 | -0.195 | +0.132 |
| n_GPE | -0.172 | +0.173 | -0.031 | -0.231 | +0.118 |
| n_DATE | -0.216 | +0.198 | -0.016 | -0.279 | +0.101 |
| n_NORP | -0.118 | +0.157 | +0.061 | -0.203 | +0.092 |
| n_WORK_OF_ART | -0.003 | -0.037 | +0.037 | -0.007 | -0.021 |
| n_ORDINAL | -0.011 | +0.061 | +0.042 | -0.048 | +0.035 |
| n_CARDINAL | -0.103 | +0.075 | +0.005 | -0.125 | +0.055 |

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
| chosen | `pos:PUNCT & last third of the question` | 6.1% | 0.864 | 0.864 | 9.2% | +1.18 | -0.12 |
| runner-up | `punctuation & last third of the question` | 6.5% | 0.852 | 0.852 | 9.1% | +1.14 | -0.12 |
| runner-up | `pos:PUNCT & punctuation` | 9.9% | 0.824 | 0.825 | 11.5% | +1.01 | -0.16 |
| runner-up | `pos:PUNCT` | 9.9% | 0.824 | 0.825 | 11.5% | +1.01 | -0.16 |
| runner-up | `punctuation` | 11.1% | 0.806 | 0.807 | 11.3% | +0.94 | -0.17 |
| most variance | `pos:PUNCT & punctuation` | 9.9% | 0.824 | 0.825 | 11.5% | +1.01 | -0.16 |
