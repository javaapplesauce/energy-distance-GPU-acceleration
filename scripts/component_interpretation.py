"""Stage 4 of the component analysis (``docs/next_steps.md`` section 4): what is each column
sensitive to, in words?

Writes one evidence card per column or direction to ``results/components/cards/`` as
``<encoder>__<card>.json`` (the record) and ``.md`` (the same, readable). A direction is a
vector of 768 weights over the z-scored columns; ``--directions`` reads a JSON file
``{"<card name>": [768 weights], ...}``. With ``--name`` an overview of the run, one line per
card, is written to ``<encoder>__<name>.json`` and ``.md``. No win/lose label is involved.

Run ``--all-columns`` once per encoder first. It writes the probes of all 768 columns to
``results/components/probes__<encoder>__all-columns.json``, and every later card then says
how many of the 768 columns detect the same thing at least as well. Most columns detect
something, so a card's verdict means little without that comparison.

    uv run python scripts/component_interpretation.py --columns 308 0 421            # untrained DistilBERT
    uv run python scripts/component_interpretation.py --encoder ed128-s42 --columns 308
    uv run python scripts/component_interpretation.py --directions dirs.json --name pooled
    uv run python scripts/component_interpretation.py --basis ica --rank 64 --columns 0 1 2
    uv run python scripts/component_interpretation.py --all-columns                  # probes for all 768 columns

Needs the ``analysis`` dependency group, the cached token vectors of the encoder
(``scripts/encode_queries.py``), and once the network for the original HotpotQA types.
"""

import argparse
import json
import time

import torch

from edgpu import components as C
from edgpu import interpret as I

parser = argparse.ArgumentParser()
parser.add_argument("--encoder", default=C.BASE, help=f"{C.BASE} (untrained) or a model key such as ed128-s42")
parser.add_argument("--columns", type=int, nargs="*", default=[], help="columns, or axes of --basis, to describe")
parser.add_argument("--directions", help='JSON file {"<card name>": [768 weights over the z-scored columns]}')
parser.add_argument("--name", help="label of the run; writes an overview of its cards under this name")
parser.add_argument("--basis", choices=["pca", "ica"], help="describe axes of a rotated basis instead of columns")
parser.add_argument("--rank", type=int, default=64, help="number of axes of --basis")
parser.add_argument("--all-columns", action="store_true", help="probe all 768 columns (or every axis of --basis)")
parser.add_argument("--sets", nargs="+", choices=I.SETS, help="question sets; default: every cached one")
parser.add_argument("--no-special", action="store_true", help="leave [CLS] and [SEP] out everywhere")
parser.add_argument("--seed", type=int, default=0, help="chooses the half of the questions that picks the rule")
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
if not (args.columns or args.directions or args.all_columns):
    parser.error("nothing to do: give --columns, --directions or --all-columns")
torch.set_num_threads(args.threads)

SUFFIX = "-no-special" if args.no_special else ""


def table(header: list[str], rows: list[list], signed: bool = False) -> list[str]:
    number = "{:+.3f}" if signed else "{:.3f}"
    cell = lambda v: "" if v is None else number.format(v) if isinstance(v, float) else str(v).replace("|", "\\|")
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(cell, r)) + " |" for r in rows), ""]


def rule_row(r: dict) -> list:
    return [f"`{r['rule']}`", f"{r['share_of_tokens']:.1%}", r["choosing_auc"], r["held_out_auc"],
            f"{r['held_out_variance_explained']:.1%}", f"{r['mean_when_true']:+.2f}", f"{r['mean_when_false']:+.2f}"]


def render(card: dict) -> str:
    """A card as markdown, for reading. The JSON is the record; this adds nothing to it."""
    d, direction, t = card["description"], card["direction"], card["description"]["thresholds"]
    what = f"column {direction['column']}" if direction["column"] is not None else f"direction `{card['name']}`"
    sets = ", ".join(f"{s['questions']:,} {name}" for name, s in card["sets"].items())
    lines = [
        f"# {card['encoder']}, {what}", "",
        f"**Verdict: {d['verdict']}.** Rule chosen on half of the questions: `{d['rule']}`, true for "
        f"{d['share_of_tokens']:.1%} of tokens. On the other half the value separates the tokens where the rule "
        f"holds from the rest with AUC {d['held_out_auc']:.3f}, and the rule explains "
        f"{d['held_out_variance_explained']:.1%} of the value's variance (mean z {d['mean_when_true']:+.2f} where it "
        f"holds, {d['mean_when_false']:+.2f} elsewhere)." + compared(d), "",
        f"Values are z-scores: {card['z_transform']}. Questions: {sets}; "
        f"{sum(s['tokens'] for s in card['sets'].values()):,} tokens, [CLS] and [SEP] "
        f"{'included' if card['special_tokens_included'] else 'left out'}; token limit {card['max_seq_len']}. "
        f"Over all tokens the value has mean {card['values']['mean']:+.2f}, standard deviation "
        f"{card['values']['sd']:.2f}, range {card['values']['min']:+.2f} to {card['values']['max']:+.2f}.", "",
    ]
    if direction["column"] is None:
        weights = ", ".join(f"{c}: {w:+.3f}" for c, w in direction["largest_weights"])
        lines += [f"Largest weights (column: weight, after scaling the value to unit variance): {weights}", ""]

    lines += ["## 1. Tokens that set it off", ""]
    for end in ("highest", "lowest"):
        lines += [f"### {end.capitalize()} z", ""]
        lines += table(["z", "word piece", "set", "question, with the token in [[ ]]"],
                       [[x["z"], f"`{x['piece']}`", x["set"], x["question"]] for x in card["tokens"][end]], signed=True)

    w = card["word_pieces"]
    lines += ["## 2. Word pieces", "",
              f"Mean z of the {w['pieces']:,} word pieces that occur at least {w['min_count']} times.", ""]
    lines += table(["highest", "mean z", "count", "lowest", "mean z", "count"],
                   [[f"`{a['piece']}`", a["mean_z"], a["count"], f"`{b['piece']}`", b["mean_z"], b["count"]]
                    for a, b in zip(w["highest"], w["lowest"])], signed=True)

    p = card["probes"]
    lines += ["## 3. What it detects in a token", "",
              "AUC: the chance that a token with the property has a higher z than one without. 0.5 is no relation.", ""]
    others = p.get("share_of_columns_as_strong")
    lines += table(["property", "share of tokens", "AUC", *(["columns at least as strong"] if others else [])],
                   [[name, f"{p['share_of_tokens'][name]:.2%}", auc, *([f"{others[name]:.1%}"] if others else [])]
                    for name, auc in p["auc"].items()])
    lines += table(["property", "Spearman correlation"], [[name, rho] for name, rho in p["spearman"].items()], True)

    lines += ["## 4. Properties of the whole question", "",
              "Each question is summarised by the mean, standard deviation, maximum and minimum of z over its "
              "tokens and by the share of its tokens beyond +-2 (tail). Level is tied to the question set (see the "
              "last table), so read it within one set.", ""]
    for group, q in card["questions"].items():
        lines += [f"### {group} ({q['questions']:,} questions)", ""]
        lines += table(["property", "share of questions", *(f"AUC {s}" for s in q["summaries"])],
                       [[name, f"{q['share_of_questions'][name]:.1%}", *auc] for name, auc in q["auc"].items()])
        lines += table(["property", *(f"Spearman {s}" for s in q["summaries"])],
                       [[name, *rho] for name, rho in q["spearman"].items()], signed=True)
    lines += ["### Type and level of the questions in each set", ""]
    mix = lambda m, field: ", ".join(f"{k} {n:,}" for k, n in m[field].items())
    lines += table(["set", "questions", "type", "level"], [[name, f"{m['questions']:,}", mix(m, "type"), mix(m, "level")]
                                                           for name, m in card["question_mix"].items()])

    lines += ["## 5. Tested description", "",
              f"{d['candidates']} candidate rules, each holding and failing for at least {t['min_share']:.0%} of the "
              f"tokens in each half. The rule with the AUC furthest from 0.5 on {d['tokens_choosing']:,} tokens (first "
              f"row) was scored on the other {d['tokens_held_out']:,}. Verdict: clear if the held-out AUC is at least "
              f"{t['clear']} or at most {1 - t['clear']:.2f}, partial from {t['partial']} or down to "
              f"{1 - t['partial']:.2f}, otherwise no clear meaning. The runners-up and the rule that explains most "
              f"variance are context; they do not enter the verdict.", ""]
    header = ["rule", "share of tokens", "AUC when chosen", "held-out AUC", "held-out variance explained",
              "mean z where true", "mean z where false"]
    lines += table(["", *header], [["chosen", *rule_row(d)], *(["runner-up", *rule_row(r)] for r in d["runners_up"]),
                                   ["most variance", *rule_row(d["most_variance"])]])
    return "\n".join(lines)


def compared(d: dict) -> str:
    """How a card's chosen rule stands among all columns, if ``--all-columns`` was run for this encoder."""
    if d.get("share_of_columns_as_strong") is None:
        return ""
    v = d["verdicts_of_all_columns"]
    return (f" Of all {sum(v.values())} columns, {d['share_of_columns_as_strong']:.1%} separate this rule at least as "
            f"well; their own verdicts are {v['clear']} clear, {v['partial']} partial and {v['no clear meaning']} no "
            f"clear meaning.")


def overview(cards: list[dict]) -> str:
    """One line per card of a run."""
    lines = [f"# {args.encoder}: {args.name}", ""]
    share = lambda d: d.get("share_of_columns_as_strong")
    as_strong = lambda d: "" if share(d) is None else f"{share(d):.1%}"
    lines += table(["card", "verdict", "rule", "share of tokens", "AUC when chosen", "held-out AUC",
                    "held-out variance explained", "mean z where true", "mean z where false", "columns at least as strong"],
                   [[f"[{c['name']}]({args.encoder}__{c['name']}.md)", c["description"]["verdict"],
                     *rule_row(c["description"]), as_strong(c["description"])] for c in cards])
    return "\n".join(lines)


def directions() -> tuple[torch.Tensor, list[str]]:
    """Everything asked for on the command line as one [768, k] basis with a card name per direction."""
    parts, names = [], []
    if args.columns and args.basis:
        rotated = (I.pca_basis if args.basis == "pca" else I.ica_basis)(args.encoder, args.rank)
        parts.append(rotated[:, args.columns])
        names += [f"{args.basis}{args.rank}-{j}{SUFFIX}" for j in args.columns]
    elif args.columns:
        parts.append(I.one_hot(args.columns))
        names += [f"col{j}{SUFFIX}" for j in args.columns]
    if args.directions:
        with open(args.directions) as f:
            given = json.load(f)
        parts.append(torch.tensor(list(given.values()), dtype=torch.float64).T)
        names += [f"{name}{SUFFIX}" for name in given]
    return torch.cat(parts, 1), names


start = time.perf_counter()
tokens = I.load_tokens(args.encoder, tuple(args.sets) if args.sets else None, special=not args.no_special)
print(f"{args.encoder}: {', '.join(tokens.sets)} | {len(tokens.questions):,} questions, {len(tokens.table):,} tokens "
      f"| loaded in {time.perf_counter() - start:.0f} s", flush=True)
all_columns = C.RESULTS / f"probes__{args.encoder}__all-columns{SUFFIX}.json"

if args.all_columns:
    start = time.perf_counter()
    basis = (I.pca_basis if args.basis == "pca" else I.ica_basis)(args.encoder, args.rank) if args.basis else None
    result = I.probe_all(tokens, basis, args.seed, n_jobs=args.threads)
    path = all_columns
    if args.basis:
        path = all_columns.with_name(f"probes__{args.encoder}__{args.basis}{args.rank}{SUFFIX}.json")
    path.write_text(json.dumps(result))
    print(f"{len(result['auc'])} rows x {len(result['yes_no'])} rules in {time.perf_counter() - start:.0f} s | "
          f"verdicts {result['verdicts']} -> {path.relative_to(I.CACHE.parent)}", flush=True)

if args.columns or args.directions:
    start = time.perf_counter()
    # The yardstick for every AUC on a card, if it exists for exactly these tokens.
    reference = json.loads(all_columns.read_text()) if all_columns.exists() else None
    if reference is not None and list(reference["sets"]) != list(tokens.sets):
        print(f"{all_columns.name} covers {', '.join(reference['sets'])}: not used for comparison", flush=True)
        reference = None
    cards = I.cards(tokens, *directions(), seed=args.seed, n_jobs=args.threads, reference=reference)
    out = C.RESULTS / "cards"
    out.mkdir(parents=True, exist_ok=True)
    for card in cards:
        stem = f"{args.encoder}__{card['name']}"
        (out / f"{stem}.json").write_text(json.dumps(card, indent=1))
        (out / f"{stem}.md").write_text(render(card))
        d = card["description"]
        print(f"{card['name']}: {d['verdict']} | {d['rule']} | held-out AUC {d['held_out_auc']:.3f}, variance explained "
              f"{d['held_out_variance_explained']:.1%}, {d['share_of_tokens']:.1%} of tokens", flush=True)
    if args.name:
        stem = f"{args.encoder}__{args.name}{SUFFIX}"
        (out / f"{stem}.json").write_text(json.dumps([{"name": c["name"], **c["description"]} for c in cards], indent=1))
        (out / f"{stem}.md").write_text(overview(cards))
    print(f"{len(cards)} cards in {time.perf_counter() - start:.0f} s -> {out.relative_to(I.CACHE.parent)}/", flush=True)
