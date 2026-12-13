"""The prompts of the answering model (package D2, 16.11.2026): one text file per prompt in prompts/, with fields
written {{name}} that the code fills. The SHA256 of each file goes into the run line of the log.

  system     the instructions: the JSON reply, the labels, citing, asking for more of a workbook
  answer     the question, the source list, the guides and the evidence of the pack
  follow_up  the same with what the follow-up rounds added
  no_source  the question, the source list and the guides when no source can be read; the honest answer
  repair     a prompt again after a reply that could not be used
  agent_system  the agent's instructions (#680, 20.11.2026): the model plans, code finds and computes
  select     the agent's stage 1: the question and the listing of its sheets and tables, to pick from
  plan       the agent's plan: the question and the catalogues of its sources
  revise     the agent's plan again (#681, 20.11.2026): the question, the catalogues, the previous plan and its errors
             with their closest labels
  answer_check  a final answer again (package A, 25.11.2026): the exact reasons the deterministic checks gave
  understand_system  the instructions of the understanding phase (package D1, 25.11.2026): the JSON of roles
  understand  the question with its Context, the program's notes, the operations and the attempt
  choose_table_system, choose_table  phase 5 (29.11.2026): the tables the program offers per part, chosen by letter
  choose_columns_system, choose_columns  phase 6 (29.11.2026): the columns and values offered in the chosen tables
  period_pick_system  the instructions of the pick of the program's periods (exp/p4, 29.11.2026): a letter per part
  period_pick  the question with its Context, each part with its time words and lettered options, and the attempt
  family_answer_system, family_answer  the answer of a family of facts (30.11.2026): the question, the guide, the
             labelled facts and the family's notes
  family_kinds_system, family_kinds, family_part_system, family_part  skeleton v2 (30.11.2026): the kinds of facts
             chosen for each part of the question, and the short answer of one part
  gtfs_pick_system, gtfs_pick  the optional call of the GTFS family: what its program cannot read from the question
             and its Context
  tables_request_system, tables_request  call A of the tables family: the analysis requests of the model
  linked_ask_system, linked_ask  the optional call of the linked-tables family (30.11.2026): a small closed request of
             computations that its program checks on the data and runs
  linked_choose_system, linked_choose  the closed choice among two or three labels of one field that the program could
             not decide between (30.11.2026)

A field must be given, and given text: a section without content is filled with EMPTY, which the system prompt
explains. A value is put in once and never read for fields again.
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

# The prompts only the legacy DSL agent uses (#680, 20.11.2026; revise since #681).
AGENT_PROMPTS = ("agent_system", "select", "plan", "revise")
# The prompts only the SQL v2 agent uses (Round 001).
SQL_PROMPTS = ("sql_system", "sql_turn")
# The prompt of the answer check of package A (25.11.2026), on both routes.
ANSWER_CHECK_PROMPT = "answer_check"
# The prompts of the understanding phase of package D1 (25.11.2026), and subphases P3-P5 of D1-P (27.11.2026).
UNDERSTAND_PROMPTS = ("understand_system", "understand")
UNDERSTAND_SUBPHASE_PROMPTS = (
    "understand_p3_system",
    "understand_p3",
    "understand_p4_system",
    "understand_p4",
    "understand_p5_system",
    "understand_p5",
)
# The prompts of the program's parts and ops (phases 2 and 3, experiment of 29.11.2026): the system of the choices,
# the choice of a split, the choice of the ops, the block that hands the parts to the understanding call, and the
# line that asks the understanding call again with the parts as mandatory (decision of 30.11.2026).
PROGRAM_PARTS_PROMPTS = ("understand_parts_system", "understand_parts_split", "understand_parts_ops",
                         "understand_parts_block", "understand_parts_again")
# The prompts of phases 5 and 6 (the owner's design of 29.11.2026): the model chooses tables, then columns and values.
CHOOSE_LINKS_PROMPTS = ("choose_table_system", "choose_table", "choose_columns_system", "choose_columns")
# The prompts of the pick of the program's periods (exp/p4, the owner's design of 29.11.2026).
PERIOD_PROMPTS = ("period_pick_system", "period_pick")
# The prompts of the families of facts (30.11.2026): the answer from the labelled facts, the same for every family, and
# the optional pick of the GTFS family, of what its program cannot read.
FAMILY_PROMPTS = ("family_answer_system", "family_answer", "family_kinds_system", "family_kinds",
                  "family_part_system", "family_part")
GTFS_PROMPTS = ("gtfs_pick_system", "gtfs_pick")
# The call A of the tables family: the model writes the analysis requests in a closed JSON grammar.
TABLES_PROMPTS = ("tables_request_system", "tables_request")
LINKED_PROMPTS = ("linked_ask_system", "linked_ask", "linked_choose_system", "linked_choose")
PROMPT_NAMES = ("system", "answer", "follow_up", "no_source", "repair", "agent_system", "select", "plan", "revise",
                "sql_system", "sql_turn", "answer_check", *UNDERSTAND_PROMPTS, *UNDERSTAND_SUBPHASE_PROMPTS,
                *PROGRAM_PARTS_PROMPTS, *CHOOSE_LINKS_PROMPTS, *PERIOD_PROMPTS,
                *FAMILY_PROMPTS, *GTFS_PROMPTS, *TABLES_PROMPTS, *LINKED_PROMPTS)
PROMPTS_FOLDER = "prompts"
# What an empty section of a prompt says.
EMPTY = "(none)"
_FIELD = re.compile(r"\{\{([a-z_]+)\}\}")


class PromptError(Exception):
    """A prompt file is missing, empty or not UTF-8, or a field is missing, empty or unknown."""


@dataclass(frozen=True)
class Prompts:
    texts: Mapping[str, str]
    # The SHA256 of each file as it is on disk.
    hashes: Mapping[str, str]

    def fields(self, name: str) -> set[str]:
        return set(_FIELD.findall(self.texts[name]))

    def fill(self, name: str, **values: object) -> str:
        wanted = self.fields(name)
        missing = sorted(wanted - set(values))
        unknown = sorted(set(values) - wanted)
        empty = sorted(key for key in wanted & set(values)
                       if not isinstance(values[key], str) or not values[key].strip())
        for problem, keys in (("missing", missing), ("unknown", unknown), ("empty", empty)):
            if keys:
                raise PromptError(f"The prompt {name}: {problem} field(s) {', '.join(keys)}.")
        return _FIELD.sub(lambda match: values[match[1]], self.texts[name])


def load_prompts(folder: Traversable | Path | None = None) -> Prompts:
    """The prompts of `folder`, by default those of this package."""
    folder = resources.files(__package__).joinpath(PROMPTS_FOLDER) if folder is None else folder
    texts, hashes = {}, {}
    for name in PROMPT_NAMES:
        path = folder.joinpath(f"{name}.txt")
        if not path.is_file():
            raise PromptError(f"The prompt file {name}.txt is missing.")
        data = path.read_bytes()
        try:
            text = data.decode("utf-8").strip()
        except UnicodeDecodeError as error:
            raise PromptError(f"The prompt file {name}.txt is not UTF-8 text ({error.reason}).") from error
        if not text:
            raise PromptError(f"The prompt file {name}.txt is empty.")
        texts[name], hashes[name] = text, hashlib.sha256(data).hexdigest()
    return Prompts(texts, hashes)
