# Setting up Label Studio on your laptop

You received a folder `annotator_<k>` with your tasks. Everything runs locally; nothing leaves
your laptop until you send back the export files.

## 1. Install and start (once)

```sh
# Python 3.10-3.12; any of these works:
uv tool install label-studio          # or:  pipx install label-studio   /   pip install label-studio
label-studio start                     # opens http://localhost:8080
```

Create a local account when asked (any e-mail and password; it stays on your laptop).

## 2. Create your projects

**Option A, script (recommended).** In Label Studio, open *Account & Settings*, then *Personal
Access Token*, and create a token. Then, in a terminal (plain Python 3, no extra packages):

```sh
python path/to/annotator_<k>/locobench_study_projects.py --bundle path/to/annotator_<k> \
    --url http://localhost:8080 --token <your token>
```

This reads `projects.json` and creates the eight projects below, with the right interface and
settings, and imports your tasks.

**Option B, by hand.** For each project below, use *Create Project*. Name it, then under
*Labeling Setup* choose *Custom template*, paste the content of the config file under *Code*,
and save. Under *Data Import*, upload the task file. Then, in the project's *Settings*: under
*General*, set *Task sampling: Sequential*; under *Annotation*, set *Maximum annotations per
task: 1* and turn off *Show skip button*.

| Session | Project | Config | Tasks |
|---|---|---|---|
| 1 | Coherence S1 practice A0: pairs | `naive_pairs.xml` | `practice_blockA0.json` |
| 1 | Coherence S1 block A0: pairs | `naive_pairs.xml` | `blockA0_pairs.json` |
| 1 | Coherence S1 practice A: pairs | `edit_pairs.xml` | `practice_blockA.json` |
| 1 | Coherence S1 block A: pairs | `edit_pairs.xml` | `blockA_pairs.json` |
| 2 | Coherence S2 practice B1: ratings | `answer_rating.xml` | `practice_blockB1.json` |
| 2 | Coherence S2 block B1: ratings | `answer_rating.xml` | `blockB1_ratings.json` |
| 2 | Coherence S2 practice B2: relations | `relation_check.xml` | `practice_blockB2.json` |
| 2 | Coherence S2 block B2: relations | `relation_check.xml` | `blockB2_relations.json` |

## 3. Annotate

Work through the projects in the order of the table, in two sessions of about 1.5 hours.
`brief.md` is read one part at a time:
- Session 1: read Part 1 of `brief.md` only. Do practice A0, read the *Practice A0* section of
  `practice_answers.md`, and do block A0. Only then read Part 2, do practice A, read the
  *Practice A* section, and do block A.
- Session 2: read Part 3. Do practice B1 and B2, then block B1, and finish block B1 before you
  open block B2.

Use *Label All Tasks*, so the screens come in their fixed order. Submit each screen; do not skip
or revisit screens.

## 4. Export and send back

When you finish a block, open the project, click *Export*, choose **JSON**, and save the file as
`blockA0.json`, `blockA.json`, `blockB1.json` or `blockB2.json`. After each session, send that
session's files (and, after session 2, your questionnaire answers) to the coordinator, who puts
them under `docs/arr2027/coherence/study/exports/annotator_<k>/`. Do not edit them.

## Troubleshooting

- *401 Unauthorized* from the script: the token must be a Personal Access Token, or a legacy
  token if your organization has legacy tokens enabled; the script tries both
  (`--scheme token|bearer` forces one).
- A port already in use: `label-studio start --port 8090`, and pass `--url
  http://localhost:8090` to the script.
