Pre-relabel judge outputs (seventh review, D4). These verdict-aware judges were shown the old
LoCoBench labels, in which both members of every exhaustive-alternative pair were TRUE. The live
files keep the rows of the 108 unaffected families (identical prompts) and re-run the 132 relabelled
families.

Pre-repair judge outputs (LoCoBench review 2026-11-28, D4): `*.pre-repair.jsonl` were shown the
labels before the label repair of 18 claims in 14 families (f042, f052, f067, f071, f076, f111,
f112, f132, f159, f175, f179, f186, f190, f193). The live files drop those families' rows (the 68
items whose claim list changed, and every ladder of those families for the pairwise judge) and
re-run them; all other prompts are identical.
