# Test scenes

Held-out scene sets for closed-loop policy evaluation. One subfolder per set; each is
self-contained (selection script, `selected_scenes.json`, `scenes_index.json`, and one folder per
scene holding a mini `dataset.hdf5` with the recorded episode, the run `config.json`, and `scene.json`).

| Set | Source dataset | Scenes | Notes |
|---|---|---|---|
| `irregular_single_dest_test50/` | `datasets/irregular_objects_5000_a100_batches128_20261028T143308Z` | 50 | 40 kitchen x category cells (5 kitchens x 8 categories) + 10 extras favouring rarer destinations/styles. Selection seed 20261102. The source batch of every scene is excluded from training data. |
| `rigid_icl_test50/` | `datasets/rigid_objects_5000_parallel128_ik_banks` (converted: `rigid_groot/`) | 50 | Uniform random sample (seed 20261031) of the 4,185 converted conditions, for the rigid in-context GR00T run `c3903_20k_no_context_stage_20261030`. Drawn from all splits (40 train / 6 test / 4 validation), so only 10 are held out. |

Add new sets as new subfolders; keep a selection script and seed with each set.
