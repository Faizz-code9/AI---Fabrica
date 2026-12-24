## Current interactive pilot

Run `python predict.py "photo.jpg"` from the project directory. This supersedes the six-label default below. Confirm, correct or skip the closest visual match. One example project per category checks the usable rectangle in either orientation. These are provisional sewing ideas, not tested patterns. Check grain, stretch and pile direction before cutting.

Run `python visual_test.py` to reproduce the four-way screening on the saved sample. The quantized Marqo FashionCLIP model matched 50/60 catalogue tags (denim 14, lace 11, velvet 12, satin 13 out of 15 each). See visual_pilot/sources.csv and visual_pilot/visual.csv. Scores are cosine similarities.

Source: [FabNet-3k](https://github.com/kolon3d-prog/FabNet-3k), Isadchenko Yevhen (2026), CC BY 4.0. sample_visual.py selected 15 filenames per whole-word tag with seed 72, excluding the prior sample and files matching multiple target tags. All 120 image hashes were distinct. Tags may describe just part of a product. The old and new tasks use different images and categories. No general accuracy claim follows.

Next validation should use fresh phone photos grouped by physical item, with other fabrics and non-fabric inputs included. Check errors, how often users correct suggestions, and whether projects fit the actual scrap. Keep a separate untouched evaluation group if training later.

