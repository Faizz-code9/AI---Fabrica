# Textile Loop AI training report

The web studio uses a logistic regression classifier trained on frozen, normalized Marqo FashionCLIP embeddings. The five outputs are Denim, Lace, Satin, Velvet and Other. Other prompts manual selection. Photo quality and semantic checks can also suppress suggestions. If the classifier file is absent, the studio uses the original zero-shot screening rules. The earlier CLI and PPT review describe the baseline.

## Data

- [FabNet-3k](https://github.com/kolon3d-prog/FabNet-3k), Isadchenko Yevhen, CC BY 4.0. Filenames supply weak labels. The 133 earlier files yielded 127 development images after manual exclusion of five suspect names and byte-level deduplication. The 61 newly sampled files yielded 49 test examples after ten filename exclusions and deduplication. See train_heads.py for the exclusion list. Multiple colour variants remain. Results are exploratory because the photos come from one catalogue and label review cannot confirm construction.
- [DTD partition 1](https://huggingface.co/datasets/Multimodal-Fatima/DTD_parition1_test), based on the Oxford Describable Textures Dataset. Used only for a supplementary check. On 24 examples across six texture tags, the live rules withheld 18 and returned lace for six, including four marked lacelike. Texture tags are not fabric ground truth. No new accuracy figure is inferred from these examples.
- Photos provided to the web studio are not automatically used for training.

## Comparison

Backbones stayed frozen. Four-fold stratified grouped development validation with approximate family groups selected the FashionCLIP head by macro recall (77.2%). MobileNetV2 and EfficientNetB0 both scored about 69%. This measures the trained five-class head. No end-to-end fine-tuning was performed.

| Method | Correct top result on 34 supported photos | Withheld on 15 unsupported photos |
|---|---:|---:|
| Original app with screening | 22 | 9 |
| MobileNetV2 head | 23 | 10 |
| EfficientNetB0 head | 27 | 13 |
| FashionCLIP head | 27 | 13 |
| Updated app including quality and non-fabric checks | 24 | 13 |

The original unscreened four-way prompt ranked 26/34 correctly and always guessed on unsupported inputs. The new app displayed 27 suggestions, including two incorrect satin suggestions on unsupported items and one satin labelled velvet. It withheld ten supported photos, including three velvet examples rejected by the exposure check. Do not generalize to phone photos. A separate field test needs multiple physical samples per style, including dark fabrics, and fresh non-fabric and unsupported examples.

## Local reproduction

Run from the project directory with the stored photos and cached vectors. Use python train_heads.py --test to regenerate the three heads and results.csv, followed by python evaluate_live.py to regenerate holdout_live.csv and texture_check_live.csv. Restart server.py after replacing the model. collect_holdout.py and collect_textures.py document sampling. cache_features.py, extract_cnn.py and extract_clip.py produce the feature caches. Set KERAS_HOME to the absolute experiment/keras directory to reuse downloaded CNN weights. The frozen ONNX models remain under marqo.

Project guides are draft patterns. Time and difficulty are approximate and the instructions have not been physically trialled. Dimensions apply to a single intact rectangle and can be rotated. Check nap, stretch and seam allowances before cutting.
