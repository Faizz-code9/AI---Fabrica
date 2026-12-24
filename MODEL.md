# Textile Loop AI model

Run `python classify.py` for the supplied wool example or `python classify.py "photo.jpg" "another.png"` for local photos. Tested with Python 3.14.6, TensorFlow 2.22.1, Keras 3.16.0, Pillow, NumPy and h5py.

The [upstream repository](https://github.com/naod488/Fabric_Classification/tree/ee8cd15e16b1462b30f3ec53dfc191d2f5810dfd/fabric_app) supplies py_server/Model-4a-Aug-fa.h5 and test_Wool_im_1.png. Its README specifies non-commercial use for the model and dataset. Dataset credit goes to C. Kampouris et al., The Fabrics Dataset (2016).

Model SHA-256 `058d0f4d9051bcf19dd35607e8c971962bfdc7bcd2c0f389e0ece44e0d4d81cf`

The local script loads existing weights into four convolution and pooling blocks followed by three dense layers. It skips training augmentation and dropout. Transfer learning is unverified. The six softmax scores are relative predictions, not measured fibre percentages. The model always selects a class even for unrelated images.

The supplied sample ranked wool first (42.08%). Evaluate independent labelled photos across all six classes before relying on predictions. Keep photos of the same physical fabric together when splitting data. Report per-class precision, recall and the confusion matrix. Marqo FashionCLIP is the backup if this CNN fails evaluation.

## Model selection after external screening

Use `python fashionclip.py "photo.jpg"` for the current default, quantized [Marqo FashionCLIP](https://huggingface.co/Marqo/marqo-fashionCLIP) with ONNX Runtime 1.32.0. Its output is cosine similarity, not probability. Have users confirm the category before making recommendations. This transformer changes the CNN methodology in the presentation.

Run `python fashionclip.py` and `python evaluate.py` from the project folder to regenerate the two CSVs. The CNN remains the baseline. No fine-tuning was performed.

| Dataset label | CNN correct | FashionCLIP correct |
|---|---:|---:|
| Cotton | 6/15 | 6/15 |
| Polyester | 3/15 | 3/15 |
| Silk | 1/15 | 8/15 |
| Wool | 0/15 | 3/15 |
| Total | 10/60 | 20/60 |

Sample from [FabNet-3k](https://github.com/kolon3d-prog/FabNet-3k), Isadchenko Yevhen (2026), CC BY 4.0. Original names in evaluation/sources.csv. Random seed 42, 15 JPGs per overlapping folder with the label in the filename. The 60 files have distinct hashes. Training overlap is unverified. Product photos can include blends. Both models chose among all six labels. Denim and nylon recall are unknown. FashionCLIP predicted nylon 21 times. These results informed model selection and need validation on fresh phone photos.
