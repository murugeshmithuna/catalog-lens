| Model | Test macro-F1 | 95% CI | Accuracy | Macro-F1, twin-free subset |
|---|---|---|---|---|
| Majority class | **0.175** | [0.174, 0.177] | 0.780 | 0.175 |
| LightGBM (tabular attributes) | **0.574** | [0.563, 0.586] | 0.739 | 0.574 |
| Fine-tuned ResNet-18 (image) | **0.564** | [0.551, 0.579] | 0.761 | 0.564 |
| CLIP image linear probe | **0.628** | [0.610, 0.650] | 0.844 | 0.628 |
| CLIP text linear probe | **0.713** | [0.689, 0.739] | 0.902 | 0.713 |
| TF-IDF + LogReg (title) | **0.747** | [0.715, 0.777] | 0.920 | 0.747 |
| Fusion MLP: CLIP image + text + tabular | **0.747** | [0.718, 0.776] | 0.926 | 0.747 |
| Fusion MLP: CLIP image + text | **0.767** | [0.731, 0.804] | 0.940 | 0.766 |
