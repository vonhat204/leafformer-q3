# LeafFormer Q3 | Follow-up Study

## Completed internal experiments

**Status** — The team completed the internal comparisons described below and prepared a follow-up manuscript. The current manuscript authors are **Võ Duy Nhất, Phùng Bảo, and Đỗ Minh Tiến**.

- Reviewed **8,370 images across 12 classes** and established a consistent evaluation protocol. The team selected **18 checkpoints** using the validation set and froze them before evaluation on the internal test set.
- Compared adaptive fusion, averaging, feature concatenation, baseline models, and knowledge-distillation configurations across multiple seeds.
- Compared accuracy and parameter count and calculated confidence intervals for paired comparisons. The internal results were inconclusive about consistent gains from adaptive fusion or from the distillation recipe tested.
- Measured the overlap between **LIME** explanation regions and reference regions using a historical checkpoint. This analysis is reported separately from the evaluation of the 18 new checkpoints.

## Data sources and attribution

**Trần Văn Trung and Võ Duy Nhất** created and maintain the **Leaf Disease Detection Dataset**. The public dataset contains images of healthy and diseased guava, mango, and pomelo leaves. LeafFormer reports dataset statistics and splits for each stage of the project.

[Dataset on Kaggle](https://www.kaggle.com/datasets/trungbebong2704/leaf-disease-detection-ds) · [Team README and sample images](https://github.com/tranvantrung27/leaf-disease-detection-DS)

## Related work

- [LeafFormer at ICEBA 2026](https://github.com/vonhat204/leafformer)
- [LeafFormer Q2 research roadmap](https://github.com/vonhat204/leafformer-q2)
