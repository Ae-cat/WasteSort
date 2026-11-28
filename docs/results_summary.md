# WasteSort: Model Results Summary

One-page summary for the board. All numbers come from committed result files in this repo. Figures: `docs/figures/fig1_model_versions.png` and `docs/figures/fig2_camera_check.png` (PDF versions alongside for printing).

## The final model

ResNet-18 pretrained on ImageNet; we retrained its last block (layer4) and final layer for our 9 classes on the RealWaste dataset (3,323 training photos, 5 epochs, checkpoint chosen by validation accuracy).

- File: `reports/week5_realwaste_layer4_seed42/layer4/best.pt`
- SHA-256: `01538fa040b74d7b70620edccf8bc345a7e54db442aab5972b948d5e6ef208a8`

## Results on 719 held-out RealWaste test photos

| Metric | Result |
| --- | ---: |
| Item (9-class) accuracy | **87.2%** |
| Right-bin accuracy (Recyclable / Compost / Landfill) | **96.5%** |
| Recyclable items to the right bin | 452 / 466 (97.0%) |
| Compost items to the right bin | 124 / 129 (96.1%) |
| Landfill items to the right bin | 118 / 124 (95.2%) |
| Recyclables wrongly sent to Landfill | 13 / 466 |

Most item mistakes still land in the right bin: the model mixes up Misc Trash with Textile Trash (both Landfill) and Food Organics with Vegetation (both Compost).

**Weakest classes:** Miscellaneous Trash 78.7% (a catch-all of dirty, mixed items), Plastic 80.6% (confused with Glass, Paper, Metal and Cardboard), Food Organics 85.7%, Metal 86.6%. **Strongest:** Glass 96.8%, Cardboard 95.7%, Vegetation 92.4%.

## Camera check (10 laptop-webcam photos, white surface)

| Model | Right item | Right bin |
| --- | ---: | ---: |
| **Final model (RealWaste only)** | **6 / 10** | **10 / 10** |
| Bigger-dataset model | 4 / 10 | 7 / 10 (3 recyclables sent to Landfill) |

Ten photos, almost all recyclable items, cannot measure accuracy; they showed no wrong-bin result for the final model. The four item mistakes were Glass→Plastic, Paper→Plastic, Paper→Cardboard and Metal→Glass, all still in the Recyclable bin.

## "Needs review" safeguard

When the model's top confidence is under **60%**, the screen asks a person to check instead of sorting (`--review-rule any`). On the camera photos it flagged 2 of the 4 wrong results and none of the 6 correct ones. A Compost-only version of the rule caught no errors on the camera photos or the test set, so it was not used.

## What we tried

- **80.4% → 87.2%:** the original model only retrained its final layer (80.4% / 93.6% bin). Also retraining layer4 gave the jump.
- **More data did not help on our test set.** Adding TrashNet and a 12-class Kaggle set (11,426 training photos) scored 86.0%; adding 1,991 real-litter crops from TACO scored 84.6%. The added photos look different from RealWaste (clean items, plain or web backgrounds), and the test set is all RealWaste. On the camera check, the bigger-dataset model also did worse.
- **Class weighting** (to offset uneven class sizes) lowered accuracy (79.3% vs 80.4%).

## Limits

- Each result is a single training run; two identical runs differed by 0.8 points, so small gaps are not meaningful.
- RealWaste photos are taken from above on gray concrete; the demo camera sees items on a white tray. The camera check is only 10 photos, mostly recyclables.
- The test set was used to compare many versions over the semester, so its numbers are slightly optimistic.
- Similar materials (glass and clear plastic, paper and cardboard) are confused, but usually land in the right bin.
- Labels follow material, not local recycling rules (for example, food-soiled cardboard counts as recyclable).

## Credits

- **RealWaste** (training and test data): Single, Iranmanesh & Raad (2023), UCI Machine Learning Repository, https://doi.org/10.24432/C5SS4G, CC BY 4.0. Paper: *Information* 14(12):633, 2023.
- **ResNet-18:** He et al. (2016), "Deep Residual Learning for Image Recognition"; ImageNet weights from PyTorch torchvision.
- **Tested, not in the final model:** TrashNet (Thung & Yang, Stanford, 2016; no license stated in its repository); Garbage Classification, 12 classes (mostafaabla, Kaggle; ODbL); TACO (Proença & Simões, 2020; CC BY 4.0).

**Short credits line for the board:** Data: RealWaste (Single, Iranmanesh & Raad, 2023, UCI, CC BY 4.0). Model: ResNet-18 (He et al., 2016). Also tested: TrashNet (Thung & Yang, 2016), Garbage Classification (Kaggle, ODbL), TACO (Proença & Simões, 2020, CC BY 4.0).
