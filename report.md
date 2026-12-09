# Assignment 13: Fine-tuning ResNet18 on ants vs bees

Mohamed Ashraf · AMIT Course 4, Topic 13

## Setup

- Device: CPU, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, seed 42
- Data: 244 training images (123 ants, 121 bees) and 153 validation images (70 ants, 83 bees)
- Model: ResNet18 with `ResNet18_Weights.DEFAULT`. All layers frozen, `fc` replaced by `Linear(512, 2)`, then `layer4` unfrozen. 8,394,754 of 11,177,538 parameters are trainable (8,393,728 in layer4, 1,026 in the head); the stem and layers 1 to 3 stay frozen.
- Training: Adam with layer4 at lr 1e-4 and the head at lr 1e-3, batch size 16, 10 epochs

## Main run

| Epoch | Train loss | Validation loss | Validation accuracy |
|---|---|---|---|
| 10 (final) | 0.1015 | 0.3384 | 90.85% (139/153) |

## Curve diagnosis

**Overfitting.** Train loss falls from 0.4270 to 0.1015, while validation loss is lowest after epoch 1 (0.2057) and ends at 0.3384, so the gap opens instead of closing. Validation accuracy stays between 90.85% and 93.46%, and one image is worth 0.65 points, so this is mild overfitting rather than a collapse.

## Experiment

Option (a): the layer4 learning rate goes from 1e-4 to 1e-3. Data, transforms, seed, head lr and the 10 epochs stay the same.

**Expectation (written before the run):** validation loss will end higher and jump more, because 1e-3 steps can overwrite pretrained layer4 features that 244 images cannot rebuild.

| Run | Final validation loss | Final validation accuracy |
|---|---|---|
| Main, layer4 lr 1e-4 | 0.3384 | 90.85% (139/153) |
| Experiment, layer4 lr 1e-3 | 0.5012 | 92.81% (142/153) |

**Conclusion:** the higher rate gave a higher and less stable validation loss (1.5648 after epoch 1, then between 0.3030 and 0.6381), as expected. Its accuracy is 3 images higher, which is within noise for 153 images, so I keep 1e-4.

## Error analysis

Main-run model on the validation set (rows = true, columns = predicted):

```
                ants    bees
true ants         65       5
true bees          9      74
```

Per-class accuracy: ants 92.86% (65/70), bees 89.16% (74/83). `errors.png` shows all 14 misclassified validation images with true and predicted labels and file names.

The model misses bees more often than ants: 9 of 83 bees are called ants, against 5 of 70 ants called bees, so a counter built on it would undercount bees. The gap is only 4 images, so it is a tendency, not a firm result. Four of the 14 errors have a predicted probability of 1.00: the model is often confidently wrong, not just unsure.

- `892676922_4ab37dce07.jpg` (true ants, predicted bees): small dark ants inside a large orange flower that fills the frame. 3 of the 5 ant errors are ants on flowers, so the model seems to use flowers as a bee cue. Next step: add training photos of ants on flowers.
- `59798110_2b6a3c8031.jpg` (true bees, predicted ants): a reddish-brown bee on a dry leaf on the ground. Its colour and setting look like a typical ant photo. Next step: stronger augmentation with ColorJitter and more photos of bees away from flowers.
- `1519368889_4270261ee3.jpg` (true bees, predicted ants): mostly honeycomb under a wooden board, with only a few tiny bees on it. Next step: check whether this label fits a trap camera, and relabel or drop photos with no visible insect.

## Next steps

Good enough for a supervised pilot, not for unattended counting: it misses about 1 bee in 9, and orchard trap images will look different again.

1. Collect trap-camera photos, especially ants on blossoms and bees on the ground.
2. Add ColorJitter and early stopping on validation loss (lowest after epoch 1), with a separate test set.

## Why transfer learning

Training ResNet18's 11 million weights from scratch on 244 photos would mostly memorise them: far too few images to learn edges, textures and insect shapes. The ImageNet weights already encode those features (ImageNet even has ant and bee classes), so only layer4 and a 1,026-parameter head adapt, with a small learning rate. The result shows it: 91.50% validation accuracy after one epoch.

## AI-use note

I used an AI assistant (Claude) to write a first version of the script from the R1 to R11 requirements and to draft this report. Only the brief and code were shared; the dataset is public and no private data was pasted. I verified it with two checks: (1) the R4 asserts on batch shape, dtypes and output shape pass, and the trainable count matches a hand sum (8,393,728 + 1,026 = 8,394,754); (2) every number in this report was compared with the script's printed output, and per-class accuracy was recomputed from the confusion matrix (65/70 and 74/83).
