# Adversarial Image Attacks on ResNet and Swin Transformer

## Overview

This project creates targeted adversarial examples against pretrained ImageNet classifiers.

The goal is to slightly modify an input image so that a model classifies it as a chosen target class, even if the image still looks similar to the original.

Models compared:

- ResNet-18
- Swin-S Transformer

The model weights are frozen. The input image itself is optimized.

---

## Motivation

Deep learning image classifiers can achieve strong accuracy on benchmark datasets, but they can still be vulnerable to adversarial perturbations.

An adversarial example is an input that has been intentionally changed to cause a model to make an incorrect prediction.

This project demonstrates that:

- high accuracy does not always imply robustness
- small pixel-level changes can change predictions
- different architectures may respond differently
- model confidence can be unintuitive

---

## Input Image

The notebook expects:

```text
data/Flamingos.jpg
```
---

## Models Compared

### ResNet-18

ResNet-18 is a convolutional neural network with residual connections.

A residual block computes:

```math
H(x) = F(x) + x
```

The skip connection helps train deeper networks.

### Swin-S Transformer

Swin Transformer is a vision transformer architecture that uses shifted-window attention over image patches.

Comparing ResNet and Swin helps test whether different architecture families respond differently to input-space attacks.

---

## Targeted Adversarial Attack

In normal classification, a model predicts:

```math
\hat{y} = \arg\max_k f(x)_k
```

In a targeted adversarial attack, I choose a target class and optimize the input image so the model predicts that class.

The objective is cross-entropy toward the target:

```math
L(x_{adv}) = -\log p(y_{target}|x_{adv})
```

The model parameters remain fixed. Only the image tensor is updated.

---

## Perturbation Constraint

The adversarial image is constrained to stay close to the original image:

```math
\|x_{adv} - x_{original}\|_\infty \leq \epsilon
```

After each optimization step, the adversarial tensor is clipped:

```math
x_{original} - \epsilon
\leq
x_{adv}
\leq
x_{original} + \epsilon
```

This prevents the attack from changing the image too much.

---

## ImageNet Normalization

The pretrained models use ImageNet normalization:

```math
x_{norm} = \frac{x - \mu}{\sigma}
```

with:

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

The notebook reverses this normalization when displaying images.

---

## Attack Procedure

1. Load a pretrained model.
2. Freeze all model parameters.
3. Load and preprocess the image.
4. Choose a target ImageNet class.
5. Make the input image trainable.
6. Optimize cross-entropy loss toward the target.
7. Clip the perturbation after each update.
8. Compare original and adversarial predictions.


## Results and Observations

The attack should push the model prediction toward the chosen target class.

The important observation is that the adversarial image may look similar to the original image, but the model prediction can change significantly.

Comparing ResNet and Swin is useful because they use different architectures:

- ResNet uses convolutional feature extraction
- Swin uses shifted-window attention

This helps explore whether adversarial behavior differs across model families.

---

## Why This Matters

Adversarial examples show that neural networks may rely on features that do not fully align with human perception.

This matters for:

- computer vision robustness
- model evaluation
- AI safety
- deployed ML systems
- trustworthy predictions

---

## Limitations

Limitations:

- only one input image is used
- only two pretrained models are compared
- the attack is white-box
- target class choice affects difficulty
- perturbations may be visible depending on epsilon
- robustness is not tested across a full dataset

---

## Future Improvements

Possible extensions:

- implement FGSM
- implement PGD
- compare targeted and untargeted attacks
- test multiple images
- measure perturbation norms
- test transferability across models
- compare more architectures
- evaluate adversarial defenses

---

## Repository Structure

```text
adversarial-image-attacks/
├── notebooks/
│   └── adversarial_image_attacks.ipynb
├── data/
│   └── Flamingos.jpg
├── outputs/
├── assets/
├── requirements.txt
├── .gitignore
└── README.md
```

---

## What This Project Taught Me

This project helped me understand that neural network accuracy and neural network robustness are not the same thing.
A model can classify normal images correctly but still be vulnerable to small, targeted changes in the input image.
The key idea is that the model weights stay fixed. Instead of training the model, I optimize the input image itself.

---

### 1. Adversarial Attacks Use Gradients with Respect to the Input

Normally, during training, we compute gradients with respect to model parameters:

$$
\nabla_{\theta} L
$$

In this project, the model is frozen, and I compute gradients with respect to the image:

$$
\nabla_x L
$$

This means the image becomes the variable being optimized. The adversarial image starts as:

$$
x_{adv}^{(0)} = x_{original}
$$

Then it is updated to reduce the loss toward a target class.

---

### 2. Targeted Attack Objective

This project used a targeted attack. The goal was not just to make the model wrong, but to make it predict a specific target class.
If the target class is \(y_{target}\), the loss is:

$$
L(x_{adv}) =
-\log p(y_{target} \mid x_{adv})
$$

The attack tries to solve:

$$
x_{adv}
=
\arg\min_x L(x, y_{target})
$$

So the optimized image is pushed toward the decision region of the target class.

---

### 3. The Perturbation Constraint Matters

Without a constraint, the optimizer could completely change the image. That would not be very meaningful. So the adversarial image is constrained to remain close to the original image:

$$
\|x_{adv} - x_{original}\|_{\infty} \leq \epsilon
$$

This means no pixel can move more than \(\epsilon\) away from the original value. After each update, the image is clipped:

$$
x_{original} - \epsilon
\leq
x_{adv}
\leq
x_{original} + \epsilon
$$

This keeps the adversarial image visually close to the original while still changing the model prediction.

---

### 4. The Model Can Be Confident for the Wrong Reason

One of the most important things I learned is that a model can become highly confident in the target class even when the image still looks similar to the original to a human. That means the model is using features that are not always aligned with human perception. The model may be reacting to small high-dimensional patterns that humans do not notice.

---

### 5. CNNs and Transformers Can Both Be Vulnerable

I attacked both ResNet-18 and Swin-Small.

ResNet is convolution-based, while Swin is transformer-based. Even though they process images differently, both can still be attacked through input gradients.

This taught me that adversarial vulnerability is not only a CNN issue. It is more broadly connected to how high-dimensional neural networks make decisions.

---

### 6. White-Box Attacks Are Strong Because the Attacker Has Gradients

This attack is a white-box attack because I have access to the model and its gradients. That makes the attack much easier than a black-box setting. In a white-box setting, the attacker can directly compute:

$$
\nabla_x L(f(x), y_{target})
$$

and use that gradient to update the image. This is why gradient-based adversarial attacks can be so effective.

---

### 7. Real-World Lesson

The main lesson is that model evaluation should include robustness, not just accuracy.

A classifier that performs well on normal test images may still fail under small, intentional perturbations. This matters for deployed systems in security, healthcare, autonomous vehicles, and any setting where reliability is important.

This project made me see adversarial examples as a practical warning: neural networks can be right for fragile reasons.