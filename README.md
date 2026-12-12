# Deep learning benchmark on MNIST (Colab TPU, Keras + JAX)

https://github.com/johnphs-9/ml-vision-neural-deep-tryouts/blob/main/deep_learning_benchmark_tpu.ipynb

## Benchmark overview

MNIST (https://keras.io/api/datasets/mnist/) is a handwritten digit classification dataset with 70,000 grayscale images and ten classes (0–9).
Each source image is 28 × 28 pixels. Notebooks load the Keras MNIST dataset and scale pixel values to [0, 1], adding a channel dimension for
28 × 28 × 1 model inputs.

| Official split | Images | Use in this benchmark |
|---|---:|---|
| Training | 60,000 | Fit each model |
| Test | 10,000 | Measure validation accuracy after each epoch |

![A row of handwritten MNIST digits](./assets/mnist-1-line.png)

![Handwritten digit 6 with an illustrative prediction of 6](./assets/predict-1.webp)

*MNIST dataset by
Yann LeCun and Corinna Cortes ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)).
See also the [larger digit grid](https://miro.medium.com/v2/resize:fit:720/format:webp/1*VOP5sC-T2EWm8RmBNGpCUg.png)
and an [illustrative prediction for digit 6](https://miro.medium.com/v2/resize:fit:398/format:webp/1*97QiGOFAXBZlo6JO6jRDVw.png).*

## Platform Results

- Batch size: 1024; Steps: 8

| Platform | Backend and precision | Logged time | Logged time / epoch | Mean later epoch | Mean final val_accuracy |
|---|---|---|---|---|---|
| Apple M4 Pro | TensorFlow Metal, float32 | 309.027 s | 1.585 s | — | 97.57% |
| NVIDIA T4 | TensorFlow CUDA, mixed_float16 | 222.101 s | 1.139 s | — | 98.03% |
| NVIDIA A100 | TensorFlow CUDA, mixed_float16 | 154.339 s | 0.791 s | — | 98.04% |
| **Google TPU V5E-1** | Keras/JAX with XLA, mixed_bfloat16 | **153.238 s** | 0.786 s | **0.082 s** | 98.04% |

## Techniques and models

| Question | Workload | Configurations | Fits × epochs |
|---|---|---|---:|
| Q1 | Optimizer | SGD, Adam, RMSprop on the base CNN | 3 × 10 |
| Q2 | Network depth | Shallow CNN (one convolution) vs deep CNN (three) | 2 × 15 |
| Q3 | Batch size | 512, 1024, 2048 on the base CNN | 3 × 15 |
| Q4 | Activation in a deeper CNN | LeakyReLU (slope 0.1) vs ELU | 2 × 15 |
| Q5 | Dropout placement | Early (before first pooling) vs late (after Dense, before Flatten), both at 0.5 | 2 × 15 |
| Q6 | Activation in convolutional and hidden dense layers | Sigmoid, tanh, ReLU | 3 × 15 |
| Q7 | Convolution filter size | 3 × 3 vs 5 × 5 | 2 × 15 |

- **Convolutional Neural Networks (CNNs)** for 10-class MNIST classification (28x28 grayscale); base CNN: Conv2D(32, relu) -> MaxPooling -> Conv2D(64, relu) -> MaxPooling -> Flatten -> Dense(128, relu) -> softmax
- **Optimizers:** SGD vs Adam vs RMSprop (Question 1); Adam is the default for Questions 2-7
- **Network depth:** shallow (one conv layer) vs deep (three conv layers + three dense hidden layers) (Question 2)
- **Batch size sweep:** 512 vs 1024 vs 2048 in the current Question 3 sweep
- **Activation functions:** LeakyReLU(negative_slope=0.1) vs ELU (Question 4); sigmoid vs tanh vs relu (Question 6)
- **Dropout(0.5) placement:** early (after the first conv block) vs late (after the first dense layer) (Question 5)
- **Convolutional filter sizes:** 3x3 vs 5x5 with same padding (Question 7)
- **MaxPooling2D(2x2)** between conv layers

# Deep learning image benchmark (Colab TPU, Keras + JAX)

https://github.com/johnphs-9/ml-vision-neural-deep-tryouts/blob/main/tf_keras_learning_tpu.ipynb

## Benchmark overview

| Dataset | Classification task | Data and split used in these notebooks |
|---|---|---|
| [TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) | Identify daisy, dandelion, roses, sunflowers, or tulips | 3,670 RGB JPEGs of varying native sizes. Each image is resized to 180 × 180 × 3 for the CNN. The recorded per-class 80/20 split contains 2,935 training and 735 validation images. |

![Five TensorFlow Flowers samples labeled daisy, dandelion, roses, sunflowers, and tulips](./assets/flowers.png)

*Training photos cropped and resized for display. Photo credits in class
order ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/))*
[Mike Krüger](https://www.flickr.com/photos/memoryleakx/13977181862/), [OliBac](https://www.flickr.com/photos/olibac/1426682852/), [Larry Johnson](https://www.flickr.com/photos/drljohnson/4608559939/), [Rob Bertholf](https://www.flickr.com/photos/robbertholf/20777375650/), [Martin Fisch](https://www.flickr.com/photos/marfis75/7002703410/).

## Platform Results

- CNN

| Platform | Backend and precision | Batch | Five-fit time | Fit time / epoch | Best peak val_accuracy |
|---|---|---:|---:|---:|---:|
| Apple M4 Pro | TensorFlow Metal, float32 | 128 | 108.101 s | 2.162 s | 59.46% |
| NVIDIA T4 | TensorFlow CUDA, mixed_float16 | 128 | 115.465 s | 2.309 s | 63.95% |
| NVIDIA A100 | TensorFlow CUDA, mixed_float16 | 128 | 75.291 s | 1.506 s | 64.22% |
| NVIDIA A100 | TensorFlow CUDA, mixed_float16 | 256 | 93.088 s | 1.862 s | 63.67% |
| **Google TPU V5E-1** | **Keras/JAX with XLA, mixed_bfloat16** | **128** | **38.719 s** | **0.774 s** | **67.48%** |

## Techniques and models

| Question | Workload | Configurations | Fits × epochs |
|---|---|---|---:|
| Q1 | Accelerator CNN · pooling | Max pooling vs average pooling | 2 × 10 |
| Q2 | Accelerator CNN · regularization | L1 (0.01), L2 (0.01), or no kernel penalty, each with dropout (0.5) | 3 × 10 |

- **Convolutional Neural Networks (CNNs)** for 5-class flower_photos classification (roses, daisy, dandelion, sunflowers, tulips): Rescaling -> Conv2D(32, relu) -> pooling -> Conv2D(64, relu) -> pooling -> Flatten -> Dense(128, relu) -> softmax; 180x180 RGB input, 80/20 train/val split, Adam + sparse categorical crossentropy (Questions 1-2)
- **Pooling comparison:** MaxPooling2D vs AveragePooling2D (Question 1)
- **Regularization:** L1 (0.01), L2 (0.01) and none via `kernel_regularizer`, with **Dropout(0.5)** on the dense layers (Question 2)

*All sources modified from NTU MH6805 | Week 23 & 24.*

# The Platforms
|---|---|
| **Apple M4 Pro** | ![Apple M4 Pro](./assets/Apple-mbp-m4pro.png) |
| **NVIDIA Tesla T4** | ![NVIDIA Tesla T4](./assets/Nvidia-T4.jpg) |
| **NVIDIA A100-SXM4-40GB** | ![NVIDIA A100-SXM4-40GB](./assets/NVIDIA-A100-SXM4-40GB.png) |
| **Google TPU V5E-1** | ![Google TPU V5E-1](./assets/Google-TPU-v5e-1.jpeg) |
