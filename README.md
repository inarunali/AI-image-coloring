## Project Description
This project focuses on the automatic colorization of black-and-white images using deep neural networks. The main objective is to design and train a model capable of predicting a plausible color scheme for black-and-white photographs of flowers. This task falls into the field of computer vision and has practical applications in areas like the restoration of old photographs and image compression.

## Mathematical Formulation
The colorization problem is defined as a multivariate regression task of the image-to-image translation type. Mathematically, the problem is formulated as follows:

* Let $X$ denote the space of grayscale input images of dimensions $H \\times W \\times 1$ (representing the Lightness channel $L$).
* Let $Y$ denote the space of output color images of dimensions $H \\times W \\times 2$ (representing the $a$ and $b$ channels in the CIELAB color space).

The task is to find a mapping function $F_\\theta$ (parameterized by the network weights $\\theta$):

$$F_\\theta : \\mathbb{R}^{H \\times W \\times 1} \\to \\mathbb{R}^{H \\times W \\times 2}$$

For a given input image $x \\in X$, the model generates an estimate $\\hat{y} = F_\\theta(x)$ that approximates the true color map $y$. Because mapping from color space to grayscale is lossy, the inverse mapping is an ill-posed, one-to-many problem (e.g., the same grayscale level can correspond to dark red or dark green). The model learns to predict the most probable conditional expected value of the color based on semantic context and structure.

## Dataset
The model is trained on the **Oxford 102 Flower Dataset**, which consists of 8,189 images of flowers across 102 categories. 
* **Preprocessing:** All photos are resized to a uniform dimension of $256 \\times 256$ pixels.
* **Split:** Training (80%), Validation (10%), Test (10%).

## Architecture and Methods
The project transforms images from RGB to the CIELAB (Lab) color space to separate luminance (brightness, $L$) from chrominance (color, $a, b$). As a result, the model is trained solely to apply color, rather than having to reconstruct shapes.

* **Network Input:** $L$ channel, normalized to $[0, 1]$. Tensor shape: $(N, 1, 256, 256)$.
* **Network Output:** $a$ and $b$ channels, normalized to $[-1, 1]$. Tensor shape: $(N, 2, 256, 256)$.

### U-Net Architecture
The model utilizes a fully convolutional neural network (FCN) based on the **U-Net** architecture. The network consists of two main paths:
1. **Encoder (Compression Path):** A sequence of convolutional blocks that reduce the spatial dimension using Max Pooling ($2 \\times 2$) operations while increasing the number of feature channels to extract semantic context.
2. **Decoder (Expansion Path):** A sequence of layers that increase the spatial dimension using binary upsampling to recover the original resolution (avoiding checkerboard artifacts).
3. **Skip Connections:** Allows information about edges and details to be transmitted directly from the $L$ channel to the output, ensuring the sharpness of generated colors. The operation in the decoder takes the form:
   $$y_{out} = \\text{Conv}(\\text{Concat}(y_l, x_l))$$

## Cost Function and Optimization
The model is optimized using **Mean Square Error (MSE)**:

$$L(\\theta) = \\frac{1}{N} \\sum_{i=1}^N ||Y_i - F_\\theta(X_i)||^2$$

**Hyperparameters:**
* **Optimizer:** Adam ($\\alpha = 0.001$, $\\beta_1 = 0.9$, $\\beta_2 = 0.999$)
* **Epochs:** 20
* **Batch Size:** 16

More information can be found in the raport.docx file

