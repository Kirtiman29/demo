
import cv2

import numpy as np

import matplotlib.pyplot as plt



# Path to image

img_path = r"C:\Users\amity\Downloads\pg.webp"



# Read image

img_color = cv2.imread(img_path)

if img_color is None:

  raise FileNotFoundError(f"Could not load image at: {img_path}")



# Convert BGR -> RGB for display with matplotlib

img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)



# Convert to grayscale

img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)



# 1) Negative

negative = 255 - img_gray



# 2) Log transformation

img_float = img_gray.astype(np.float32)

c = 255.0 / np.log(1.0 + np.max(img_float))

log_trans = c * np.log(1.0 + img_float)

log_trans = np.clip(log_trans, 0, 255).astype(np.uint8)

# 3) Gamma correction

gamma = 0.5 # <1 brightens, >1 darkens

gamma_trans = 255.0 * ((img_float / 255.0) ** gamma)

gamma_trans = np.clip(gamma_trans, 0, 255).astype(np.uint8)



# 4) Piecewise linear mapping via LUT (fast)

def piecewise_linear_value(x: int) -> float:

  # piecewise mapping: adjust these numbers as needed

  if x < 100:

    return 0.5 * x

  elif x < 200:

    return 1.5 * (x - 100) + 50

  else:

    return 255.0



# Build lookup table and apply

lut = np.array([piecewise_linear_value(i) for i in range(256)], dtype=np.float32)

lut = np.clip(lut, 0, 255).astype(np.uint8)

piecewise_img = cv2.LUT(img_gray, lut)



# Plotting

plt.figure(figsize=(12, 8))



plt.subplot(2, 3, 1)

plt.title("Original Color")

plt.imshow(img_color)

plt.axis("off")



plt.subplot(2, 3, 2)

plt.title("Original Gray")

plt.imshow(img_gray, cmap="gray")

plt.axis("off")



plt.subplot(2, 3, 3)

plt.title("Negative")

plt.imshow(negative, cmap="gray")

plt.axis("off")



plt.subplot(2, 3, 4)

plt.title("Log Transform")

plt.imshow(log_trans, cmap="gray")

plt.axis("off")



plt.subplot(2, 3, 5)

plt.title(f"Gamma (γ={gamma})")

plt.imshow(gamma_trans, cmap="gray")

plt.axis("off")



plt.subplot(2, 3, 6)

plt.title("Piecewise Linear")

plt.imshow(piecewise_img, cmap="gray")

plt.axis("off")



plt.tight_layout()

plt.show()

