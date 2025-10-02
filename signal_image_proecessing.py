import cv2

import numpy as np

import matplotlib.pyplot as plt





img_path = r"C:\Users\amity\Downloads\pg.webp"

img_color = cv2.imread(img_path)



if img_color is None:

  print("Error: Could not load image. Check the file path.")

else:

  # Convert BGR to RGB

  img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)



  # Convert to grayscale

  img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)



  # Define sharpening kernel

  kernel = np.array([[0, -1, 0],

            [-1, 5, -1],

            [0, -1, 0]])



  # Apply convolution (sharpening)

  convolved_gray = cv2.filter2D(img_gray, -1, kernel)

  convolved_color = cv2.filter2D(img_color, -1, kernel)



  # Plot results

  plt.figure(figsize=(10, 6))



  plt.subplot(2, 2, 1)

  plt.title("Original Gray")

  plt.imshow(img_gray, cmap="gray")

  plt.axis("off")



  plt.subplot(2, 2, 2)

  plt.title("Convolved Gray")

  plt.imshow(convolved_gray, cmap="gray")

  plt.axis("off")



  plt.subplot(2, 2, 3)

  plt.title("Original Color")

  plt.imshow(img_color)

  plt.axis("off")



  plt.subplot(2, 2, 4)

  plt.title("Convolved Color")

  plt.imshow(convolved_color)

  plt.axis("off")



  plt.tight_layout()

  plt.show()



