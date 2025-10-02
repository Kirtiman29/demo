import cv2

import matplotlib.pyplot as plt



img_path = r"C:\Users\amity\Downloads\pg.webp"

img = cv2.imread(img_path)



if img is None:

  print("Error: Could not load image. Please check the file path.")

else:

  

  img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)



 

  downsampled = cv2.pyrDown(img_rgb)

  upsampled = cv2.pyrUp(img_rgb)



  

  plt.figure(figsize=(12, 4))



  plt.subplot(1, 3, 1)

  plt.title("Original")

  plt.imshow(img_rgb)

  plt.axis("off")



  plt.subplot(1, 3, 2)

  plt.title("Downsampled")

  plt.imshow(downsampled)

  plt.axis("off")



  plt.subplot(1, 3, 3)

  plt.title("Upsampled")

  plt.imshow(upsampled)

  plt.axis("off")



  plt.tight_layout()

  plt.show()



