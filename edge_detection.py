import numpy as np

from skimage.io import imread
from skimage import filters, feature
from skimage.color import rgb2gray
import matplotlib.pyplot as plt


def plot_image(ax, image, title=""):
    ax.imshow(image, cmap='gray', vmin=0, vmax=1)
    ax.set_title(title, fontsize=14)
    ax.axis('off')


# Path to image
img_path = r"C:\Users\amity\Downloads\pg.webp"

# Read image (skimage.imread returns floats [0,1] for some backends or uint8 for others)
try:
    im = imread(img_path)
except FileNotFoundError:
    raise FileNotFoundError(f"Could not load image at: {img_path}")

# Convert to grayscale (result will be float in [0,1])
im_gray = rgb2gray(im).astype(np.float32)
im_gray = np.clip(im_gray, 0.0, 1.0)

# Compute edge/filter responses
roberts_edges = filters.roberts(im_gray)
scharr_edges = filters.scharr(im_gray)
sobel_edges = filters.sobel(im_gray)
prewitt_edges = filters.prewitt(im_gray)
laplace_edges = filters.laplace(im_gray)

# Laplace can have negative values, take absolute and normalize
laplace_edges = np.abs(laplace_edges)
# Use function version of ptp (removed from ndarray in NumPy 2.0)
laplace_edges = (laplace_edges - laplace_edges.min()) / (np.ptp(laplace_edges) + 1e-12)

canny_edges = feature.canny(im_gray, sigma=2.0)  # boolean array

# Normalize other filters to [0,1] for consistent display
def normalize(img):
    img = np.asarray(img, dtype=np.float32)
    img = img - img.min()
    denom = np.ptp(img)  # use np.ptp instead of array method
    # guard against zero range (use isclose for safety with floats)
    if np.isclose(denom, 0.0):
        return np.clip(img, 0.0, 1.0)
    return img / denom

roberts_edges = normalize(roberts_edges)
scharr_edges = normalize(scharr_edges)
sobel_edges = normalize(sobel_edges)
prewitt_edges = normalize(prewitt_edges)

# Plot
fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.ravel()

plot_image(axes[0], im_gray, "Original (grayscale)")
plot_image(axes[1], roberts_edges, "Roberts")
plot_image(axes[2], scharr_edges, "Scharr")
plot_image(axes[3], sobel_edges, "Sobel")
plot_image(axes[4], prewitt_edges, "Prewitt")
plot_image(axes[5], laplace_edges, "Laplace")
# Canny is boolean; convert to float for consistent plotting
plot_image(axes[6], canny_edges.astype(float), "Canny (σ=2.0)")

# Leave the remaining two subplots blank
axes[7].axis('off')
axes[8].axis('off')

plt.subplots_adjust(wspace=0.05, hspace=0.15)
plt.show()
