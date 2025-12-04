import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, util, filters, morphology, restoration

def load_images():
    img = cv2.imread('/kaggle/input/imageprocessing/img_1.png')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img2 = cv2.imread('/kaggle/input/imageprocessing/img_2.png')
    img2 = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB), img_rgb.shape[1::-1])
    return img_rgb, img2

def basic_image_operations(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Display Original
    plt.imshow(img_rgb); plt.title("Original Image"); plt.axis('off'); plt.show()

    # Resize
    resized = cv2.resize(img_rgb, (200, 200))
    plt.imshow(resized); plt.title("Resized Image (200x200)"); plt.axis('off'); plt.show()

    # Grayscale
    plt.imshow(gray, cmap='gray'); plt.title("Grayscale Image"); plt.axis('off'); plt.show()

    # Black & White
    _, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    plt.imshow(bw, cmap='gray'); plt.title("Black & White Image"); plt.axis('off'); plt.show()

    # Image profile (row 100)
    if gray.shape[0] > 100:
        plt.plot(gray[100]); plt.title("Image Profile (Row 100)"); plt.show()

    # Separate & merge channels
    r, g, b = cv2.split(img_rgb)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(r, cmap='Reds');     ax[0].set_title("Red Channel")
    ax[1].imshow(g, cmap='Greens');   ax[1].set_title("Green Channel")
    ax[2].imshow(b, cmap='Blues');    ax[2].set_title("Blue Channel")
    plt.show()

    merged = cv2.merge([r, g, b])
    plt.imshow(merged); plt.title("Merged RGB Image"); plt.axis('off'); plt.show()

    return gray

def point_processing(img_rgb, gray):
    # Negative
    negative = 255 - gray
    plt.imshow(negative, cmap='gray'); plt.title("Negative Image"); plt.axis('off'); plt.show()

    # Flip horizontal
    flipped = cv2.flip(img_rgb, 1)
    plt.imshow(flipped); plt.title("Flipped Image (Horizontal)"); plt.axis('off'); plt.show()

    # Thresholding
    _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    plt.imshow(th, cmap='gray'); plt.title("Thresholded Image"); plt.axis('off'); plt.show()

    # Contrast stretching
    min_val, max_val = np.min(gray), np.max(gray)
    if max_val > min_val:
        stretched = ((gray - min_val) / (max_val - min_val)) * 255
        plt.imshow(stretched, cmap='gray'); plt.title("Contrast Stretched Image"); plt.axis('off'); plt.show()
    else:
        stretched = gray.copy()

    return stretched

def logical_operations(img_rgb, img2):
    img1_bw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img2_bw = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

    _, img1_bw = cv2.threshold(img1_bw, 127, 255, cv2.THRESH_BINARY)
    _, img2_bw = cv2.threshold(img2_bw, 127, 255, cv2.THRESH_BINARY)

    and_img  = cv2.bitwise_and(img1_bw, img2_bw)
    or_img   = cv2.bitwise_or(img1_bw, img2_bw)
    xor_img  = cv2.bitwise_xor(img1_bw, img2_bw)
    not_img  = cv2.bitwise_not(img1_bw)
    intersect = cv2.bitwise_and(img1_bw, img2_bw)

    fig, ax = plt.subplots(1,5, figsize=(15,4))
    ax[0].imshow(and_img, cmap='gray'); ax[0].set_title("AND")
    ax[1].imshow(or_img, cmap='gray');  ax[1].set_title("OR")
    ax[2].imshow(xor_img, cmap='gray'); ax[2].set_title("XOR")
    ax[3].imshow(not_img, cmap='gray'); ax[3].set_title("NOT")
    ax[4].imshow(intersect, cmap='gray'); ax[4].set_title("Intersection")
    for a in ax: a.axis('off')
    plt.show()

def histogram_equalization(gray):
    # Inbuilt equalization
    eq = cv2.equalizeHist(gray)
    plt.imshow(eq, cmap='gray'); plt.title("Histogram Equalized (Inbuilt)"); plt.axis('off'); plt.show()

    # Manual equalization
    hist, bins = np.histogram(gray.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_norm = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
    img_manual = cdf_norm[gray].astype('uint8')
    plt.imshow(img_manual, cmap='gray'); plt.title("Histogram Equalized (Manual)"); plt.axis('off'); plt.show()

def geometric_transformations(img_rgb, gray):
    rows, cols = gray.shape

    # Translation
    M = np.float32([[1, 0, 50], [0, 1, 30]])
    translated = cv2.warpAffine(img_rgb, M, (cols, rows))
    plt.imshow(translated); plt.title("Translated Image"); plt.axis('off'); plt.show()

    # Scaling
    scaled = cv2.resize(img_rgb, None, fx=1.5, fy=1.5)
    plt.imshow(scaled); plt.title("Scaled Image (1.5x)"); plt.axis('off'); plt.show()

    # Rotation
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 45, 1)
    rotated = cv2.warpAffine(img_rgb, M, (cols, rows))
    plt.imshow(rotated); plt.title("Rotated Image (45°)"); plt.axis('off'); plt.show()

    # Shrinking
    shrunk = cv2.resize(img_rgb, None, fx=0.5, fy=0.5)
    plt.imshow(shrunk); plt.title("Shrunk Image (0.5x)"); plt.axis('off'); plt.show()

    # Zooming
    zoom = cv2.resize(img_rgb, None, fx=2, fy=2)
    plt.imshow(zoom); plt.title("Zoomed Image (2x)"); plt.axis('off'); plt.show()

def noise_and_restoration(img_rgb):
    # Salt & Pepper noise
    sp_noise = util.random_noise(img_rgb, mode='s&p')
    plt.imshow(sp_noise); plt.title("Salt & Pepper Noise Added"); plt.axis('off'); plt.show()

    # Median filter (remove SP)
    median_filtered = cv2.medianBlur((sp_noise * 255).astype('uint8'), 3)
    plt.imshow(median_filtered); plt.title("Median Filtered (SP Removed)"); plt.axis('off'); plt.show()

    # Gaussian noise
    gaussian_noise = util.random_noise(img_rgb, mode='gaussian', var=0.01)
    plt.imshow(gaussian_noise); plt.title("Gaussian Noise Added"); plt.axis('off'); plt.show()

    # Wiener / Wavelet denoise (applied to grayscale)
    gray_noisy = cv2.cvtColor((gaussian_noise * 255).astype('uint8'), cv2.COLOR_RGB2GRAY)
    wiener_filtered = restoration.denoise_wavelet(gray_noisy, channel_axis=None)
    plt.imshow(wiener_filtered, cmap='gray'); plt.title("Wiener Filter Applied"); plt.axis('off'); plt.show()

def spatial_and_frequency_filtering(gray):
    # Frequency domain - FFT and low-pass mask
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    rows, cols = gray.shape
    crow, ccol = rows//2, cols//2
    mask = np.zeros((rows, cols), np.uint8)
    mask[crow-30:crow+30, ccol-30:ccol+30] = 1

    fshift_low = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_low)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    plt.imshow(img_back, cmap='gray'); plt.title("Low Pass Filtered Image (FFT)"); plt.axis('off'); plt.show()

def edge_detection_and_morphology(gray):
    edges_sobel = filters.sobel(gray)
    edges_prewitt = filters.prewitt(gray)
    edges_canny = cv2.Canny(gray, 100, 200)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(edges_sobel, cmap='gray');   ax[0].set_title("Sobel Edge")
    ax[1].imshow(edges_prewitt, cmap='gray'); ax[1].set_title("Prewitt Edge")
    ax[2].imshow(edges_canny, cmap='gray');   ax[2].set_title("Canny Edge")
    for a in ax: a.axis('off')
    plt.show()

    # Morphological operations
    kernel = np.ones((5,5), np.uint8)
    img_bin = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]
    erosion = cv2.erode(img_bin, kernel, iterations=1)
    dilation = cv2.dilate(img_bin, kernel, iterations=1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(erosion, cmap='gray');  ax[0].set_title("Erosion")
    ax[1].imshow(dilation, cmap='gray'); ax[1].set_title("Dilation")
    for a in ax: a.axis('off')
    plt.show()

def main():
    img_rgb, img2 = load_images()
    gray = basic_image_operations(img_rgb)
    point_processing(img_rgb, gray)
    logical_operations(img_rgb, img2)
    histogram_equalization(gray)
    geometric_transformations(img_rgb, gray)
    noise_and_restoration(img_rgb)
    spatial_and_frequency_filtering(gray)
    edge_detection_and_morphology(gray)

if __name__ == "__main__":
    main()
