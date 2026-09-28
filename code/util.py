"""Lets the user click two corresponding points on each of two images,
then aligns the images so those two points overlap (matching center,
scale, and rotation), and crops both to a common size.
"""
import math

import numpy as np
import matplotlib.pyplot as plt
import skimage.transform as sktr
# from scipy.signal import convolve2d
import scipy


def get_points(im1: np.ndarray, im2: np.ndarray) -> tuple:
    print('Please select 2 points in each image for alignment.')
    plt.imshow(im1)
    p1, p2 = plt.ginput(2)
    plt.close()
    plt.imshow(im2)
    p3, p4 = plt.ginput(2)
    plt.close()
    return (p1, p2, p3, p4)


def recenter(im: np.ndarray, r: float, c: float) -> np.ndarray:
    R, C = im.shape[:2]
    rpad = int(np.abs(2*r+1 - R))
    cpad = int(np.abs(2*c+1 - C))
    pad_width = [(0 if r > (R-1)/2 else rpad, 0 if r < (R-1)/2 else rpad),
                 (0 if c > (C-1)/2 else cpad, 0 if c < (C-1)/2 else cpad)]
    if im.ndim == 3:
        pad_width.append((0, 0))
    return np.pad(im, pad_width, 'constant')


def find_centers(p1: tuple, p2: tuple) -> tuple:
    cx = np.round(np.mean([p1[0], p2[0]]))
    cy = np.round(np.mean([p1[1], p2[1]]))
    return cx, cy


def align_image_centers(im1: np.ndarray, im2: np.ndarray, pts: tuple) -> tuple:
    p1, p2, p3, p4 = pts

    cx1, cy1 = find_centers(p1, p2)
    cx2, cy2 = find_centers(p3, p4)

    im1 = recenter(im1, cy1, cx1)
    im2 = recenter(im2, cy2, cx2)
    return im1, im2


def rescale_images(im1: np.ndarray, im2: np.ndarray, pts: tuple) -> tuple:
    p1, p2, p3, p4 = pts
    len1 = np.sqrt((p2[1] - p1[1])**2 + (p2[0] - p1[0])**2)
    len2 = np.sqrt((p4[1] - p3[1])**2 + (p4[0] - p3[0])**2)
    dscale = len2/len1
    channel_axis = -1 if im1.ndim == 3 else None
    if dscale < 1:
        im1 = sktr.rescale(im1, dscale, channel_axis=channel_axis)
    else:
        im2 = sktr.rescale(im2, 1./dscale, channel_axis=channel_axis)
    return im1, im2


def rotate_im1(im1: np.ndarray, pts: tuple) -> tuple:
    p1, p2, p3, p4 = pts
    theta1 = math.atan2(-(p2[1] - p1[1]), (p2[0] - p1[0]))
    theta2 = math.atan2(-(p4[1] - p3[1]), (p4[0] - p3[0]))
    dtheta = theta2 - theta1
    im1 = sktr.rotate(im1, dtheta*180/np.pi)
    return im1, dtheta


def match_img_size(im1: np.ndarray, im2: np.ndarray) -> tuple:
    # Make images the same size
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    if h1 < h2:
        im2 = im2[int(np.floor((h2-h1)/2.)) : -int(np.ceil((h2-h1)/2.)), :]
    elif h1 > h2:
        im1 = im1[int(np.floor((h1-h2)/2.)) : -int(np.ceil((h1-h2)/2.)), :]
    if w1 < w2:
        im2 = im2[:, int(np.floor((w2-w1)/2.)) : -int(np.ceil((w2-w1)/2.))]
    elif w1 > w2:
        im1 = im1[:, int(np.floor((w1-w2)/2.)) : -int(np.ceil((w1-w2)/2.))]
    assert im1.shape == im2.shape
    return im1, im2


def align_images(im1: np.ndarray, im2: np.ndarray) -> tuple:
    pts = get_points(im1, im2)
    im1, im2 = align_image_centers(im1, im2, pts)
    im1, im2 = rescale_images(im1, im2, pts)
    im1, angle = rotate_im1(im1, pts)
    im1, im2 = match_img_size(im1, im2)
    return im1, im2

def convolve2d_scipy(image, kernel, mode='same'):
    return scipy.signal.convolve2d(image, kernel, mode=mode, boundary='fill', fillvalue=0)

def convolve2d_custom(image, kernel):
    """
    Perform 2D convolution between an image and a kernel.
    
    Parameters:
    - image: 2D numpy array representing the grayscale image.
    - kernel: 2D numpy array representing the convolution kernel.
    
    Returns:
    - convolved_image: 2D numpy array of the convolved image.
    """
    image = image.astype(np.float32)
    kernel = kernel.astype(np.float32)

    # Get dimensions of the image and kernel
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    
    # Calculate padding sizes
    pad_h = k_h // 2
    pad_w = k_w // 2
    
    # Pad the image with zeros on all sides
    padded_image = np.pad(
        image,
        ((pad_h, pad_h), (pad_w, pad_w)), 
        mode='constant', 
        constant_values=0
        )
    
    # Prepare an output array for the convolved image
    kernel_flipped = np.flip(kernel, axis=(0, 1))
    convolved_image = np.zeros_like(image)
    
    # Perform convolution
    # 1. Using 4 loops implementation -- time comsuming
    # for i in range(H):
    #     for j in range(W):

    #         value = 0.0

    #         for u in range(kH):
    #             for v in range(kW):

    #                 value += (
    #                     padded_image[i + u, j + v]
    #                     * kernel_flipped[u, v]
    #                 )

    #         output[i, j] = value

    # 2. Using 2 loops implementation
    for i in range(img_h):
        for j in range(img_w):
            # Extract the region of interest
            region = padded_image[i:i + k_h, j:j + k_w]
            # Perform element-wise multiplication and sum the result
            convolved_value = np.sum(region * kernel_flipped)
            convolved_image[i, j] = convolved_value
            
    return convolved_image
    
if __name__ == "__main__":
    # 1. load the image
    # 2. align the two images by calling align_images
    # Now you are ready to write your own code for creating hybrid images!
    pass
