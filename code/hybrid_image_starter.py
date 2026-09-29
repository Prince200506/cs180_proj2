import matplotlib.pyplot as plt
from utils import align_images
# from util import convolve2d_scipy, convolve2d_custom
import cv2 as cv
import numpy as np
from scipy.signal import convolve2d
import os


def pass_images(img1_aligned, img2_aligned, sigma1=1, sigma2=1):
    
    blur_filter_low = cv.getGaussianKernel(ksize=int(6 * sigma1 + 1), sigma=sigma1)
    blur_filter_low = blur_filter_low @ blur_filter_low.T  # Create a 2D Gaussian filter

    blur_filter_high = cv.getGaussianKernel(ksize=int(6 * sigma2 + 1), sigma=sigma2)
    blur_filter_high = blur_filter_high @ blur_filter_high.T  # Create a 2D Gaussian filter
    print("Aligned image shapes:", img1_aligned.shape, img2_aligned.shape)

    high_pass_img2 = np.zeros_like(img2_aligned)
    low_pass_img1 = np.zeros_like(img1_aligned)
    # do Gaussian filtering in part2.1
    for i in range(img1_aligned.shape[2]):  # Assuming the images are in HxWxC format
        low_pass_img1[:, :, i] = convolve2d(img1_aligned[:, :, i], blur_filter_low, mode='same')
        high_pass_img2[:, :, i] = convolve2d(img2_aligned[:, :, i], blur_filter_high, mode='same')

    # high-pass filter
    high_pass_img2 = img2_aligned - high_pass_img2

    return low_pass_img1, high_pass_img2

def merge_images(low_pass_img1, high_pass_img2, alpha_low=1, alpha_high=1):
    # merge the two images
    hybrid = alpha_low * low_pass_img1 + alpha_high * high_pass_img2
    hybrid = np.clip(hybrid, 0, 1)

    return hybrid



if __name__== "__main__":
    
    # read_paths = ['images/test1/', 'images/test2/', 'images/test3/']


    idx = 3

    im1 = plt.imread(f'images/test{idx}/xiaomi.jpg') / 255.0
    im2 = plt.imread(f'images/test{idx}/tiger.jpg') / 255.0
    alpha_low = 0.8
    alpha_high = 1.5

    im1_aligned, im2_aligned = align_images(im1, im2)

    blurred_img1, high_pass_img2 = pass_images(im1_aligned, im2_aligned, sigma1=5, sigma2=5)
    # save the aligned images
    if not os.path.exists(f'result/test{idx}'):
        os.makedirs(f'result/test{idx}')

    plt.imsave(f'result/test{idx}/aligned_low.png', im1_aligned)
    plt.imsave(f'result/test{idx}/aligned_high.png', im2_aligned)
    # save the blurred and high-pass images
    plt.imsave(f'result/test{idx}/blurred.png', blurred_img1)
    plt.imsave(f'result/test{idx}/high_pass.png', np.clip(high_pass_img2 + 0.5, 0, 1))
    merge_images1 = merge_images(blurred_img1, high_pass_img2, alpha_low, alpha_high)
    
    # save the merged image
    plt.imsave(f'result/test{idx}/merged.png', merge_images1)

    plt.figure(figsize=(10, 5))
    plt.imshow(merge_images1, cmap='gray')
    plt.title(f'Merged Image (alpha1={alpha_low}, alpha2={alpha_high})')
    plt.axis('off')
    plt.show()
    
