import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

img_dir = "Z:/@Experiment Data/Dental caries/DEJ Line/3_1. Averaged_drawing_DW"
save_dir = "Z:/@Experiment Data/Dental caries/DEJ Line/4_1. Averaged_label_DW"
img_lst = os.listdir(img_dir)

img_lst = [f for f in img_lst if f.endswith('jpg') | f.endswith('bmp') | f.endswith('png') | f.endswith('JPEG') ]

for img_name in img_lst:
    print(img_name)
    img = cv2.imread(os.path.join(img_dir, img_name))

    save_img = np.zeros_like(img)

    img_shape = img.shape

    for _x in range(img_shape[0]):
        for _y in range(img_shape[1]):
            if img[_x, _y, 2] > (np.mean(img[_x, _y, :]) + 20):
                save_img[_x, _y, :] = 255
            else:
                save_img[_x, _y, :] = 0

    cv2.imwrite(os.path.join(save_dir, img_name), save_img)

