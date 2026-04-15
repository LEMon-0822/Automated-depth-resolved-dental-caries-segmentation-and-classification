import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

img_dir = "Z:/@Experiment Data/Dental caries/DEJ Line/1_2. Averaged_X_ray"
save_dir = "Z:/@Experiment Data/Dental caries/DEJ Line/2_2. Averaged_cropping_X_ray"
img_lst = os.listdir(img_dir)

img_lst = [f for f in img_lst if f.endswith('jpg') | f.endswith('bmp') | f.endswith('png') | f.endswith('JPEG') ]

for img_name in img_lst:
    print(img_name)
    img = cv2.imread(os.path.join(img_dir, img_name))

    save_img = np.zeros_like((690, 1530))

    img_shape = img.shape

    save_img = img[250:900, 400:1860]

    cv2.imwrite(os.path.join(save_dir, img_name), save_img)