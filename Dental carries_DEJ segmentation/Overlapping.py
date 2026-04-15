import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

input_img = cv2.imread('252.jpg')
label_img = cv2.imread('252.png')

cv2.imshow('test', label_img)
cv2.waitKey()
cv2.destroyAllWindows()
