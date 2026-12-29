import cv2

img = cv2.imread(
    r"C:\Users\My PC\Downloads\2bdadcc3-26c5-4735-a510-5f4afbaf82de.jpg")

if img is not None:
    resized_img = cv2.resize(
        img, (1024, 760), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite('resized_image.jpg', resized_img)
