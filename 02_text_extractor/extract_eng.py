from PIL import Image
import pytesseract

# Open the image
img = Image.open("../high_contrast_test.png")

# Run OCR (English by default)
text = pytesseract.image_to_string(img, lang="eng")

print("Detected text:", repr(text))
