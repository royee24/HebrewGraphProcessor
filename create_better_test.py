#!/usr/bin/env python3
"""
Create high-quality test image for OCR
"""

from PIL import Image, ImageDraw, ImageFont

# Create large, high-contrast image
img = Image.new('RGB', (800, 400), color='white')
draw = ImageDraw.Draw(img)

# Try to get a larger font
try:
    font = ImageFont.truetype("arial.ttf", 48)
    print("Using Arial font")
except:
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 48)
        print("Using Windows Arial font")
    except:
        font = ImageFont.load_default()
        print("Using default font")

# Draw large, bold text
draw.rectangle([0, 0, 800, 400], fill='white')  # Ensure white background
draw.text((50, 100), "HELLO WORLD", fill='black', font=font)
draw.text((50, 200), "TEST 123 ABC", fill='black', font=font)
draw.text((50, 300), "NUMBERS: 456", fill='black', font=font)

# Save with high DPI
img.save('high_contrast_test.png', dpi=(300, 300))
print("Created high_contrast_test.png with large text")

# Also create a number-only test
img2 = Image.new('RGB', (600, 300), color='white')
draw2 = ImageDraw.Draw(img2)
draw2.text((50, 50), "123", fill='black', font=font)
draw2.text((50, 150), "456", fill='black', font=font)
draw2.text((50, 250), "789%", fill='black', font=font)
img2.save('numbers_test.png', dpi=(300, 300))
print("Created numbers_test.png")

print("\nTest these with:")
print("python 02_text_extractor/extract_text.py high_contrast_test.png")
print("python 02_text_extractor/extract_text.py numbers_test.png")
