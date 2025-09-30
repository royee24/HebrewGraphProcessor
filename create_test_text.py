#!/usr/bin/env python3
"""
Create test images with actual text (not matplotlib graphics)
"""

from PIL import Image, ImageDraw, ImageFont

def create_real_text_image():
    """Create image with real drawable text"""
    
    # Create white background
    img = Image.new('RGB', (400, 200), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw simple black text
    try:
        # Try to use a larger font if available
        font = ImageFont.truetype("arial.ttf", 32)
    except:
        # Fallback to default font
        font = ImageFont.load_default()
    
    # Draw English text
    draw.text((20, 50), "HELLO WORLD", fill='black', font=font)
    draw.text((20, 100), "TEST 123", fill='black', font=font)
    
    img.save('test_real_english.png')
    print("Created test_real_english.png with actual text")

def create_hebrew_real_text():
    """Create Hebrew text with PIL"""
    img = Image.new('RGB', (400, 200), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except:
        font = ImageFont.load_default()
    
    # Simple Hebrew text
    draw.text((20, 50), "שלום עולם", fill='black', font=font)  # "Hello World" in Hebrew
    draw.text((20, 100), "בדיקה", fill='black', font=font)     # "Test" in Hebrew
    
    img.save('test_real_hebrew.png')
    print("Created test_real_hebrew.png with actual Hebrew text")

if __name__ == "__main__":
    create_real_text_image()
    create_hebrew_real_text()
    print("\nNow test with:")
    print("python 02_text_extractor/extract_text.py test_real_english.png")
    print("python 02_text_extractor/extract_text.py test_real_hebrew.png")
