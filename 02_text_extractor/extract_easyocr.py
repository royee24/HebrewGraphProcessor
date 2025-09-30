import easyocr
from PIL import Image

print("=== EasyOCR Simple Test ===")

try:
    print("Initializing EasyOCR reader...")
    # Initialize EasyOCR reader (English only)
    reader = easyocr.Reader(['en'], gpu=False)
    print("✅ Reader initialized successfully!")

    # Open the image
    img_path = "../high_contrast_test.png"
    print(f"Processing image: {img_path}")

    # Run OCR
    results = reader.readtext(img_path)
    print(f"✅ OCR completed. Found {len(results)} text regions.")

    if results:
        print("Detected text:")
        for i, (bbox, text, confidence) in enumerate(results):
            print(f"  {i+1}. Text: '{text}' (confidence: {confidence:.3f})")
    else:
        print("❌ No text detected in the image")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("=== Test Complete ===")
