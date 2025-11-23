import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
os.makedirs("results", exist_ok=True)

def edge_detection(image):
    """Perform Sobel and Canny edge detection"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Sobel edge detection
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)
    sobel_combined = np.uint8(sobel_combined)
    
    # Canny edge detection
    canny_edges = cv2.Canny(gray, 100, 200)
    
    return gray, sobel_combined, canny_edges

def histogram_analysis(image):
    """Analyze image histogram and perform histogram equalization"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Calculate histogram
    hist_original = cv2.calcHist([gray], [0], None, [256], [0, 256])
    
    # Histogram equalization
    equalized = cv2.equalizeHist(gray)
    hist_equalized = cv2.calcHist([equalized], [0], None, [256], [0, 256])
    
    return gray, equalized, hist_original, hist_equalized

def color_space_conversion(image):
    """Convert between RGB and HSV color spaces"""
    # Convert BGR to RGB (OpenCV uses BGR by default)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Convert BGR to HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Split HSV channels
    h, s, v = cv2.split(hsv_image)
    
    return rgb_image, hsv_image, h, s, v

def pencil_sketch(image):
    """Convert image to pencil sketch style"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Invert the grayscale image
    inverted = cv2.bitwise_not(gray)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    
    # Invert the blurred image
    inverted_blurred = cv2.bitwise_not(blurred)
    
    # Create pencil sketch by dividing gray by inverted_blurred
    # Adding small value to denominator to avoid division by zero
    pencil_sketch = cv2.divide(gray, inverted_blurred, scale=256.0)
    
    return pencil_sketch

def main():
    # Read an image (replace with your own image path)
    image_path = 'photo.jpg'  # Change this to your image path
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not read image from {image_path}")
        print("Please make sure the image file exists and path is correct")
        return
    
    print("Processing image...")
    
    # 1. Edge Detection
    print("Performing edge detection...")
    gray, sobel_edges, canny_edges = edge_detection(image)
    
    # 2. Histogram Analysis
    print("Performing histogram analysis...")
    gray_hist, equalized, hist_orig, hist_eq = histogram_analysis(image)
    
    # 3. Color Space Conversion
    print("Performing color space conversion...")
    rgb_image, hsv_image, h_channel, s_channel, v_channel = color_space_conversion(image)
    
    # 4. Optional: Pencil Sketch
    print("Creating pencil sketch...")
    sketch = pencil_sketch(image)
    
    # Display results using matplotlib
    plt.figure(figsize=(20, 15))
    
    # Original image
    plt.subplot(4, 4, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    # Edge Detection Results
    plt.subplot(4, 4, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Grayscale')
    plt.axis('off')
    
    plt.subplot(4, 4, 3)
    plt.imshow(sobel_edges, cmap='gray')
    plt.title('Sobel Edge Detection')
    plt.axis('off')
    
    plt.subplot(4, 4, 4)
    plt.imshow(canny_edges, cmap='gray')
    plt.title('Canny Edge Detection')
    plt.axis('off')
    
    # Histogram Results
    plt.subplot(4, 4, 5)
    plt.imshow(gray_hist, cmap='gray')
    plt.title('Grayscale for Histogram')
    plt.axis('off')
    
    plt.subplot(4, 4, 6)
    plt.plot(hist_orig, color='black')
    plt.title('Original Histogram')
    plt.xlim([0, 256])
    
    plt.subplot(4, 4, 7)
    plt.imshow(equalized, cmap='gray')
    plt.title('Histogram Equalized')
    plt.axis('off')
    
    plt.subplot(4, 4, 8)
    plt.plot(hist_eq, color='black')
    plt.title('Equalized Histogram')
    plt.xlim([0, 256])
    
    # Color Space Results
    plt.subplot(4, 4, 9)
    plt.imshow(rgb_image)
    plt.title('RGB Color Space')
    plt.axis('off')
    
    plt.subplot(4, 4, 10)
    plt.imshow(hsv_image)
    plt.title('HSV Color Space')
    plt.axis('off')
    
    plt.subplot(4, 4, 11)
    plt.imshow(h_channel, cmap='gray')
    plt.title('H Channel (Hue)')
    plt.axis('off')
    
    plt.subplot(4, 4, 12)
    plt.imshow(s_channel, cmap='gray')
    plt.title('S Channel (Saturation)')
    plt.axis('off')
    
    plt.subplot(4, 4, 13)
    plt.imshow(v_channel, cmap='gray')
    plt.title('V Channel (Value)')
    plt.axis('off')
    
    # Pencil Sketch Result
    plt.subplot(4, 4, 14)
    plt.imshow(sketch, cmap='gray')
    plt.title('Pencil Sketch')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Save result images
    print("Saving result images...")
    cv2.imwrite('results/sobel_edges.jpg', sobel_edges)
    cv2.imwrite('results/canny_edges.jpg', canny_edges)
    cv2.imwrite('results/histogram_equalized.jpg', equalized)
    cv2.imwrite('results/hsv_image.jpg', hsv_image)
    cv2.imwrite('results/pencil_sketch.jpg', sketch)

    
    print("Processing completed! Check the saved images:")
    print("- sobel_edges.jpg")
    print("- canny_edges.jpg") 
    print("- histogram_equalized.jpg")
    print("- hsv_image.jpg")
    print("- pencil_sketch.jpg")

if __name__ == "__main__":
    main()