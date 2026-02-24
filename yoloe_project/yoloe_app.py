#!/usr/bin/env python3
"""
=============================================================================
YOLOE Interactive Terminal App
=============================================================================
Run object detection using 3 methods:
1. Text Prompt - Detect objects by name
2. Visual Prompt - Detect objects using cropped reference images
3. Prompt-Free - Automatic detection (4,585 classes)
=============================================================================
"""

import os
import numpy as np
from pathlib import Path
import cv2


def clear_screen():
    os.system('clear' if os.name != 'nt' else 'cls')


def print_header():
    print("\n" + "=" * 60)
    print("        YOLOE - Real-Time Object Detection App")
    print("=" * 60)


def print_menu():
    print("\nSelect detection method:")
    print("-" * 40)
    print("  [1] Text Prompt    - Detect by class names")
    print("  [2] Visual Prompt  - Detect using cropped images")
    print("  [3] Prompt-Free    - Auto-detect everything")
    print("-" * 40)
    print("  [q] Quit")
    print()


def get_image_path(prompt="Enter image path"):
    """Get and validate image path from user."""
    while True:
        print(f"\n{prompt} (or 'b' to go back):")
        path = input(">>> ").strip()
        
        if path.lower() == 'b':
            return None
        
        # Handle URLs
        if path.startswith('http://') or path.startswith('https://'):
            return path
        
        # Handle local files
        if os.path.exists(path):
            return path
        
        # Check in test_images folder
        test_path = os.path.join("test_images", path)
        if os.path.exists(test_path):
            return test_path
        
        # Check in reference_images folder
        ref_path = os.path.join("reference_images", path)
        if os.path.exists(ref_path):
            return ref_path
        
        print(f"\n  [ERROR] File not found: {path}")
        print("  Tip: Place images in 'test_images/' or 'reference_images/' folder")


def get_text_classes():
    """Get class names for text prompt."""
    print("\nEnter class names to detect (comma-separated):")
    print("Example: person, car, dog, cat")
    
    while True:
        classes_input = input(">>> ").strip()
        
        if not classes_input:
            print("  [ERROR] Please enter at least one class name")
            continue
        
        classes = [c.strip() for c in classes_input.split(',') if c.strip()]
        
        if classes:
            return classes
        
        print("  [ERROR] Invalid input. Enter class names separated by commas.")


def run_text_prompt(image_path, classes):
    """Run text prompt detection."""
    from ultralytics import YOLOE
    
    print("\n" + "=" * 60)
    print("RUNNING TEXT PROMPT DETECTION")
    print("=" * 60)
    
    print(f"\nImage: {image_path}")
    print(f"Classes: {classes}")
    
    print("\n[1/3] Loading model...")
    model = YOLOE("yoloe-11s-seg.pt")
    
    print("[2/3] Setting classes...")
    model.set_classes(classes)
    
    print("[3/3] Running detection...")
    results = model.predict(
        source=image_path,
        save=True,
        project="results",
        name="text_prompt",
        exist_ok=True
    )
    
    display_results(results, "text_prompt")
    return results


def run_visual_prompt(target_image, reference_image, class_name):
    """
    Run visual prompt detection using a cropped reference image.
    
    The cropped reference image is used as an example of what to detect.
    The model will find similar objects in the target image.
    """
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    
    print("\n" + "=" * 60)
    print("RUNNING VISUAL PROMPT DETECTION")
    print("=" * 60)
    
    print(f"\nTarget Image: {target_image}")
    print(f"Reference Image: {reference_image}")
    print(f"Class Name: {class_name}")
    
    print("\n[1/3] Loading model...")
    model = YOLOE("yoloe-11s-seg.pt")
    
    print("[2/3] Processing reference image...")
    ref_img = cv2.imread(reference_image)
    if ref_img is None:
        print(f"  [ERROR] Could not read: {reference_image}")
        return None
    
    h, w = ref_img.shape[:2]
    print(f"  Reference size: {w}x{h}")
    
    # Use ENTIRE cropped image as the bounding box
    visual_prompts = dict(
        bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
        cls=np.array([0], dtype=np.int32),
    )
    print(f"  Using entire crop as visual prompt for '{class_name}'")
    
    print("[3/3] Running detection...")
    results = model.predict(
        source=target_image,
        refer_image=reference_image,
        visual_prompts=visual_prompts,
        predictor=YOLOEVPSegPredictor,
        save=True,
        project="results",
        name="visual_prompt",
        exist_ok=True
    )
    
    display_results(results, "visual_prompt", {0: class_name})
    return results


def run_prompt_free(image_path):
    """Run prompt-free detection."""
    from ultralytics import YOLOE
    
    print("\n" + "=" * 60)
    print("RUNNING PROMPT-FREE DETECTION")
    print("=" * 60)
    
    print(f"\nImage: {image_path}")
    print("Using built-in vocabulary (4,585 classes)")
    
    print("\n[1/2] Loading prompt-free model...")
    model = YOLOE("yoloe-11s-seg-pf.pt")
    
    print("[2/2] Running detection...")
    results = model.predict(
        source=image_path,
        save=True,
        project="results",
        name="prompt_free",
        exist_ok=True
    )
    
    display_results(results, "prompt_free")
    return results


def display_results(results, method, custom_names=None):
    """Display detection results."""
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    num_detections = len(results[0].boxes)
    print(f"\nTotal objects detected: {num_detections}")
    
    if num_detections == 0:
        print("No objects detected.")
        print("\nTips:")
        print("  - Try a clearer reference image")
        print("  - Make sure the object is visible in target image")
        print("  - Try adjusting the crop to show the full object")
        return
    
    print("-" * 50)
    
    for i, box in enumerate(results[0].boxes):
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()
        
        if custom_names and class_id in custom_names:
            class_name = custom_names[class_id]
        else:
            class_name = results[0].names.get(class_id, f"class_{class_id}")
        
        print(f"\n  [{i+1}] {class_name}")
        print(f"      Confidence: {confidence:.1%}")
        print(f"      Box: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
    
    if results[0].masks is not None:
        print(f"\n  Segmentation masks: {len(results[0].masks)} generated")
    
    print("\n" + "-" * 50)
    print(f"Results saved to: results/{method}/")
    print("=" * 60)


def show_visual_prompt_help():
    """Show help for visual prompt method."""
    print("\n" + "=" * 60)
    print("VISUAL PROMPT - How to Use")
    print("=" * 60)
    print("""
Detect objects by showing a CROPPED EXAMPLE IMAGE.

WHAT YOU NEED:
  1. TARGET image  - Where to search for objects
  2. REFERENCE image - Cropped example of what to find
  3. CLASS NAME - What to call the detected objects

HOW TO CREATE A REFERENCE IMAGE:
  1. Open any image with your object
  2. Crop just the object (tight crop works best)
  3. Save it as a new image file
  4. Place it in 'reference_images/' folder

EXAMPLE:
  To find cats in photo.jpg:
  1. Crop a cat from any image -> save as cat.jpg
  2. Put cat.jpg in reference_images/
  3. Run Visual Prompt:
     - Target: photo.jpg
     - Reference: cat.jpg
     - Class: cat
""")
    print("=" * 60)


def main():
    """Main application loop."""
    
    # Create directories
    Path("test_images").mkdir(exist_ok=True)
    Path("reference_images").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    
    while True:
        clear_screen()
        print_header()
        print_menu()
        
        choice = input("Enter choice: ").strip().lower()
        
        if choice == 'q':
            print("\nGoodbye!\n")
            break
        
        if choice not in ['1', '2', '3']:
            print("\n  [ERROR] Invalid choice. Press Enter to continue...")
            input()
            continue
        
        try:
            if choice == '1':
                # Text Prompt
                image_path = get_image_path("Enter TARGET image path")
                if image_path is None:
                    continue
                classes = get_text_classes()
                run_text_prompt(image_path, classes)
                
            elif choice == '2':
                # Visual Prompt
                show_visual_prompt_help()
                print("\nPress Enter to continue...")
                input()
                
                target_image = get_image_path("Enter TARGET image path (where to detect)")
                if target_image is None:
                    continue
                
                reference_image = get_image_path("Enter REFERENCE image path (cropped example)")
                if reference_image is None:
                    continue
                
                print("\nEnter CLASS NAME for detected objects:")
                class_name = input(">>> ").strip()
                if not class_name:
                    class_name = "object"
                
                run_visual_prompt(target_image, reference_image, class_name)
                
            elif choice == '3':
                # Prompt-Free
                image_path = get_image_path("Enter image path")
                if image_path is None:
                    continue
                run_prompt_free(image_path)
        
        except Exception as e:
            print(f"\n  [ERROR] {e}")
            import traceback
            traceback.print_exc()
        
        print("\nPress Enter to continue...")
        input()


if __name__ == "__main__":
    main()
