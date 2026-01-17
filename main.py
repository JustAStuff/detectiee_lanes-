import cv2
import os
import sys
from lane_detector import LaneDetector
from car_detector import CarDetector

def main():
    # Setup
    input_dir = 'assets'
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Check for cars.xml
    if not os.path.exists('cars.xml'):
        print("Warning: cars.xml not found. Car detection might fail.")
        # We might want to download it automatically if possible, or assume the user has it.
    
    lane_detector = LaneDetector()
    car_detector = CarDetector('cars.xml')
    
    # Process images in assets
    if not os.path.exists(input_dir):
        print(f"Error: {input_dir} directory not found.")
        return

    files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.mp4', '.avi'))]
    
    for filename in files:
        path = os.path.join(input_dir, filename)
        
        if filename.lower().endswith(('.mp4', '.avi', '.mov')):
            # Skip video for now as per user request
            print(f"Skipping video {filename}...")
            continue
            
            # Process Video
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"Error opening video {filename}")
                continue
                
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            out_path = os.path.join(output_dir, f"out_{filename}")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
            
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 1. Lane Detection
                try:
                    lane_result = lane_detector.process(frame)
                except Exception as e:
                    # print(f"Error in lane detection frame {frame_count}: {e}")
                    lane_result = frame.copy()

                # 2. Car Detection
                try:
                    cars = car_detector.detect(frame) # Using original frame for detection
                    
                    # Alarm Logic
                    height_f, width_f, _ = frame.shape
                    for (x, y, w, h) in cars:
                        car_bottom = y + h
                        if car_bottom > height_f * 0.65:
                           cv2.putText(lane_result, "WARNING!", (int(width_f/2) - 50, int(height_f/2)), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                           cv2.rectangle(lane_result, (x, y), (x+w, y+h), (0, 0, 255), 3)
                        else:
                            cv2.rectangle(lane_result, (x, y), (x+w, y+h), (0, 255, 0), 2)

                    final_result = lane_result
                except Exception as e:
                    final_result = lane_result
                
                out.write(final_result)
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"Processed {frame_count} frames of {filename}...", end='\r')

            cap.release()
            out.release()
            print(f"\nSaved processed video to {out_path}")
            continue

        print(f"Processing {path}...")
        image = cv2.imread(path)
        if image is None:
            print(f"Failed to load {path}")
            continue
            
        # 1. Lane Detection
        try:
            lane_detector.reset() # Reset history for independent images
            lane_result = lane_detector.process(image)
        except Exception as e:
            print(f"Error in lane detection for {filename}: {e}")
            lane_result = image.copy()
            
        # 2. Car Detection
        # Check car distance
        try:
            cars = car_detector.detect(image)
            
            # Simple Distance Logic
            # The closer the car (lower in the image -> higher Y pixel value), the closer it is.
            # Assuming 720p or similar, bottom is ~700.
            height, width, _ = image.shape
            alarm_threshold_y = height * 0.8 # Unused for now, using bounding box size/y-pos
            
            for (x, y, w, h) in cars:
                # Calculate "Distance" metric (heuristic)
                # Bottom of the box
                car_bottom = y + h
                
                # If car bottom is in the lower 30% of the screen, it's close
                if car_bottom > height * 0.65:
                   cv2.putText(lane_result, "WARNING: TOO CLOSE!", (int(width/2) - 100, int(height/2)), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                   cv2.rectangle(lane_result, (x, y), (x+w, y+h), (0, 0, 255), 3) # Red box for danger
                else:
                    cv2.rectangle(lane_result, (x, y), (x+w, y+h), (0, 255, 0), 2) # Green box safe

            final_result = lane_result
        except Exception as e:
            print(f"Error in car detection for {filename}: {e}")
            final_result = lane_result

        # Save output
        out_path = os.path.join(output_dir, f"out_{filename}")
        cv2.imwrite(out_path, final_result)
        print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()
