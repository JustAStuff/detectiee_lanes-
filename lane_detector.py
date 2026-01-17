import cv2
import numpy as np
from collections import deque

class LaneDetector:
    def __init__(self, buffer_size=5):
        # Buffers for temporal smoothing
        self.left_fit_buffer = deque(maxlen=buffer_size)
        self.right_fit_buffer = deque(maxlen=buffer_size)
        
        # Lane detection confidence tracking
        self.left_confidence = 0
        self.right_confidence = 0

    def reset(self):
        """Resets the temporal buffers."""
        self.left_fit_buffer.clear()
        self.right_fit_buffer.clear()
        self.left_confidence = 0
        self.right_confidence = 0
        
    def filter_colors(self, image):
        """filters white and yellow road markings. (Used inside preprocess if needed, but HLS overrides)"""
        # Kept for legacy or fallback, but preprocess uses HLS now.
        hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
        lower_white = np.array([0, 160, 0])
        upper_white = np.array([180, 255, 255])
        white_mask = cv2.inRange(hls, lower_white, upper_white)
        lower_yellow = np.array([10, 50, 50])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)
        combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
        masked_image = cv2.bitwise_and(image, image, mask=combined_mask)
        return masked_image

    def preprocess(self, image):
        """
        Enhanced preprocessing focused on white/yellow lane markings while avoiding barriers.
        """
        height, width = image.shape[:2]
        
        # 1. Convert to multiple color spaces
        hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. Enhanced white lane detection - focus on bright white markings
        l_channel = hls[:,:,1]
        white_hls = np.zeros_like(l_channel)
        white_hls[(l_channel > 180) & (l_channel <= 255)] = 255  # Very bright whites only
        
        # HSV white detection - very restrictive
        white_hsv = np.zeros_like(gray)
        white_hsv[((hsv[:,:,1] < 25) & (hsv[:,:,2] > 180))] = 255  # Pure whites
        
        # Grayscale white detection for B&W images
        white_gray = np.zeros_like(gray)
        white_gray[gray > 220] = 255  # Very bright pixels only
        
        # 3. Enhanced yellow lane detection - focus on bright yellows
        yellow_hsv = np.zeros_like(gray)
        yellow_hsv[((hsv[:,:,0] >= 20) & (hsv[:,:,0] <= 30) & 
                    (hsv[:,:,1] > 100) & (hsv[:,:,2] > 100))] = 255  # Bright yellows
        
        s_channel = hls[:,:,2]
        yellow_hls = np.zeros_like(s_channel)
        yellow_hls[((hls[:,:,0] >= 20) & (hls[:,:,0] <= 30) & 
                    (s_channel > 100) & (l_channel > 100))] = 255
        
        # 4. Combine color detections
        color_binary = np.zeros_like(gray)
        color_binary[(white_hls == 255) | (white_hsv == 255) | (white_gray == 255) |
                    (yellow_hsv == 255) | (yellow_hls == 255)] = 255
        
        # 5. Gradient detection for lane edges
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        abs_sobelx = np.absolute(sobelx)
        
        # Focus on strong gradients only
        grad_thresh = np.percentile(abs_sobelx, 90)
        gradient_binary = np.zeros_like(gray)
        gradient_binary[abs_sobelx > grad_thresh] = 255
        
        # 6. Combine color and gradient - prioritize color detection
        combined_binary = np.zeros_like(gray)
        combined_binary[(color_binary == 255)] = 255  # Start with color
        
        # Add gradient only where no color was detected
        combined_binary[(combined_binary == 0) & (gradient_binary == 255)] = 255
        
        # 7. Remove barrier-like horizontal structures
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        horizontal_noise = cv2.morphologyEx(combined_binary, cv2.MORPH_OPEN, horizontal_kernel)
        combined_binary = cv2.subtract(combined_binary, horizontal_noise)
        
        # 8. Clean up with morphological operations
        kernel = np.ones((2,2), np.uint8)
        combined_binary = cv2.morphologyEx(combined_binary, cv2.MORPH_CLOSE, kernel)
        
        return combined_binary

    def region_of_interest(self, edges):
        """Enhanced ROI with smarter barrier handling."""
        height, width = edges.shape
        mask = np.zeros_like(edges)

        # Less aggressive ROI - allow more area for lane detection
        bottom_width = 0.8   # Increased to capture more lanes
        top_width = 0.1      # Slightly wider at top
        roi_height = 0.4     # ROI height
        
        polygon = np.array([[
            (int(width * (1 - bottom_width) / 2), height),                    
            (int(width * (1 - top_width) / 2), int(height * roi_height)),     
            (int(width * (1 + top_width) / 2), int(height * roi_height)),     
            (int(width * (1 + bottom_width) / 2), height),                    
        ]], np.int32)
        
        cv2.fillPoly(mask, polygon, 255)

        # More targeted center barrier exclusion
        # Only exclude the immediate center where the barrier is
        center_exclusion_width = 0.12  # Reduced from 0.25 to only exclude actual barrier
        barrier_poly = np.array([[
            (int(width * (0.5 - center_exclusion_width/2)), height),
            (int(width * (0.5 - center_exclusion_width/3)), int(height * 0.5)), 
            (int(width * (0.5 + center_exclusion_width/3)), int(height * 0.5)),
            (int(width * (0.5 + center_exclusion_width/2)), height),
        ]], np.int32)
        cv2.fillPoly(mask, barrier_poly, 0)

        masked_image = cv2.bitwise_and(edges, mask)
        return masked_image

    def detect_lines(self, edges):
        """Improved Hough Transform with better parameters."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(edges, (5, 5), 0)
        
        lines = cv2.HoughLinesP(
            blurred,
            rho=1,              # 1 pixel precision
            theta=np.pi/180,    # 1 degree precision  
            threshold=20,       # Minimum votes for a line
            minLineLength=40,   # Minimum line length
            maxLineGap=100      # Maximum gap between line segments
        )
        return lines

    def detect_barriers(self, image):
        """
        Enhanced barrier detection to identify concrete dividers and guardrails.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        # 1. Detect horizontal structures (typical of concrete barriers)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        horizontal_features = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        
        # 2. Detect thick vertical edges (barrier sides)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 20))
        vertical_features = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # 3. Look for continuous gray/concrete colored regions
        # Barriers are typically gray/concrete colored (120-180 intensity range)
        concrete_mask = np.zeros_like(gray)
        concrete_mask[(gray > 100) & (gray < 200)] = 255
        
        # 4. Combine all barrier indicators
        barrier_features = cv2.bitwise_or(horizontal_features, vertical_features)
        barrier_features = cv2.bitwise_or(barrier_features, concrete_mask)
        
        # 5. Focus on center region where barriers typically appear
        barrier_mask = np.zeros_like(gray)
        center_start = int(width * 0.35)
        center_end = int(width * 0.65)
        barrier_mask[:, center_start:center_end] = barrier_features[:, center_start:center_end]
        
        # 6. Morphological operations to connect barrier segments
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 10))
        barrier_mask = cv2.morphologyEx(barrier_mask, cv2.MORPH_CLOSE, kernel)
        
        return barrier_mask > 80

    def average_slope_intercept(self, image, lines):
        """
        Simplified but effective line aggregation that avoids center barriers.
        """
        if lines is None:
            if self.left_fit_buffer and self.right_fit_buffer:
                return (self._get_smoothed_line('left', image), "Buffered"), (self._get_smoothed_line('right', image), "Buffered")
            return (None, "No Detection"), (None, "No Detection")

        left_candidates = []
        right_candidates = []
        height, width = image.shape[:2]

        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            
            # Skip lines that are too short or vertical
            if abs(x2 - x1) < 5:
                continue
                
            try:
                parameters = np.polyfit((x1, x2), (y1, y2), 1)
                slope = parameters[0]
                intercept = parameters[1]
            except (np.RankWarning, np.linalg.LinAlgError):
                continue
            
            # Filter slopes - be more lenient
            if abs(slope) < 0.2 or abs(slope) > 4.0: 
                continue

            line_length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            line_center_x = (x1 + x2) / 2
            
            # Simple position-based classification with barrier avoidance
            # Avoid the center 30% of the image where barriers typically are
            barrier_zone_start = width * 0.35
            barrier_zone_end = width * 0.65
            
            if slope < 0:  # Left lane candidate
                # Must be on left side and not in barrier zone
                if line_center_x < barrier_zone_start and line_center_x > width * 0.1:
                    left_candidates.append((slope, intercept, line_length))
            else:  # Right lane candidate  
                # Must be on right side and not in barrier zone
                if line_center_x > barrier_zone_end and line_center_x < width * 0.9:
                    right_candidates.append((slope, intercept, line_length))

        # Get best lanes with confidence scoring
        left_avg, left_conf = self._get_best_lane_with_confidence(left_candidates, "left", image.shape)
        right_avg, right_conf = self._get_best_lane_with_confidence(right_candidates, "right", image.shape)

        # Update confidence and buffers
        self.left_confidence = left_conf
        self.right_confidence = right_conf
        
        # Add to buffer if confidence is reasonable
        if left_avg and left_conf > 0.2: 
            self.left_fit_buffer.append(left_avg)
        if right_avg and right_conf > 0.2: 
            self.right_fit_buffer.append(right_avg)

        # Fallback to buffered data if current detection is poor
        if not left_avg or left_conf < 0.15:
            if self.left_fit_buffer: 
                left_avg = self._get_smoothed_params('left')
                left_conf = 0.3
        if not right_avg or right_conf < 0.15:
            if self.right_fit_buffer: 
                right_avg = self._get_smoothed_params('right')
                right_conf = 0.3

        left_line = self._make_coordinates(image, left_avg)
        right_line = self._make_coordinates(image, right_avg)

        # Determine line style based on confidence
        left_style = "Solid" if left_conf > 0.4 else "Dashed" if left_conf > 0.2 else "Uncertain"
        right_style = "Solid" if right_conf > 0.4 else "Dashed" if right_conf > 0.2 else "Uncertain"

        return (left_line, left_style), (right_line, right_style)

    def _is_line_on_barrier(self, line, barrier_mask):
        """
        Check if a detected line is actually on a barrier.
        """
        if line is None:
            return False
            
        x1, y1, x2, y2 = line
        
        # Sample points along the line
        num_samples = 20
        barrier_hits = 0
        
        for i in range(num_samples):
            t = i / (num_samples - 1)
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            
            if (0 <= y < barrier_mask.shape[0] and 0 <= x < barrier_mask.shape[1]):
                if barrier_mask[y, x]:
                    barrier_hits += 1
        
        # If more than 40% of the line is on a barrier, consider it a barrier line
        return barrier_hits > num_samples * 0.4

    def _get_best_lane_with_confidence(self, candidates, side, shape):
        """
        Improved lane selection that handles shallow slopes better.
        """
        if not candidates:
            return None, 0.0
        
        height, width = shape[:2]
        
        valid_lines = []
        for i, (slope, intercept, line_length) in enumerate(candidates):
            # Calculate intersection points
            y_bottom = height
            y_top = int(height * 0.6)
            
            try:
                x_bottom = (y_bottom - intercept) / slope
                x_top = (y_top - intercept) / slope
            except ZeroDivisionError:
                continue
            
            # More lenient validation for shallow slopes
            if side == "left":
                # Left lane: allow wider range and shallow slopes
                slope_ok = -3.0 < slope < -0.2
                
                # For shallow slopes, check if the line passes through the expected lane area
                # Check multiple points along the line within the image bounds
                y_check = int(height * 0.8)  # Check at 80% down the image
                try:
                    x_check = (y_check - intercept) / slope
                    pos_ok = 0 < x_check < width * 0.5  # Should be in left half
                except:
                    pos_ok = False
                
                if slope_ok and pos_ok:
                    # Calculate confidence
                    length_conf = min(1.0, line_length / 40.0)
                    slope_conf = min(1.0, abs(slope) / 1.0)
                    
                    # Position preference based on where line passes through image
                    ideal_x = width * 0.25
                    pos_conf = 1.0 - abs(x_check - ideal_x) / (width * 0.25)
                    pos_conf = max(0.1, min(1.0, pos_conf))
                    
                    confidence = (length_conf * 0.4 + slope_conf * 0.3 + pos_conf * 0.3)
                    valid_lines.append((slope, intercept, x_check, confidence))  # Use x_check instead of x_bottom
                    
            else:  # right
                # Right lane: similar adjustments
                slope_ok = 0.2 < slope < 3.0
                
                # Check if line passes through expected right lane area
                y_check = int(height * 0.8)
                try:
                    x_check = (y_check - intercept) / slope
                    pos_ok = width * 0.5 < x_check < width  # Should be in right half
                except:
                    pos_ok = False
                
                if slope_ok and pos_ok:
                    length_conf = min(1.0, line_length / 40.0)
                    slope_conf = min(1.0, abs(slope) / 1.0)
                    
                    ideal_x = width * 0.75
                    pos_conf = 1.0 - abs(x_check - ideal_x) / (width * 0.25)
                    pos_conf = max(0.1, min(1.0, pos_conf))
                    
                    confidence = (length_conf * 0.4 + slope_conf * 0.3 + pos_conf * 0.3)
                    valid_lines.append((slope, intercept, x_check, confidence))  # Use x_check instead of x_bottom
        
        if not valid_lines:
            return None, 0.0

        # Select highest confidence line
        valid_lines.sort(key=lambda x: x[3], reverse=True)
        best_line = valid_lines[0]
        
        # Average multiple good candidates if available
        if len(valid_lines) > 1:
            high_conf_lines = [line for line in valid_lines if line[3] > best_line[3] * 0.7]
            if len(high_conf_lines) > 1:
                slopes = [x[0] for x in high_conf_lines]
                intercepts = [x[1] for x in high_conf_lines]
                avg_confidence = np.mean([x[3] for x in high_conf_lines])
                return (np.mean(slopes), np.mean(intercepts)), avg_confidence
        
        return (best_line[0], best_line[1]), best_line[3]

    def _get_smoothed_params(self, side):
        buffer = self.left_fit_buffer if side == 'left' else self.right_fit_buffer
        if not buffer: return None
        slopes, intercepts = zip(*buffer)
        return (np.mean(slopes), np.mean(intercepts))

    def _get_smoothed_line(self, side, image):
        params = self._get_smoothed_params(side)
        return self._make_coordinates(image, params)

    def _make_coordinates(self, image, line_parameters):
        if line_parameters is None: return None
        slope, intercept = line_parameters
        y1 = image.shape[0]
        y2 = int(y1 * 0.6)
        try:
            x1 = int((y1 - intercept) / slope)
            x2 = int((y2 - intercept) / slope)
        except: return None
        return np.array([x1, y1, x2, y2])

    def display_lane_area(self, image, left_line_data, right_line_data):
        line_image = np.zeros_like(image)
        left_line, left_style = left_line_data
        right_line, right_style = right_line_data
        
        if left_line is not None and right_line is not None:
            pts = np.array([
                [left_line[0], left_line[1]],
                [left_line[2], left_line[3]],
                [right_line[2], right_line[3]],
                [right_line[0], right_line[1]]
            ])
            cv2.fillPoly(line_image, [pts], (0, 255, 0))
            
        return line_image

    def process(self, image, debug=False):
        # 1. Preprocess (HLS + Sobel)
        edges = self.preprocess(image)
        
        # 2. ROI
        masked = self.region_of_interest(edges)
        
        # 3. Detect
        lines = self.detect_lines(masked)
        
        # 4. Average
        left_data, right_data = self.average_slope_intercept(image, lines)
        
        # 5. Visualize
        lane_area = self.display_lane_area(image, left_data, right_data)
        combined = cv2.addWeighted(image, 0.8, lane_area, 1, 1)
        
        # Draw individual lane lines with confidence-based styling
        left_line, left_style = left_data
        right_line, right_style = right_data
        
        if left_line is not None:
            color = (255, 0, 0) if self.left_confidence > 0.5 else (128, 0, 128)
            thickness = 8 if self.left_confidence > 0.5 else 4
            cv2.line(combined, (left_line[0], left_line[1]), 
                    (left_line[2], left_line[3]), color, thickness)
        
        if right_line is not None:
            color = (0, 0, 255) if self.right_confidence > 0.5 else (128, 0, 128)
            thickness = 8 if self.right_confidence > 0.5 else 4
            cv2.line(combined, (right_line[0], right_line[1]), 
                    (right_line[2], right_line[3]), color, thickness)
        
        # Add confidence text
        cv2.putText(combined, f"L: {self.left_confidence:.2f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, f"R: {self.right_confidence:.2f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if debug:
            # Create debug visualization
            debug_img = np.zeros((image.shape[0] * 2, image.shape[1] * 2, 3), dtype=np.uint8)
            
            # Original image
            debug_img[0:image.shape[0], 0:image.shape[1]] = image
            
            # Preprocessed edges
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            debug_img[0:image.shape[0], image.shape[1]:] = edges_colored
            
            # ROI masked
            masked_colored = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
            debug_img[image.shape[0]:, 0:image.shape[1]] = masked_colored
            
            # Final result
            debug_img[image.shape[0]:, image.shape[1]:] = combined
            
            # Add labels
            cv2.putText(debug_img, "Original", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(debug_img, "Edges", (image.shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(debug_img, "ROI Masked", (10, image.shape[0] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(debug_img, "Final Result", (image.shape[1] + 10, image.shape[0] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            return debug_img
        
        return combined
