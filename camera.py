import cv2
import numpy as np
from picamera2 import Picamera2


class BallTracker:
    """
    Tracks an orange ping pong ball and a green laser dot on a
    matte-black platform.

    Ball detection uses **HSV colour thresholding** — targets the orange
    hue of the ball, which is robust across varying lighting conditions.
    A circularity filter rejects non-round noise.

    Laser detection uses HSV green thresholding.

    All returned positions are pixel offsets from the platform center.
    """

    def __init__(self, resolution=(640, 480), roi=None, fps=30,
                 ball_hsv_low=(0, 80, 50), ball_hsv_high=(28, 255, 255),
                 min_ball_area=500, max_ball_area=5000,
                 min_circularity=0.55,
                 min_compactness=0.70,
                 laser_hsv_low=(40, 100, 100), laser_hsv_high=(80, 255, 255),
                 min_laser_area=15):
        self.resolution = resolution
        self.fps = fps

        # Ball detection params (HSV orange + circularity)
        self.ball_hsv_low = np.array(ball_hsv_low)
        self.ball_hsv_high = np.array(ball_hsv_high)
        self.min_ball_area = min_ball_area
        self.max_ball_area = max_ball_area
        self.min_circularity = min_circularity
        self.min_compactness = min_compactness

        # Laser detection params (HSV green)
        self.laser_hsv_low = np.array(laser_hsv_low)
        self.laser_hsv_high = np.array(laser_hsv_high)
        self.min_laser_area = min_laser_area

        # ROI
        self._roi = None
        self._roi_center_x = resolution[0] // 2
        self._roi_center_y = resolution[1] // 2
        if roi is not None:
            self.set_roi(*roi)

        self._picam2 = Picamera2()
        # FrameRate tells libcamera to configure the sensor for ≥fps
        # capture.  Without it picamera2 uses a conservative default
        # (often ~30 fps) even when the sensor can deliver more.
        config = self._picam2.create_video_configuration(
            main={"size": self.resolution, "format": "BGR888"},
            controls={"FrameRate": self.fps},
        )
        self._picam2.configure(config)
        self._picam2.set_controls({
            "AeEnable": True,
            "AwbEnable": True,
            "AwbMode": 4,
        })

        self._last_frame = None
        self._last_ball_mask = None
        self._last_laser_mask = None

    def set_roi(self, x, y, w, h):
        self._roi = (x, y, w, h)
        self._roi_center_x = x + w // 2
        self._roi_center_y = y + h // 2

    def start(self):
        self._picam2.start()

    def stop(self):
        self._picam2.stop()
        self._picam2.close()

    def _crop(self, image):
        if self._roi is None:
            return image
        x, y, w, h = self._roi
        return image[y:y+h, x:x+w]

    def _to_frame_coords(self, px_in_crop, py_in_crop):
        if self._roi is not None:
            rx, ry, rw, rh = self._roi
            frame_x = rx + px_in_crop
            frame_y = ry + py_in_crop
        else:
            frame_x = px_in_crop
            frame_y = py_in_crop
        return (frame_x - self._roi_center_x, frame_y - self._roi_center_y)

    def _detect_ball(self, crop):
        """
        Detect the orange ping pong ball using HSV colour thresholding.

        Filters by area and circularity.  The most circular blob in the
        valid area range is the ball.

        Morphology pipeline (derived from synthetic tests against
        noise, laser-hole, and no-ball-with-noise scenarios):

          1. close(15×15) — fill interior holes up to ~15 px.  In
             mode 3 a bright laser saturates pixels to near-white
             (high V, low S), which falls outside the green HSV
             range, so the laser mask alone can't flag the hole.
             Closing fills it regardless of cause.
          2. open(3×3) — remove pixel-level noise without breaking
             a thin ring (ring needs width ≥ 3 to survive).

        Rejected pipelines:
          - `erode(2) + dilate(4)` (original): disconnected the
            ball ring into 4 pieces when the laser hole was large,
            each below the area threshold.
          - `close(21×21)` alone: merged nearby noise blobs into
            ball-sized phantoms; ~50 scattered noise blobs produced
            false positives even with no ball present.
        """
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.ball_hsv_low, self.ball_hsv_high)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

        self._last_ball_mask = mask
        return mask

    def _find_ball_centroid(self, mask):
        """
        Find the most circular contour in the valid area range.
        Returns (cx, cy) or None.

        Multi-layer rejection (each filter independent, a false
        positive must defeat all of them simultaneously):

          1. **Convex hull**: area and circularity are computed on
             the hull, not the raw contour.  Handles specular-
             highlight bites in bright lighting where parts of the
             ball's surface wash out below the saturation threshold.
          2. **Area window**: hull area in [min_ball_area,
             max_ball_area] — rejects huge edge-reflection blobs
             and tiny noise specks.
          3. **Circularity >= min_circularity**: hull perimeter vs
             area ratio.  Hull-based, so 0.55 is a comfortable bar
             for a real ball (>0.75 typical).
          4. **Compactness >= min_compactness**: hull area divided
             by the area of the minimum enclosing circle.  A blob
             filling its enclosing circle ≥0.70 is shape-like a
             ball; a sprawling edge reflection fills 0.3-0.5 of
             its enclosing circle.

        The centroid is taken from hull moments so it isn't biased
        toward whichever side of the ball retains more orange
        pixels.
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_hull = None
        best_score = -1

        for c in contours:
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            if area < self.min_ball_area or area > self.max_ball_area:
                continue

            perim = cv2.arcLength(hull, True)
            if perim == 0:
                continue
            circularity = 4 * np.pi * area / (perim * perim)
            if circularity < self.min_circularity:
                continue

            # Compactness vs minimum enclosing circle
            _, radius = cv2.minEnclosingCircle(hull)
            if radius <= 0:
                continue
            enclosing_area = np.pi * radius * radius
            compactness = area / enclosing_area
            if compactness < self.min_compactness:
                continue

            # Score: prefer large, circular, compact blobs
            score = circularity * compactness * area
            if score > best_score:
                best_score = score
                best_hull = hull

        if best_hull is None:
            return None

        M = cv2.moments(best_hull)
        if M["m00"] == 0:
            return None
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

    def _find_centroid(self, mask, min_area, max_area=None):
        """Find centroid of largest contour in area range (for laser)."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        valid = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < min_area:
                continue
            if max_area is not None and a > max_area:
                continue
            valid.append((a, c))
        if not valid:
            return None
        _, best = max(valid, key=lambda x: x[0])
        M = cv2.moments(best)
        if M["m00"] == 0:
            return None
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

    def _detect_laser(self, crop):
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.laser_hsv_low, self.laser_hsv_high)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        self._last_laser_mask = mask
        return mask

    def _capture_crop(self):
        frame = self._picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self._last_frame = frame
        return self._crop(frame)

    def get_ball_position(self):
        """
        Capture a frame and locate the steel ball.

        Returns:
            (x_offset, y_offset) in pixels from platform center,
            or None if not detected.
        """
        crop = self._capture_crop()
        ball_mask = self._detect_ball(crop)
        ball_px = self._find_ball_centroid(ball_mask)
        return self._to_frame_coords(*ball_px) if ball_px else None

    def get_laser_position(self):
        crop = self._capture_crop()
        laser_mask = self._detect_laser(crop)
        laser_px = self._find_centroid(laser_mask, self.min_laser_area)
        return self._to_frame_coords(*laser_px) if laser_px else None

    def get_positions(self):
        """
        Capture one frame and detect both ball and laser.
        Returns (ball_pos, laser_pos) — each is (x, y) or None.

        Ball detection's morphological closing (see `_detect_ball`)
        fills any interior hole the laser might punch through the
        orange mask, so the two detections are independent.
        """
        crop = self._capture_crop()
        ball_mask = self._detect_ball(crop)
        laser_mask = self._detect_laser(crop)
        ball_px = self._find_ball_centroid(ball_mask)
        laser_px = self._find_centroid(laser_mask, self.min_laser_area)
        ball_pos = self._to_frame_coords(*ball_px) if ball_px else None
        laser_pos = self._to_frame_coords(*laser_px) if laser_px else None
        return (ball_pos, laser_pos)

    def get_frame(self):
        return self._last_frame

    def get_ball_mask(self):
        return self._last_ball_mask

    def get_laser_mask(self):
        return self._last_laser_mask


if __name__ == "__main__":
    import sys
    import time

    roi = (80, 40, 440, 370)
    tracker = BallTracker(roi=roi)
    tracker.start()
    time.sleep(1.0)  # let auto-exposure and AWB settle

    if "--snapshot" in sys.argv:
        ball, laser = tracker.get_positions()
        print(f"Ball:  {ball}")
        print(f"Laser: {laser}")

        # Diagnostic: show all contours found in ball mask
        ball_mask = tracker.get_ball_mask()
        if ball_mask is not None:
            contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            crop_h, crop_w = ball_mask.shape[:2]
            print(f"\nContours found: {len(contours)}  (hull-based, "
                  f"crop={crop_w}x{crop_h})")
            print(f"  Thresholds: area [{tracker.min_ball_area}, "
                  f"{tracker.max_ball_area}], circ>={tracker.min_circularity}, "
                  f"compactness>={tracker.min_compactness}")
            for i, c in enumerate(contours):
                hull = cv2.convexHull(c)
                area = cv2.contourArea(hull)
                perim = cv2.arcLength(hull, True)
                circ = (4 * np.pi * area / (perim * perim)) if perim > 0 else 0
                _, radius = cv2.minEnclosingCircle(hull)
                enclosing = np.pi * radius * radius if radius > 0 else 0
                compactness = area / enclosing if enclosing > 0 else 0
                # Which filters would reject this?
                fails = []
                if area < tracker.min_ball_area: fails.append("area<min")
                elif area > tracker.max_ball_area: fails.append("area>max")
                if circ < tracker.min_circularity: fails.append("circ")
                if compactness < tracker.min_compactness: fails.append("compactness")
                verdict = "✓ ACCEPT" if not fails else f"✗ {','.join(fails)}"
                print(f"  [{i}] area={area:5.0f}  circ={circ:.2f}  "
                      f"compact={compactness:.2f}  "
                      f"edge={'T' if touches_edge else 'F'}  {verdict}")

        cv2.imwrite("/tmp/frame.jpg", tracker.get_frame())
        cv2.imwrite("/tmp/ball_mask.jpg", tracker.get_ball_mask())
        print("\nSaved /tmp/frame.jpg, /tmp/ball_mask.jpg")
        tracker.stop()
        raise SystemExit(0)

    print("Tracking — press Ctrl+C to stop")
    try:
        while True:
            ball, laser = tracker.get_positions()
            parts = []
            if ball:
                parts.append(f"Ball: x={ball[0]:+4d} y={ball[1]:+4d}")
            else:
                parts.append("Ball: --")
            if laser:
                parts.append(f"Laser: x={laser[0]:+4d} y={laser[1]:+4d}")
            else:
                parts.append("Laser: --")
            print("  |  ".join(parts))
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.stop()
        print("Camera stopped")
